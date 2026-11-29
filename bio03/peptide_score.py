"""Offline cyclic-peptide pocket pose scorer.

Scores a macrocyclic (8..14 residue) peptide conformation inside a rigid receptor
pocket. Pure stdlib + numpy, no network, deterministic.

Four physical checks, each returned separately so a caller can see why a pose lost:

  1. cyclization  N-to-C head-to-tail amide bond closure, ideal 1.32 A +- 0.08
  2. ramachandran backbone phi/psi must sit in an allowed basin
  3. steric       heavy-atom Lennard-Jones 6-12, truncated at a cutoff
  4. hbond        directional donor-acceptor geometry

The score is a penalty: lower is better, 0.0 is a perfect pose.

    python peptide_score.py --receptor R.pdb --pose P.pdb
    python peptide_score.py --receptor R.pdb --pose P.pdb --json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- constants

IDEAL_AMIDE = 1.32          # A, C(=O)-N peptide/cyclization bond
AMIDE_TOL = 0.08            # A, accepted deviation before penalty starts

LJ_CUTOFF = 8.0             # A, pairs further apart are ignored
CLASH_RATIO = 0.80          # fraction of r_min below which a contact is a clash
LJ_PAIR_CAP = 25.0          # kcal/mol, ceiling for a single overlapping pair

HBOND_MIN, HBOND_MAX = 2.5, 3.6      # A, donor-acceptor distance window
HBOND_ANGLE_MIN = 120.0              # degrees at the donor

# Lennard-Jones per element. The table holds r_min, the distance at the well
# minimum, in A -- that is the number chemistry tables quote. The 6-12 form needs
# sigma, and sigma = r_min / 2^(1/6). Mixing the two conventions makes every
# hydrogen-bond contact look like a steric clash.
LJ_RMIN = {
    "C": (3.40, 0.086),
    "N": (3.25, 0.170),
    "O": (3.12, 0.210),
    "S": (3.60, 0.250),
    "H": (2.60, 0.020),
    "P": (3.74, 0.200),
    "F": (3.12, 0.061),
    "CL": (3.47, 0.265),
    "BR": (3.60, 0.320),
    "I": (4.00, 0.400),
    "SE": (3.70, 0.290),
}
DEFAULT_RMIN = (3.40, 0.10)
LJ = {k: (v[0] / 2.0 ** (1.0 / 6.0), v[1]) for k, v in LJ_RMIN.items()}
DEFAULT_LJ = (DEFAULT_RMIN[0] / 2.0 ** (1.0 / 6.0), DEFAULT_RMIN[1])

# Weights turn each physical violation into a comparable penalty.
W_CYCLIZATION = 40.0
W_RAMA = 2.5
W_CLASH = 6.0
W_HBOND = 2.5
W_MISSING = 2.5

# Ramachandran basins as (phi0, psi0, radius_phi, radius_psi) in degrees.
# Generous on purpose: the point is to reject forbidden backbone, not to grade
# a structure against a high-resolution validation server.
BASINS = [
    (-63.0, -43.0, 45.0, 40.0),    # alpha-R
    (-120.0, 130.0, 55.0, 50.0),   # beta / PPII region
    (-75.0, 145.0, 35.0, 35.0),    # PPII
    (60.0, 40.0, 45.0, 45.0),      # alpha-L
    (-95.0, 10.0, 30.0, 40.0),     # alpha-R prime
    (75.0, -170.0, 40.0, 40.0),    # left-handed beta
    (-170.0, 170.0, 30.0, 30.0),   # epsilon
]

BACKBONE = ("N", "CA", "C", "O")
HEAVY_SKIP = {"H", "HA", "HN"}


# ---------------------------------------------------------------- parsing

@dataclass
class Atom:
    name: str
    resname: str
    resseq: int
    chain: str
    element: str
    xyz: np.ndarray
    is_hetatm: bool = False


@dataclass
class Structure:
    atoms: list[Atom] = field(default_factory=list)

    def residues(self) -> dict[tuple[str, int], list[Atom]]:
        out: dict[tuple[str, int], list[Atom]] = {}
        for a in self.atoms:
            out.setdefault((a.chain, a.resseq), []).append(a)
        return dict(sorted(out.items(), key=lambda kv: (kv[0][0], kv[0][1])))

    def heavy(self) -> list[Atom]:
        return [a for a in self.atoms if a.element != "H" and a.name not in HEAVY_SKIP]


def _element(name: str, raw: str) -> str:
    if raw and raw.strip():
        return raw.strip().upper()
    stripped = name.strip()
    if not stripped:
        return "C"
    two = stripped[:2].upper()
    if two in LJ:
        return two
    return stripped[0].upper()


def read_pdb(path: str) -> Structure:
    st = Structure()
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            rec = line[:6]
            if rec not in ("ATOM  ", "HETATM"):
                continue
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            name = line[12:16].strip()
            st.atoms.append(Atom(
                name=name,
                resname=line[17:20].strip(),
                resseq=int(line[22:26]) if line[22:26].strip().isdigit() else 0,
                chain=line[21].strip() or "A",
                element=_element(name, line[76:78] if len(line) > 76 else ""),
                xyz=np.array([x, y, z], dtype=float),
                is_hetatm=(rec == "HETATM"),
            ))
    return st


# ---------------------------------------------------------------- geometry

def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at b, in degrees."""
    u, v = a - b, c - b
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return 180.0
    cos = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
    return math.degrees(math.acos(cos))


def _dihedral(p0, p1, p2, p3) -> float:
    """Dihedral p0-p1-p2-p3 in degrees, in (-180, 180]."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / (np.linalg.norm(b1) + 1e-12)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1n, v), w))
    return math.degrees(math.atan2(y, x))


def _wrap180(d: float) -> float:
    while d > 180.0:
        d -= 360.0
    while d <= -180.0:
        d += 360.0
    return d


# ---------------------------------------------------------------- checks

def check_cyclization(pep: Structure) -> tuple[float, dict]:
    """Head-to-tail amide closure: C(carbonyl, last residue) to N(amine, first)."""
    res = pep.residues()
    if len(res) < 2:
        return W_CYCLIZATION * 10.0, {"error": "fewer than 2 residues", "distance": None}

    keys = list(res)
    first, last = res[keys[0]], res[keys[-1]]

    n_atom = next((a for a in first if a.name == "N"), None)
    c_atom = next((a for a in last if a.name == "C"), None)
    if n_atom is None or c_atom is None:
        return W_CYCLIZATION * 10.0, {"error": "missing backbone N or C", "distance": None}

    d = float(np.linalg.norm(n_atom.xyz - c_atom.xyz))
    excess = max(0.0, abs(d - IDEAL_AMIDE) - AMIDE_TOL)
    return W_CYCLIZATION * excess, {
        "distance": round(d, 4),
        "ideal": IDEAL_AMIDE,
        "tolerance": AMIDE_TOL,
        "excess": round(excess, 4),
    }


def check_ramachandran(pep: Structure) -> tuple[float, dict]:
    """phi/psi of every non-terminal residue must land in an allowed basin."""
    res = pep.residues()
    keys = list(res)
    if len(keys) < 3:
        return 0.0, {"residues": 0, "outliers": []}

    def atom(key, name):
        return next((a for a in res[key] if a.name == name), None)

    outliers = []
    total = 0.0
    counted = 0
    for i in range(1, len(keys) - 1):
        prev_c = atom(keys[i - 1], "C")
        n = atom(keys[i], "N")
        ca = atom(keys[i], "CA")
        c = atom(keys[i], "C")
        next_n = atom(keys[i + 1], "N")
        if not all((prev_c, n, ca, c, next_n)):
            continue
        phi = _dihedral(prev_c.xyz, n.xyz, ca.xyz, c.xyz)
        psi = _dihedral(n.xyz, ca.xyz, c.xyz, next_n.xyz)
        counted += 1

        best = 0.0
        for (p0, s0, rp, rs) in BASINS:
            dp = _wrap180(phi - p0) / rp
            ds = _wrap180(psi - s0) / rs
            d = math.sqrt(dp * dp + ds * ds)
            if d <= 1.0:
                best = 0.0
                break
            best = min(best, d - 1.0) if best else (d - 1.0)
        if best > 0.0:
            total += W_RAMA * min(best, 4.0)
            outliers.append({
                "resseq": keys[i][1],
                "phi": round(phi, 1),
                "psi": round(psi, 1),
                "outside": round(best, 3),
            })
    return total, {"residues": counted, "outliers": outliers[:8],
                   "outlier_count": len(outliers)}


def check_steric(pep: Structure, rec: Structure) -> tuple[float, dict]:
    """Heavy-atom LJ 6-12 between peptide and receptor, truncated at LJ_CUTOFF."""
    pa = pep.heavy()
    ra = rec.heavy()
    if not pa or not ra:
        return 0.0, {"pairs": 0, "clashes": 0, "worst": 0.0}

    P = np.array([a.xyz for a in pa])
    R = np.array([a.xyz for a in ra])
    pe = [a.element for a in pa]
    re_ = [a.element for a in ra]

    energy = 0.0
    clashes = 0
    worst = 0.0
    cutoff2 = LJ_CUTOFF * LJ_CUTOFF

    # Chunk over peptide atoms so memory stays flat on large receptors.
    for start in range(0, len(P), 256):
        block = P[start:start + 256]
        d2 = ((block[:, None, :] - R[None, :, :]) ** 2).sum(axis=2)
        ii, jj = np.where(d2 < cutoff2)
        for i, j in zip(ii, jj):
            pi, rj = start + int(i), int(j)
            si, ei = LJ.get(pe[pi], DEFAULT_LJ)
            sj, ej = LJ.get(re_[rj], DEFAULT_LJ)
            sigma = (si + sj) * 0.5
            eps = math.sqrt(ei * ej)
            r = math.sqrt(float(d2[i, j]))
            if r < 1e-6:
                continue
            sr6 = (sigma / r) ** 6
            v = 4.0 * eps * (sr6 * sr6 - sr6)
            # Cap per-pair energy: a fully overlapping pair would otherwise
            # dominate every other term by ten orders of magnitude.
            v = min(v, LJ_PAIR_CAP)
            if r < CLASH_RATIO * 1.1225 * sigma:
                clashes += 1
                worst = max(worst, v)
            if v > 0.0:
                energy += v
    return W_CLASH * energy, {"clashes": clashes, "energy": round(energy, 4),
                              "worst": round(worst, 4)}


DONORS = {"N"}
ACCEPTORS = {"O", "OD1", "OD2", "OE1", "OE2", "OG", "OG1", "OH", "ND1", "ND2",
             "NE1", "NE2", "NZ", "SG"}


def check_hbonds(pep: Structure, rec: Structure) -> tuple[float, dict]:
    """Directional donor-acceptor geometry across the interface.

    A contact counts when the donor-acceptor distance is inside the window and
    the angle at the donor, measured against its own backbone predecessor, is
    open enough. Missing hydrogens are handled by that heavy-atom proxy.
    """
    def donors(st: Structure):
        """Backbone N paired with the preceding residue's carbonyl C.

        The N-H vector points away from that carbon, so the C-N...A angle is the
        heavy-atom stand-in for the D-H...A angle. Using the same residue's CA
        instead gets the direction wrong and the term never fires.
        """
        out = []
        keys = list(st.residues().items())
        for idx, (key, atoms) in enumerate(keys):
            n_atom = next((a for a in atoms if a.name == "N" and not a.is_hetatm), None)
            if n_atom is None:
                continue
            prev = None
            if idx > 0:
                prev = next((a for a in keys[idx - 1][1] if a.name == "C"), None)
            if prev is None:
                prev = next((a for a in atoms if a.name == "CA"), None)
            if prev is not None:
                out.append((n_atom, prev))
        return out

    def acceptors(st: Structure):
        return [a for a in st.atoms if a.name in ACCEPTORS and a.element != "H"]

    pd, rd = donors(pep), donors(rec)
    pa, ra = acceptors(pep), acceptors(rec)

    satisfied = 0
    missing = 0
    best_angle = 0.0
    for (d, prev) in pd:
        hit = 0.0
        for acc in ra:
            r = float(np.linalg.norm(d.xyz - acc.xyz))
            if not (HBOND_MIN <= r <= HBOND_MAX):
                continue
            ang = _angle(prev.xyz, d.xyz, acc.xyz)
            if ang >= HBOND_ANGLE_MIN:
                hit = max(hit, ang)
        if hit > 0.0:
            satisfied += 1
            best_angle = max(best_angle, hit)
        else:
            missing += 1
    for (d, prev) in rd:
        hit = 0.0
        for acc in pa:
            r = float(np.linalg.norm(d.xyz - acc.xyz))
            if not (HBOND_MIN <= r <= HBOND_MAX):
                continue
            ang = _angle(prev.xyz, d.xyz, acc.xyz)
            if ang >= HBOND_ANGLE_MIN:
                hit = max(hit, ang)
        if hit > 0.0:
            satisfied += 1
            best_angle = max(best_angle, hit)

    # Counting only the satisfied donors makes the term vanish whenever the
    # geometry shifts the partners out of range, which is exactly the case it
    # exists to catch. An unsatisfied backbone amide inside a pocket is a real
    # desolvation cost, so it is charged too.
    penalty = W_MISSING * missing - W_HBOND * satisfied
    return penalty, {"satisfied": satisfied, "missing": missing,
                     "best_angle": round(best_angle, 1)}


# ---------------------------------------------------------------- entry point

def score(receptor: Structure, pose: Structure) -> dict:
    c_pen, c_info = check_cyclization(pose)
    r_pen, r_info = check_ramachandran(pose)
    s_pen, s_info = check_steric(pose, receptor)
    h_pen, h_info = check_hbonds(pose, receptor)

    total = c_pen + r_pen + s_pen + h_pen
    return {
        "score": round(total, 4),
        "components": {
            "cyclization": {"penalty": round(c_pen, 4), **c_info},
            "ramachandran": {"penalty": round(r_pen, 4), **r_info},
            "steric": {"penalty": round(s_pen, 4), **s_info},
            "hbond": {"penalty": round(h_pen, 4), **h_info},
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score a cyclic peptide pose in a receptor pocket.")
    ap.add_argument("--receptor", required=True)
    ap.add_argument("--pose", required=True)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    rec = read_pdb(args.receptor)
    pep = read_pdb(args.pose)
    if not rec.atoms or not pep.atoms:
        print(f"empty structure: receptor={len(rec.atoms)} pose={len(pep.atoms)}", file=sys.stderr)
        return 2

    result = score(rec, pep)
    result["receptor_atoms"] = len(rec.atoms)
    result["pose_atoms"] = len(pep.atoms)
    result["pose_residues"] = len(pep.residues())

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"score {result['score']:.4f}   ({result['pose_residues']} residues, "
              f"{result['pose_atoms']} atoms)")
        for name, c in result["components"].items():
            print(f"  {name:<14} {c['penalty']:>10.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

