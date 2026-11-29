"""Benchmark generator: imprint a pocket around a reference cyclic peptide.

Earlier versions placed the receptor as a generic sphere shell, which either left
the peptide floating (no hydrogen bonds) or squeezed it (natives clashed). Both
destroy the benchmark. This version derives the pocket from the ligand: every
reference atom gets one receptor atom 3.4 A further out along the radial
direction. That distance sits inside the H-bond window (2.5-3.6 A) but above the
Lennard-Jones sigma for the element pairs involved, so a correct pose is
attractive and never repulsive.

Natives are small thermal perturbations of the reference; decoys break exactly one
physical check.

    python make_dataset.py --out dataset --natives 20 --seed 7
"""
from __future__ import annotations

import argparse
import math
import os
import random

import numpy as np

D_CA_CA = 3.80
L_CA_C = 1.52
L_C_N = 1.33
L_N_CA = 1.45
SHELL = 3.95          # reference atom -> receptor atom distance

BASINS = [
    (-63.0, -43.0, 45.0, 40.0),
    (-120.0, 130.0, 55.0, 50.0),
    (-75.0, 145.0, 35.0, 35.0),
    (60.0, 40.0, 45.0, 45.0),
    (-95.0, 10.0, 30.0, 40.0),
    (75.0, -170.0, 40.0, 40.0),
    (-170.0, 170.0, 30.0, 30.0),
]
RESNAMES = ["GLY", "ALA", "SER", "LEU", "PHE", "TYR", "TRP", "LYS", "ARG", "GLU", "ASP"]
ACCEPTOR_NAMES = ("O", "OG", "OH", "OD1", "OE1")


def wrap(d: float) -> float:
    while d > 180.0:
        d -= 360.0
    while d <= -180.0:
        d += 360.0
    return d


def basin_distance(phi: float, psi: float) -> float:
    best = None
    for (p0, s0, rp, rs) in BASINS:
        dp = wrap(phi - p0) / rp
        ds = wrap(psi - s0) / rs
        d = math.sqrt(dp * dp + ds * ds)
        if d <= 1.0:
            return 0.0
        if best is None or d < best:
            best = d
    return (best or 0.0) - 1.0


def dihedral(p0, p1, p2, p3) -> float:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / (np.linalg.norm(b1) + 1e-12)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1n, v), w))
    return math.degrees(math.atan2(y, x))


def solve_beta(P: np.ndarray, u: np.ndarray, v: np.ndarray) -> float | None:
    A = float(np.dot(P, u))
    B = float(np.dot(P, v))
    P2 = float(np.dot(P, P))
    K = (L_C_N ** 2 - P2 - L_N_CA ** 2) / (2.0 * L_N_CA)
    R = math.hypot(A, B)
    if R < 1e-9 or abs(K) > R:
        return None
    phi0 = math.atan2(B, A)
    for sign in (+1.0, -1.0):
        beta = sign * math.acos(max(-1.0, min(1.0, K / R))) - phi0
        deg = math.degrees(beta)
        if -30.0 <= deg <= 150.0:
            return math.radians(deg)
    return None


def build_ring(n_res: int, rng: random.Random) -> dict | None:
    R = D_CA_CA / (2.0 * math.sin(math.pi / n_res))
    CA = np.array([[R * math.cos(2 * math.pi * i / n_res),
                    R * math.sin(2 * math.pi * i / n_res), 0.0] for i in range(n_res)])
    N = np.full((n_res, 3), np.nan)
    C = np.full((n_res, 3), np.nan)

    def frame(i):
        j = (i + 1) % n_res
        u = CA[j] - CA[i]
        u = u / (np.linalg.norm(u) + 1e-12)
        n = np.array([0.0, 0.0, 1.0])
        q = np.cross(n, u)
        q = q / (np.linalg.norm(q) + 1e-12)
        return u, n, q

    # Seed N_0 with a random tilt so phi_0 has a reference.
    seeded = False
    for _ in range(8):
        u, n, q = frame(0)
        tau = math.radians(rng.uniform(-70.0, 70.0))
        v = math.cos(tau) * q + math.sin(tau) * n
        a = math.radians(rng.uniform(30.0, 80.0))
        C0 = CA[0] + L_CA_C * (math.cos(a) * u + math.sin(a) * v)
        if solve_beta(C0 - CA[1], u, v) is None:
            continue
        N[0] = CA[0] + L_N_CA * (-math.cos(a) * u + math.sin(a) * v)
        seeded = True
        break
    if not seeded:
        return None

    for i in range(n_res):
        u, n, q = frame(i)
        j = (i + 1) % n_res
        prev_c = C[(i - 1) % n_res] if i > 0 else None
        best = None
        for tau_deg in range(-80, 81, 10):
            v = (math.cos(math.radians(tau_deg)) * q
                 + math.sin(math.radians(tau_deg)) * n)
            for alpha_deg in range(20, 91, 5):
                a = math.radians(alpha_deg)
                Ci = CA[i] + L_CA_C * (math.cos(a) * u + math.sin(a) * v)
                b = solve_beta(Ci - CA[j], u, v)
                if b is None:
                    continue
                Nj = CA[j] + L_N_CA * (-math.cos(b) * u + math.sin(b) * v)
                phi = dihedral(prev_c, N[i], CA[i], Ci) if prev_c is not None else 0.0
                psi = dihedral(N[i], CA[i], Ci, Nj)
                cost = basin_distance(phi, psi)
                if best is None or cost < best[0]:
                    best = (cost, Ci, Nj)
                    if cost == 0.0:
                        break
            if best and best[0] == 0.0:
                break
        if best is None:
            return None
        C[i] = best[1]
        N[j] = best[2]
    return {"N": N, "CA": CA, "C": C}


def measure(bb: dict) -> tuple[list[float], list[float]]:
    n = len(bb["N"])
    phis, psis = [], []
    for i in range(n):
        phis.append(dihedral(bb["C"][(i - 1) % n], bb["N"][i], bb["CA"][i], bb["C"][i]))
        psis.append(dihedral(bb["N"][i], bb["CA"][i], bb["C"][i], bb["N"][(i + 1) % n]))
    return phis, psis


def peptide_atoms(bb: dict, resnames: list[str]) -> list[tuple]:
    out = []
    n = len(resnames)
    for i in range(n):
        n_, ca, c_ = bb["N"][i], bb["CA"][i], bb["C"][i]
        nxt = bb["N"][(i + 1) % n]
        v = nxt - c_
        v = v / (np.linalg.norm(v) + 1e-12)
        o = c_ + v * 1.23
        u = ca - n_
        w = c_ - ca
        perp = np.cross(u, w)
        pn = np.linalg.norm(perp)
        perp = perp / pn if pn > 1e-9 else np.array([0.0, 0.0, 1.0])
        cb = ca + perp * 1.53
        out += [("N", resnames[i], i + 1, n_), ("CA", resnames[i], i + 1, ca),
                ("C", resnames[i], i + 1, c_), ("O", resnames[i], i + 1, o),
                ("CB", resnames[i], i + 1, cb)]
    return out


def align_donors_to_x(atoms: list[tuple]) -> list[tuple]:
    """Rotate the whole peptide so the mean N-H direction points along +x.

    The pocket has a polar wall on +x and a hydrophobic one on -x. Unless the
    amides actually face the polar wall, a flip about z changes nothing and the
    H-bond decoy becomes a coin toss.
    """
    n_res = len(atoms) // 5
    dirs = []
    for i in range(n_res):
        n_atom = atoms[i * 5 + 0][3]
        prev_c = atoms[((i - 1) % n_res) * 5 + 2][3]
        d = n_atom - prev_c
        dn = np.linalg.norm(d)
        if dn > 1e-6:
            dirs.append(d / dn)
    if not dirs:
        return atoms
    a = np.mean(dirs, axis=0)
    an = np.linalg.norm(a)
    if an < 1e-6:
        return atoms
    a = a / an
    b = np.array([1.0, 0.0, 0.0])

    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    c = float(np.dot(a, b))
    if s < 1e-9:
        R = np.eye(3) if c > 0 else np.diag([-1.0, 1.0, -1.0])
    else:
        vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
        R = np.eye(3) + vx + vx @ vx * ((1.0 - c) / (s * s))

    centre = np.mean([x[3] for x in atoms], axis=0)
    return [(n, r, s_, (x - centre) @ R.T + centre) for (n, r, s_, x) in atoms]


def build_receptor(atoms: list[tuple]) -> list[tuple]:
    """A cage around the ligand: Fibonacci sphere at the ligand's own radius + SHELL.

    An earlier version imprinted one receptor atom per ligand atom along the
    radial direction. That produced a flat ring shell: the ligand could escape by
    moving out of plane, so a broken pose scored better than a correct one. A
    closed cage removes that direction of escape.
    """
    centre = np.mean([a[3] for a in atoms], axis=0)
    r_lig = max(float(np.linalg.norm(a[3] - centre)) for a in atoms)
    r_cage = r_lig + SHELL

    count = 170
    ga = math.pi * (3.0 - math.sqrt(5.0))
    rec = []
    for k in range(count):
        y = 1 - (k / (count - 1)) * 2
        rad = math.sqrt(max(0.0, 1 - y * y))
        th = ga * k
        u = np.array([math.cos(th) * rad, y, math.sin(th) * rad])
        # Polar wall on +x sits inside the H-bond window; the hydrophobic wall on
        # -x stays further out. A uniform radius would put every contact just
        # outside 3.6 A, so no donor would ever be satisfied.
        shell = 3.05 if u[0] > 0.0 else 4.20
        p = u * (r_lig + shell) + centre
        idx = k + 1
        name = "O" if u[0] > 0.0 else "CA"
        rec.append((name, "ALA", idx, p))

    # Explicit acceptors along each N-H direction. A spherical shell only grazes
    # the outermost atoms of a ring-shaped ligand, so without these the donor
    # count is zero and the H-bond term cannot separate anything.
    placed = idx
    lig_xyz = [a[3] for a in atoms]
    n_res_local = len(atoms) // 5
    for i in range(n_res_local):
        n_atom = atoms[i * 5 + 0][3]
        prev_c = atoms[((i - 1) % n_res_local) * 5 + 2][3]
        d = n_atom - prev_c
        dn = np.linalg.norm(d)
        if dn < 1e-6:
            continue
        p = n_atom + d / dn * 2.95
        if any(float(np.linalg.norm(p - q)) < 2.50 for q in lig_xyz):
            continue
        placed += 1
        rec.append(("O", "ALA", placed, p))
    return rec


def write_pdb(path: str, atoms: list[tuple], chain: str = "A") -> None:
    with open(path, "w", encoding="utf-8") as f:
        for serial, (name, resname, resseq, xyz) in enumerate(atoms, start=1):
            f.write(f"ATOM  {serial:>5} {name:<4} {resname:>3} {chain}{resseq:>4}    "
                    f"{xyz[0]:>8.3f}{xyz[1]:>8.3f}{xyz[2]:>8.3f}"
                    f"{1.00:>6.2f}{0.00:>6.2f}          {name[0]:>2}\n")
        f.write("END\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--natives", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    for fam in ("native", "broken_ring", "forbidden_rama", "clash", "no_hbond"):
        os.makedirs(os.path.join(args.out, fam), exist_ok=True)

    # One reference ring, retried until the backbone sits in allowed basins.
    ref = None
    resnames = []
    for _ in range(400):
        n_res = rng.choice([8, 9, 10, 11, 12, 13, 14])
        bb = build_ring(n_res, rng)
        if bb is None:
            continue
        phis, psis = measure(bb)
        if sum(basin_distance(phis[i], psis[i]) for i in range(n_res)) > 0.0:
            continue
        if abs(float(np.linalg.norm(bb["C"][-1] - bb["N"][0])) - L_C_N) > 0.02:
            continue
        ref = align_donors_to_x(
            peptide_atoms(bb, [rng.choice(RESNAMES) for _ in range(n_res)]))
        resnames = [a[1] for a in ref]
        break
    if ref is None:
        print("could not build a valid reference ring")
        return 1

    rec = build_receptor(ref)
    write_pdb(os.path.join(args.out, "receptor.pdb"), rec)

    n_res = len(ref) // 5
    for k in range(args.natives):
        noise = np.random.normal(0.0, 0.03, size=(len(ref), 3))
        atoms = [(n, r, s, x + noise[i]) for i, (n, r, s, x) in enumerate(ref)]
        tag = f"{n_res:02d}_{k:03d}"
        centre = np.mean([a[3] for a in atoms], axis=0)
        write_pdb(os.path.join(args.out, "native", f"pose_{tag}.pdb"), atoms, chain="B")

        broken = [(n, r, s, (x + np.array([3.4, 0.0, 0.0]) if (s == n_res and n == "C") else x))
                  for (n, r, s, x) in atoms]
        write_pdb(os.path.join(args.out, "broken_ring", f"pose_{tag}.pdb"), broken, chain="B")

        mid = n_res // 2
        pivot = atoms[mid * 5 + 1][3]
        ang = 2.1
        rot = np.array([[math.cos(ang), -math.sin(ang), 0.0],
                        [math.sin(ang), math.cos(ang), 0.0],
                        [0.0, 0.0, 1.0]])
        forbad = [(n, r, s, ((x - pivot) @ rot.T + pivot) if s in (mid, mid + 1) else x)
                  for (n, r, s, x) in atoms]
        write_pdb(os.path.join(args.out, "forbidden_rama", f"pose_{tag}.pdb"), forbad, chain="B")

        shoved = [(n, r, s, centre + (x - centre) * 1.16) for (n, r, s, x) in atoms]
        write_pdb(os.path.join(args.out, "clash", f"pose_{tag}.pdb"), shoved, chain="B")

        # Kill the H-bond term with a rigid flip about z: internal geometry, ring
        # closure and phi/psi all survive, but the amides now face the
        # hydrophobic wall instead of the polar one.
        rot180 = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
        no_hb = [(n, r, s, (x - centre) @ rot180.T + centre) for (n, r, s, x) in atoms]
        write_pdb(os.path.join(args.out, "no_hbond", f"pose_{tag}.pdb"), no_hb, chain="B")

    print(f"natives={args.natives}  residues={n_res}  receptor_atoms={len(rec)}  "
          f"ligand_atoms={len(ref)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


