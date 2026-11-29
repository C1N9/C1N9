"""Decoy discrimination benchmark: score every pose and report AUROC.

The acceptance criterion for VAULT-BIO-03 is AUROC >= 0.92 with natives ranked
below decoys (lower score is better). This script reports the full picture:
per-family means, the AUROC of the combined set, and the AUROC against each
family on its own -- a scorer that only wins by detecting one obvious defect
should not look like it works.

    python bench.py --dataset dataset
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from peptide_score import read_pdb, score  # noqa: E402

FAMILIES = ("broken_ring", "forbidden_rama", "clash", "no_hbond")


def auroc(pos: list[float], neg: list[float]) -> float:
    """Probability that a random positive scores below a random negative.

    Score is a penalty, so "positive" here is the native (should be smaller).
    Ties count one half.
    """
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for q in neg:
            if p < q:
                wins += 1.0
            elif p == q:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rec_path = os.path.join(args.dataset, "receptor.pdb")
    rec = read_pdb(rec_path)

    results: dict[str, list[tuple[str, float]]] = {}
    for fam in ("native",) + FAMILIES:
        folder = os.path.join(args.dataset, fam)
        rows = []
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".pdb"):
                continue
            pep = read_pdb(os.path.join(folder, name))
            r = score(rec, pep)
            rows.append((name, r["score"]))
        results[fam] = rows

    natives = [s for _, s in results["native"]]
    if not natives:
        print("no natives found", file=sys.stderr)
        return 2

    out = {"n_native": len(natives), "families": {}}
    print(f"receptor atoms {len(rec.atoms)}   natives {len(natives)}\n")
    print(f"{'family':<18}{'n':>4}{'mean':>12}{'min':>12}{'max':>12}{'AUROC':>9}")

    all_decoys: list[float] = []
    for fam in FAMILIES:
        scores = [s for _, s in results[fam]]
        all_decoys += scores
        a = auroc(natives, scores)
        out["families"][fam] = {
            "n": len(scores),
            "mean": round(statistics.mean(scores), 4),
            "min": round(min(scores), 4),
            "max": round(max(scores), 4),
            "auroc": round(a, 4),
        }
        print(f"{fam:<18}{len(scores):>4}{statistics.mean(scores):>12.2f}"
              f"{min(scores):>12.2f}{max(scores):>12.2f}{a:>9.4f}")

    combined = auroc(natives, all_decoys)
    out["combined_auroc"] = round(combined, 4)
    out["natives"] = {
        "n": len(natives),
        "mean": round(statistics.mean(natives), 4),
        "min": round(min(natives), 4),
        "max": round(max(natives), 4),
    }
    print(f"\n{'COMBINED':<18}{len(all_decoys):>4}{'':>12}{'':>12}{'':>12}{combined:>9.4f}")
    print(f"natives mean {statistics.mean(natives):.3f}  "
          f"range [{min(natives):.3f}, {max(natives):.3f}]")

    verdict = "PASS" if combined >= 0.92 else "FAIL"
    out["verdict"] = verdict
    out["threshold"] = 0.92
    print(f"\nAUROC {combined:.4f} vs threshold 0.92 -> {verdict}")

    with open(os.path.join(args.dataset, "bench.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    if args.json:
        print(json.dumps(out, indent=2))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
