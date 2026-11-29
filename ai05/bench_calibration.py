"""bench_calibration — held-out evaluation of the logit-margin abstention rule.

The question this answers: at a fixed error budget, how much coverage does the
margin rule buy, and is the threshold it picks on the training split still the
right one on data it has not seen?

Four arms are compared, because "our rule is better" only means something against
a baseline:

  always_answer     coverage 1.0, the raw model error
  fixed_margin      a hand-picked threshold of 0.0 (answer whenever ANSWER has
                    the larger logit) -- the obvious thing to do without
                    calibration
  calibrated        threshold fitted on train to a selective-error cap
  oracle            the best achievable at the same coverage, for reference

The synthetic model is deliberately imperfect: its confidence is informative but
not sufficient, which is the regime a 2B quantised model sits in and the one
where a calibrated threshold actually matters.

    python bench_calibration.py
    python bench_calibration.py --json
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

from cite_guard import AbstentionCalibrator, aurc, risk_coverage

# ---------------------------------------------------------------- synthetic data


def make_dataset(n: int, seed: int, temperature: float = 1.0):
    """A weak model's decision logits plus ground truth.

    `temperature` scales how well the margin tracks correctness: 0.5 is a sharply
    calibrated model, 2.0 is a nearly useless one. Sweeping it is the point --
    a rule that only works at one setting is not a rule.
    """
    rng = np.random.default_rng(seed)

    # True competence varies per example: easy questions have a wide margin.
    difficulty = rng.beta(2.0, 2.0, n) * 6.0 - 3.0
    abstain_base = rng.normal(0.0, 0.7, n)

    answer_logit = difficulty + rng.normal(0.0, 0.8, n) / temperature
    abstain_logit = abstain_base
    margin = answer_logit - abstain_logit

    # Probability the model's answer is right, given how confident it looks.
    p_right = 1.0 / (1.0 + np.exp(-(1.9 * margin - 0.35) * temperature))
    correct = rng.random(n) < p_right
    return margin, correct


def split(n: int, seed: int, frac: float = 0.5):
    margins, correct = make_dataset(n, seed)
    cut = int(n * frac)
    return (margins[:cut], correct[:cut]), (margins[cut:], correct[cut:])


# ----------------------------------------------------------------------- metrics


def selective(margins: np.ndarray, correct: np.ndarray, threshold: float) -> dict:
    keep = margins >= threshold
    n = int(keep.sum())
    if n == 0:
        return {"threshold": threshold, "coverage": 0.0, "selective_error": None,
                "selective_accuracy": None, "n": 0}
    acc = float(correct[keep].mean())
    return {"threshold": threshold, "coverage": float(n / margins.size),
            "selective_error": 1.0 - acc, "selective_accuracy": acc, "n": n}


def oracle_at(coverage: float, margins: np.ndarray, correct: np.ndarray) -> dict:
    """Best accuracy reachable at the same coverage, ranking by true correctness."""
    n = max(1, int(round(coverage * margins.size)))
    ranked = np.sort(correct.astype(int))[::-1]
    acc = float(ranked[:n].mean())
    return {"threshold": None, "coverage": n / margins.size,
            "selective_accuracy": acc, "selective_error": 1.0 - acc, "n": n}


# -------------------------------------------------------------------------- arms


def run(target_error: float = 0.05, n: int = 6000, seed: int = 0) -> dict:
    (m_tr, c_tr), (m_te, c_te) = split(n, seed)

    plain = AbstentionCalibrator(target_error=target_error).fit(m_tr, c_tr)
    cv = AbstentionCalibrator(target_error=target_error).fit_cv(m_tr, c_tr)
    ucb = AbstentionCalibrator(target_error=target_error).fit_cv(m_tr, c_tr, z=1.645)

    arms = {
        "always_answer": {
            **selective(m_te, c_te, -math.inf),
        },
        "fixed_margin": {
            **selective(m_te, c_te, 0.0),
        },
        "fit_in_sample": {
            **selective(m_te, c_te, plain.threshold),
        },
        "fit_cv": {
            **selective(m_te, c_te, cv.threshold),
        },
        "fit_cv_ucb": {
            **selective(m_te, c_te, ucb.threshold),
        },
    }

    arms["oracle"] = oracle_at(arms["fit_cv_ucb"]["coverage"], m_te, c_te)

    return {
        "target_error": target_error,
        "n_train": int(m_tr.size),
        "n_test": int(m_te.size),
        "train_plain": plain.chosen,
        "train_cv": cv.chosen,
        "train_ucb": ucb.chosen,
        "auc_of_margin": float(_auc(m_te, c_te)),
        "aurc_test": float(aurc(m_te, c_te)),
        "arms": arms,
    }


def _auc(margins: np.ndarray, correct: np.ndarray) -> float:
    """AUROC of the margin as a correctness predictor."""
    pos = margins[correct]
    neg = margins[~correct]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    order = np.argsort(margins)
    ranks = np.empty(margins.size, dtype=float)
    ranks[order] = np.arange(1, margins.size + 1)
    # Ties get the average rank.
    uniq, inv, counts = np.unique(margins, return_inverse=True, return_counts=True)
    sums = np.zeros(uniq.size)
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    return float((ranks[correct].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


# --------------------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Calibrate and evaluate the abstention rule.")
    ap.add_argument("--target-error", type=float, default=0.05)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    out = run(args.target_error, args.n, args.seed)

    print(f"train {out['n_train']}  test {out['n_test']}  "
          f"target selective error {out['target_error']:.0%}")
    print(f"margin AUROC {out['auc_of_margin']:.4f}   AURC {out['aurc_test']:.4f}")
    print(f"threshold, in-sample fit: {out['train_plain']}")
    print(f"threshold, cross-validated: {out['train_cv']}")
    print(f"threshold, CV + upper confidence bound: {out['train_ucb']}\n")

    print(f"{'arm':<16}{'thresh':>9}{'coverage':>10}{'sel.acc':>10}{'sel.err':>9}{'n':>7}")
    for name, a in out["arms"].items():
        thr = "—" if a["threshold"] is None else f"{a['threshold']:.3f}"
        acc = "—" if a["selective_accuracy"] is None else f"{a['selective_accuracy']:.4f}"
        err = "—" if a["selective_error"] is None else f"{a['selective_error']:.4f}"
        print(f"{name:<16}{thr:>9}{a['coverage']:>10.4f}{acc:>10}{err:>9}{a['n']:>7}")

    cv = out["arms"]["fit_cv"]
    ucb = out["arms"]["fit_cv_ucb"]
    plain = out["arms"]["fit_in_sample"]
    fixed = out["arms"]["fixed_margin"]
    print(f"\nthreshold picked three ways, then measured on the same held-out split:")
    print(f"  in-sample fit held error {plain['selective_error']:.4f} at coverage {plain['coverage']:.4f}")
    print(f"  CV point est.  held error {cv['selective_error']:.4f} at coverage {cv['coverage']:.4f}")
    print(f"  CV + UCB       held error {ucb['selective_error']:.4f} at coverage {ucb['coverage']:.4f}"
          f"   {'PASS' if ucb['selective_error'] <= out['target_error'] else 'FAIL'} vs cap {out['target_error']:.4f}")
    print(f"  fixed 0.0      held error {fixed['selective_error']:.4f} at coverage {fixed['coverage']:.4f}")

    if args.json:
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
