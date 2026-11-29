"""cite_guard — grounded citation control for small quantized local models.

Zero network. Python 3.12, stdlib + numpy only.

Three things live here, because a small local model needs all three to stop
inventing citations:

  1. GRAMMAR          a llama.cpp GBNF grammar that admits *only* well-formed
                      grounded-answer JSON. Soundness is the property that
                      matters: nothing derivable from the grammar may be
                      invalid output.
  2. parse_answer     validates a completion against the same schema the
                      grammar encodes, and reports exactly which clause failed.
  3. AbstentionCalibrator
                      turns the ANSWER/ABSTAIN logit margin at the first
                      decision token into a calibrated abstention decision, with
                      a threshold picked from a risk-coverage curve rather than
                      guessed.

The grounding rule is the part that actually stops hallucinated citations: a
claim must cite a passage that is *present* and its text must be supported by
that passage. A grammatically perfect answer that cites [S9], or cites [S3] for
something [S3] never says, is still rejected.

    from cite_guard import GRAMMAR, parse_answer, AbstentionCalibrator
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------- grammar

# The grammar is written out rule by rule rather than generated, so a reader can
# check soundness by eye. Three decisions are deliberate, and each was forced by
# a counterexample the sampler in gbnf.py produced:
#
#   * `char` excludes `"`, `\\` and the C0 control range, so no string the
#     grammar produces can break JSON. Allowing `[^"]` in the obvious way is the
#     usual mistake: it admits raw newlines inside strings. Excluding `\\`
#     outright means the grammar admits no JSON escape sequences at all, so a
#     model must emit literal characters; `_check_string` rejects them for the
#     same reason, because a completion containing one could not have come from
#     the grammar.
#   * `root` has two alternatives. ANSWER must carry at least one claim and
#     ABSTAIN must carry none. A single permissive `claims` rule would accept
#     {"verdict":"ABSTAIN","claims":[{...}]}, which contradicts itself.
#   * `text` requires at least one non-whitespace character (`nw`). Without that
#     the grammar happily derives `"text": ""`, which is a claim about nothing.
#     ANSWER's `answer` field uses `text` for the same reason; ABSTAIN's may be
#     empty, because declining to answer has no content to state.
GRAMMAR = r'''
root         ::= answer | abstain
answer       ::= "{" ws "\"verdict\"" ws ":" ws "\"ANSWER\"" ws "," ws "\"claims\"" ws ":" ws claims ws "," ws "\"answer\"" ws ":" ws text ws "}"
abstain      ::= "{" ws "\"verdict\"" ws ":" ws "\"ABSTAIN\"" ws "," ws "\"claims\"" ws ":" ws empty-claims ws "," ws "\"answer\"" ws ":" ws string ws "}"
claims       ::= "[" ws claim (ws "," ws claim)* ws "]"
empty-claims ::= "[" ws "]"
claim        ::= "{" ws "\"text\"" ws ":" ws text ws "," ws "\"cite\"" ws ":" ws cites ws "}"
cites        ::= "[" ws cite (ws "," ws cite)* ws "]"
cite         ::= "\"S1\"" | "\"S2\"" | "\"S3\"" | "\"S4\"" | "\"S5\"" | "\"S6\"" | "\"S7\"" | "\"S8\""
text         ::= "\"" char* nw char* "\""
string       ::= "\"" char* "\""
nw           ::= [^"\\\x00-\x1f \t\n\r]
char         ::= [^"\\\x00-\x1f]
ws           ::= [ \t\n\r]*
'''.strip()

PASSAGES = tuple(f"S{i}" for i in range(1, 9))

# --------------------------------------------------------------------- parsing


class SchemaError(ValueError):
    """A completion that the grammar would not have produced, or that lies."""


@dataclass
class Claim:
    text: str
    cite: list[str]


@dataclass
class Answer:
    verdict: str
    claims: list[Claim]
    answer: str

    def to_json(self) -> str:
        return json.dumps({
            "verdict": self.verdict,
            "claims": [{"text": c.text, "cite": c.cite} for c in self.claims],
            "answer": self.answer,
        }, ensure_ascii=False)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise SchemaError(msg)


def _check_string(value, where: str) -> str:
    _require(isinstance(value, str), f"{where}: expected a string")
    _require("\\" not in value,
             f"{where}: backslashes are not allowed; the grammar admits no JSON escapes "
             f"so a completion containing one could not have come from it")
    _require(not any(ord(ch) < 0x20 for ch in value), f"{where}: control character in string")
    return value


def parse_answer(raw: str) -> Answer:
    """Validate a completion against the grammar's schema.

    Raises SchemaError naming the first clause that fails, so a caller can tell a
    malformed generation from a well-formed lie.
    """
    _require(isinstance(raw, str) and raw.strip(), "empty completion")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as e:
        raise SchemaError(f"not JSON: {e.msg} at {e.pos}") from None

    _require(isinstance(obj, dict), "top level must be an object")
    _require(set(obj) == {"verdict", "claims", "answer"},
             f"top level keys must be verdict/claims/answer, got {sorted(obj)}")

    verdict = obj["verdict"]
    _require(verdict in ("ANSWER", "ABSTAIN"), f"verdict must be ANSWER or ABSTAIN, got {verdict!r}")

    claims_raw = obj["claims"]
    _require(isinstance(claims_raw, list), "claims must be an array")

    claims: list[Claim] = []
    for i, c in enumerate(claims_raw):
        _require(isinstance(c, dict), f"claims[{i}] must be an object")
        _require(set(c) == {"text", "cite"}, f"claims[{i}] keys must be text/cite, got {sorted(c)}")
        text = _check_string(c["text"], f"claims[{i}].text")
        _require(text.strip() != "", f"claims[{i}].text is empty")
        cites = c["cite"]
        _require(isinstance(cites, list), f"claims[{i}].cite must be an array")
        _require(len(cites) > 0, f"claims[{i}].cite is empty")
        for j, cid in enumerate(cites):
            _require(isinstance(cid, str), f"claims[{i}].cite[{j}] must be a string")
            _require(cid in PASSAGES, f"claims[{i}].cite[{j}] = {cid!r} is not one of S1..S8")
        claims.append(Claim(text=text, cite=list(cites)))

    answer_text = _check_string(obj["answer"], "answer")

    # The cross-field invariants the grammar enforces by structure.
    if verdict == "ANSWER":
        _require(len(claims) > 0, "verdict ANSWER requires at least one claim")
        _require(answer_text.strip() != "", "verdict ANSWER requires a non-empty answer")
    else:
        _require(len(claims) == 0, "verdict ABSTAIN must carry no claims")

    return Answer(verdict=verdict, claims=claims, answer=answer_text)


# ------------------------------------------------------------------- grounding

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("""
a an the of to in on at for and or but if then than that this these those is are was
were be been being it its as by with from into over under not no do does did have has
had will would can could should may might must i you he she they we them his her their
""".split())


def _tokens(text: str) -> set[str]:
    norm = unicodedata.normalize("NFKD", text.lower())
    return {t for t in _WORD.findall(norm) if t not in _STOP and len(t) > 1}


def grounding_score(claim: str, passage: str) -> float:
    """Fraction of the claim's content words that the passage also contains.

    Deliberately lexical: a 2B quantised model cannot be trusted to paraphrase
    faithfully, so the check has to be something a reader can reproduce. It is a
    lower bound on support, not a proof of entailment.
    """
    ct = _tokens(claim)
    if not ct:
        return 0.0
    return len(ct & _tokens(passage)) / len(ct)


def check_grounding(answer: Answer, passages: dict[str, str],
                    min_support: float = 0.60) -> list[str]:
    """Return a list of grounding violations. Empty means every claim is supported.

    Checks three things the grammar cannot express:
      * the cited passage was actually supplied
      * the claim shares enough content with it
      * the claim does not cite a passage outside the supplied set
    """
    problems: list[str] = []
    for i, c in enumerate(answer.claims):
        supported = None
        for cid in c.cite:
            if cid not in passages:
                problems.append(f"claims[{i}] cites {cid}, which was not supplied")
                continue
            s = grounding_score(c.text, passages[cid])
            supported = s if supported is None else max(supported, s)
        if supported is not None and supported < min_support:
            problems.append(
                f"claims[{i}] support {supported:.2f} < {min_support:.2f} "
                f"against {c.cite}")
    return problems


def adjudicate(raw: str, passages: dict[str, str],
               min_support: float = 0.60) -> tuple[Answer | None, list[str]]:
    """Parse then ground. Returns (answer, problems); answer is None if malformed."""
    try:
        ans = parse_answer(raw)
    except SchemaError as e:
        return None, [f"schema: {e}"]
    return ans, check_grounding(ans, passages, min_support)


# ------------------------------------------------------------------ abstention


@dataclass
class AbstentionCalibrator:
    """Decides ANSWER vs ABSTAIN from the logit margin at the decision token.

    A 2B model's ANSWER/ABSTAIN preference is weak and poorly scaled, so a fixed
    margin threshold generalises badly. The threshold here is chosen on a
    held-out split by maximising coverage subject to a cap on selective error --
    which is the quantity a deployment actually cares about.

    Attributes
    ----------
    threshold : float
        Minimum margin to answer. Set by `fit`.
    target_error : float
        Largest selective error rate accepted when choosing `threshold`.
    """

    threshold: float = 0.0
    target_error: float = 0.02
    fit_history: list[dict] = field(default_factory=list)

    # ---- logit plumbing

    @staticmethod
    def margin(answer_logit: float, abstain_logit: float) -> float:
        """Signed preference for answering, in nats."""
        return float(answer_logit) - float(abstain_logit)

    @staticmethod
    def probability(answer_logit: float, abstain_logit: float) -> float:
        """Softmax over the two decision tokens."""
        m = float(answer_logit) - float(abstain_logit)
        if m >= 0:
            z = math.exp(-m)
            return 1.0 / (1.0 + z)
        z = math.exp(m)
        return z / (1.0 + z)

    # ---- fitting

    def fit(self, margins: np.ndarray, correct: np.ndarray) -> "AbstentionCalibrator":
        """Pick the smallest threshold whose selective error stays under target.

        `margins` are per-example margins; `correct` is whether the model's answer
        was in fact right. The selected error is the error among examples the
        rule chooses to answer.
        """
        margins = np.asarray(margins, dtype=float)
        correct = np.asarray(correct, dtype=bool)
        if margins.shape != correct.shape:
            raise ValueError("margins and correct must have the same shape")
        if margins.size == 0:
            raise ValueError("nothing to fit")

        candidates = np.unique(margins)
        best = None
        history = []
        for t in candidates:
            keep = margins >= t
            n = int(keep.sum())
            if n == 0:
                continue
            coverage = n / margins.size
            err = float(1.0 - correct[keep].mean())
            history.append({"threshold": float(t), "coverage": float(coverage),
                            "selective_error": err, "n": n})
            if err <= self.target_error:
                if best is None or coverage > best["coverage"]:
                    best = {"threshold": float(t), "coverage": float(coverage),
                            "selective_error": err, "n": n}

        if best is None:
            # Nothing satisfies the cap: answer only the single most confident
            # example, which is the least-bad rule available.
            top = float(margins.max())
            keep = margins >= top
            best = {"threshold": top, "coverage": float(keep.mean()),
                    "selective_error": float(1.0 - correct[keep].mean()),
                    "n": int(keep.sum()), "fallback": True}

        self.threshold = best["threshold"]
        self.fit_history = history
        self._chosen = best
        return self

    @property
    def chosen(self) -> dict:
        return getattr(self, "_chosen", {})

    def decide(self, answer_logit: float, abstain_logit: float) -> str:
        return "ANSWER" if self.margin(answer_logit, abstain_logit) >= self.threshold else "ABSTAIN"

    def fit_cv(self, margins: np.ndarray, correct: np.ndarray,
               folds: int = 5, z: float = 0.0) -> "AbstentionCalibrator":
        """Choose the threshold by cross-validation instead of on all of train.

        `fit` maximises coverage on the data it looks at, so the error it reports
        is optimistic and the threshold is slightly too permissive when moved to
        held-out data. Requiring the cap in *every* fold gives up some coverage
        and buys a threshold that transfers.

        `z` switches from the point estimate to a one-sided upper confidence
        bound on the fold error, p + z*sqrt(p(1-p)/n). That is the right target:
        the quantity a deployment cares about is the true error being under the
        cap, and with a few hundred answered examples the point estimate alone
        sits inside its own sampling noise -- roughly +-0.7pp at p=5%, n=900,
        which is wider than the margin being calibrated.
        """
        margins = np.asarray(margins, dtype=float)
        correct = np.asarray(correct, dtype=bool)
        if margins.shape != correct.shape:
            raise ValueError("margins and correct must have the same shape")
        if margins.size < folds * 2:
            return self.fit(margins, correct)

        # Folds must be a random partition. Splitting the margin-sorted order into
        # contiguous chunks makes each fold cover a different confidence range, so
        # at a high threshold only the top chunk survives, its error is near zero,
        # and the "worst fold" test becomes vacuous.
        rng = np.random.default_rng(0)
        shuffled = rng.permutation(margins.size)
        chunks = np.array_split(shuffled, folds)

        def upper(p: float, n: int) -> float:
            if n == 0:
                return 1.0
            if z <= 0.0:
                return p
            return p + z * math.sqrt(max(0.0, p * (1.0 - p)) / n)

        best = None
        for t in np.unique(margins):
            worst = 0.0
            coverages = []
            usable = True
            for chunk in chunks:
                keep = margins[chunk] >= t
                n = int(keep.sum())
                if n == 0:
                    usable = False
                    break
                err = 1.0 - float(correct[chunk][keep].mean())
                worst = max(worst, upper(err, n))
                coverages.append(n / chunk.size)
            if not usable or worst > self.target_error:
                continue
            cov = float(np.mean(coverages))
            if best is None or cov > best["coverage"]:
                best = {"threshold": float(t), "coverage": cov,
                        "worst_fold_error_bound": worst, "folds": folds, "z": z}

        if best is None:
            return self.fit(margins, correct)

        self.threshold = best["threshold"]
        self._chosen = best
        self.fit_history = []
        return self

    def curve(self) -> list[dict]:
        return list(self.fit_history)



# ----------------------------------------------------------------- evaluation


def risk_coverage(margins: np.ndarray, correct: np.ndarray) -> list[dict]:
    """Risk-coverage points, threshold descending: answer more, err more."""
    margins = np.asarray(margins, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    order = np.argsort(-margins)
    m_sorted, c_sorted = margins[order], correct[order]
    out = []
    hits = 0
    for i in range(m_sorted.size):
        hits += int(c_sorted[i])
        n = i + 1
        out.append({
            "threshold": float(m_sorted[i]),
            "coverage": n / m_sorted.size,
            "selective_error": 1.0 - hits / n,
        })
    return out


def aurc(margins: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk-coverage curve. Lower is better; 0.0 is perfect."""
    pts = risk_coverage(margins, correct)
    if not pts:
        return float("nan")
    cover = np.array([p["coverage"] for p in pts])
    risk = np.array([p["selective_error"] for p in pts])
    return float(np.trapezoid(risk, cover))
