"""A small llama.cpp GBNF engine: parse a grammar, sample from it, and check it.

Why this exists: "my grammar is sound" is a claim, and the only way to back it is
to derive strings from the grammar and show every one of them is valid output.
This module implements the GBNF subset cite_guard.py uses -- literals, character
classes, alternation, grouping, and the *, +, ? postfixes -- so that claim can be
tested rather than asserted.

    python gbnf.py cite_guard.GRAMMAR --samples 500
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from dataclasses import dataclass

# --------------------------------------------------------------------- grammar ast


@dataclass
class Lit:
    text: str


@dataclass
class CharClass:
    negated: bool
    ranges: list[tuple[str, str]]

    def accepts(self, ch: str) -> bool:
        hit = any(lo <= ch <= hi for lo, hi in self.ranges)
        return not hit if self.negated else hit

    def choices(self) -> list[str]:
        """Concrete characters, for sampling. C0 controls are excluded from output."""
        out = []
        for lo, hi in self.ranges:
            for code in range(ord(lo), ord(hi) + 1):
                ch = chr(code)
                if ord(ch) < 0x20:
                    continue
                out.append(ch)
        if self.negated:
            # Sample from printable ASCII minus the excluded ranges.
            excluded = {c for r in self.ranges for c in _expand(r)}
            out = [chr(c) for c in range(0x20, 0x7F) if chr(c) not in excluded]
        return out


def _expand(r: tuple[str, str]) -> list[str]:
    return [chr(c) for c in range(ord(r[0]), ord(r[1]) + 1)]


@dataclass
class Ref:
    name: str


@dataclass
class Seq:
    items: list


@dataclass
class Alt:
    options: list


@dataclass
class Repeat:
    node: object
    lo: int
    hi: int | None


# ------------------------------------------------------------------------- parser


class GrammarError(ValueError):
    pass


_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "[": "[", "]": "]"}


def _unescape(s: str) -> str:
    out, i = [], 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s):
            nxt = s[i + 1]
            if nxt == "x" and i + 3 < len(s) + 1:
                out.append(chr(int(s[i + 2:i + 4], 16)))
                i += 4
                continue
            out.append(_ESCAPES.get(nxt, nxt))
            i += 2
            continue
        out.append(s[i])
        i += 1
    return "".join(out)


class Parser:
    def __init__(self, text: str):
        self.text = text
        self.i = 0
        self.rules: dict[str, object] = {}

    def parse(self) -> dict[str, object]:
        for line in self.text.splitlines():
            stripped = line.split("#", 1)[0].strip()
            if not stripped:
                continue
            if "::=" not in stripped:
                raise GrammarError(f"missing ::= in {stripped!r}")
            name, rhs = stripped.split("::=", 1)
            self.rules[name.strip()] = self._parse_alt(rhs.strip())
        if "root" not in self.rules:
            raise GrammarError("no root rule")
        for name, node in self.rules.items():
            for ref in _refs(node):
                if ref not in self.rules:
                    raise GrammarError(f"rule {name} references undefined {ref}")
        return self.rules

    # -- recursive descent over the rhs text

    def _parse_alt(self, s: str):
        p = _Rhs(s)
        node = p.alt()
        p.ws()
        if p.i != len(s):
            raise GrammarError(f"trailing input at {p.i} in {s!r}")
        return node


class _Rhs:
    def __init__(self, s: str):
        self.s = s
        self.i = 0

    def ws(self):
        while self.i < len(self.s) and self.s[self.i] in " \t":
            self.i += 1

    def alt(self):
        options = [self.seq()]
        self.ws()
        while self.i < len(self.s) and self.s[self.i] == "|":
            self.i += 1
            options.append(self.seq())
            self.ws()
        return options[0] if len(options) == 1 else Alt(options)

    def seq(self):
        items = []
        while True:
            self.ws()
            if self.i >= len(self.s) or self.s[self.i] in "|)":
                break
            items.append(self.term())
        if not items:
            return Seq([])
        return items[0] if len(items) == 1 else Seq(items)

    def term(self):
        node = self.atom()
        while self.i < len(self.s) and self.s[self.i] in "*+?":
            ch = self.s[self.i]
            self.i += 1
            node = {"*": Repeat(node, 0, None), "+": Repeat(node, 1, None),
                    "?": Repeat(node, 0, 1)}[ch]
        return node

    def atom(self):
        self.ws()
        if self.i >= len(self.s):
            raise GrammarError("unexpected end of rule")
        c = self.s[self.i]
        if c == '"':
            j = self.i + 1
            buf = []
            while j < len(self.s) and self.s[j] != '"':
                if self.s[j] == "\\":
                    buf.append(self.s[j:j + 2])
                    j += 2
                    continue
                buf.append(self.s[j])
                j += 1
            if j >= len(self.s):
                raise GrammarError("unterminated literal")
            lit = _unescape("".join(buf))
            self.i = j + 1
            return Lit(lit)
        if c == "[":
            j = self.i + 1
            negated = j < len(self.s) and self.s[j] == "^"
            if negated:
                j += 1
            ranges: list[tuple[str, str]] = []
            while j < len(self.s) and self.s[j] != "]":
                ch = self.s[j]
                if ch == "\\":
                    nxt = self.s[j + 1]
                    if nxt == "x":
                        ch = chr(int(self.s[j + 2:j + 4], 16))
                        j += 4
                    else:
                        ch = _ESCAPES.get(nxt, nxt)
                        j += 2
                else:
                    j += 1
                if j < len(self.s) and self.s[j] == "-" and j + 1 < len(self.s) and self.s[j + 1] != "]":
                    hi = self.s[j + 1]
                    if hi == "\\":
                        nx = self.s[j + 2]
                        hi = chr(int(self.s[j + 3:j + 5], 16)) if nx == "x" else _ESCAPES.get(nx, nx)
                        j += 5
                    else:
                        j += 2
                    ranges.append((ch, hi))
                else:
                    ranges.append((ch, ch))
            if j >= len(self.s):
                raise GrammarError("unterminated character class")
            self.i = j + 1
            return CharClass(negated, ranges)
        if c == "(":
            self.i += 1
            node = self.alt()
            self.ws()
            if self.i >= len(self.s) or self.s[self.i] != ")":
                raise GrammarError("unbalanced (")
            self.i += 1
            return node
        m = re.match(r"[A-Za-z_][A-Za-z0-9_-]*", self.s[self.i:])
        if not m:
            raise GrammarError(f"unexpected {c!r} at {self.i}")
        self.i += m.end()
        return Ref(m.group(0))


def _refs(node) -> list[str]:
    if isinstance(node, Ref):
        return [node.name]
    if isinstance(node, Seq):
        return [r for it in node.items for r in _refs(it)]
    if isinstance(node, Alt):
        return [r for o in node.options for r in _refs(o)]
    if isinstance(node, Repeat):
        return _refs(node.node)
    return []


# ------------------------------------------------------------------------ sampler


class Sampler:
    def __init__(self, rules: dict[str, object], seed: int = 0):
        self.rules = rules
        self.rng = random.Random(seed)

    def sample(self, rule: str = "root", depth: int = 0) -> str:
        if depth > 64:
            raise RecursionError(f"grammar too deep at {rule}")
        return self._node(self.rules[rule], depth)

    def _node(self, node, depth: int) -> str:
        if isinstance(node, Lit):
            return node.text
        if isinstance(node, CharClass):
            choices = node.choices()
            if not choices:
                raise GrammarError("character class has no printable members")
            return self.rng.choice(choices)
        if isinstance(node, Ref):
            return self.sample(node.name, depth + 1)
        if isinstance(node, Seq):
            return "".join(self._node(it, depth) for it in node.items)
        if isinstance(node, Alt):
            return self._node(self.rng.choice(node.options), depth)
        if isinstance(node, Repeat):
            # Keep expansions short: an unbounded * over a recursive rule would
            # otherwise run away.
            hi = node.hi if node.hi is not None else self.rng.choice([0, 1, 1, 2, 2, 3])
            n = self.rng.randint(node.lo, hi)
            return "".join(self._node(node.node, depth) for _ in range(n))
        raise GrammarError(f"cannot sample {type(node).__name__}")


def parse(text: str) -> dict[str, object]:
    return Parser(text).parse()


# ------------------------------------------------------------- regex compilation

_RECURSIVE = object()


def to_regex(rules: dict[str, object], rule: str = "root") -> str:
    """Compile a non-recursive GBNF grammar to a Python regex.

    Sampling only proves one direction: that derivable strings are valid. This
    proves the other, that every string a caller considers valid is actually
    derivable -- the two together are what "sound and complete" means here.

    Raises GrammarError if the grammar is recursive, because a regular expression
    cannot express it and quietly dropping that would make the check meaningless.
    """
    if _is_recursive(rules):
        raise GrammarError("grammar is recursive; cannot compile to a regex")
    return "".join(_rex(rules, rule, set()))


def _is_recursive(rules: dict[str, object]) -> bool:
    def visit(name: str, stack: tuple[str, ...]) -> bool:
        node = rules[name]
        for ref in _refs(node):
            if ref in stack:
                return True
            if visit(ref, stack + (name,)):
                return True
        return False
    return any(visit(n, ()) for n in rules)


def _escape(ch: str) -> str:
    return re.escape(ch)


def _rex(rules: dict[str, object], name: str, seen: set[str]) -> list[str]:
    return _rex_node(rules, rules[name], seen)


def _rex_node(rules: dict[str, object], node, seen: set[str]) -> list[str]:
    if isinstance(node, Lit):
        return [_escape(node.text)]
    if isinstance(node, CharClass):
        parts = []
        for lo, hi in node.ranges:
            parts.append(_escape(lo) if lo == hi else f"{_escape(lo)}-{_escape(hi)}")
        body = "".join(parts)
        return [f"[{'^' if node.negated else ''}{body}]"]
    if isinstance(node, Ref):
        return ["(?:" + "".join(_rex(rules, node.name, seen)) + ")"]
    if isinstance(node, Seq):
        return [p for it in node.items for p in _rex_node(rules, it, seen)]
    if isinstance(node, Alt):
        return ["(?:" + "|".join("".join(_rex_node(rules, o, seen)) for o in node.options) + ")"]
    if isinstance(node, Repeat):
        inner = "(?:" + "".join(_rex_node(rules, node.node, seen)) + ")"
        if node.lo == 0 and node.hi is None:
            return [inner + "*"]
        if node.lo == 1 and node.hi is None:
            return [inner + "+"]
        if node.lo == 0 and node.hi == 1:
            return [inner + "?"]
        return [inner + f"{{{node.lo},{node.hi}}}"]
    raise GrammarError(f"cannot compile {type(node).__name__}")


# --------------------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sample a GBNF grammar.")
    ap.add_argument("--module", default="cite_guard", help="module holding GRAMMAR")
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    mod = __import__(args.module)
    rules = parse(mod.GRAMMAR)
    print(f"rules: {len(rules)}  ({', '.join(sorted(rules))})")

    s = Sampler(rules, seed=args.seed)
    ok = bad = 0
    for _ in range(args.samples):
        text = s.sample()
        try:
            mod.parse_answer(text)
            ok += 1
        except mod.SchemaError as e:
            bad += 1
            if bad <= 5:
                print(f"  REJECTED {text[:90]!r}: {e}")
    print(f"sampled {args.samples}: {ok} valid, {bad} invalid")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
