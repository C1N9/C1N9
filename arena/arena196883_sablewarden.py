"""Variante del solver que premia extender un tramo consecutivo de valores grandes.

Motivo: con a+1 un tramo x..x+k se encadena sin gastar hubs, y en la traza del
solver base los 14 valores grandes del ciclo final sumaban ~2.63M con ~12 hubs
pequeños intercalados. Si el tramo consecutivo es más largo, el ciclo lleva más
valores grandes y menos hubs.

    python work/arena/solver3.py     # se mide contra solver.py
"""
from __future__ import annotations

import math

N = 196883
MAXO = 64
BIG = 100_000


def _ops(a, b):
    r = [a + 1, a * b]
    if b > 0:
        r.append(a % b)
    if a == 1:
        r.append(1)
    elif b <= 30:
        try:
            p = a ** b
            if p <= N:
                r.append(p)
        except (OverflowError, MemoryError):
            pass
    r.append(a ^ b)
    try:
        r.append(math.lcm(a, b))
    except (ValueError, OverflowError):
        pass
    return r


def _reach(own):
    out = set()
    for a in own:
        for b in own:
            for v in _ops(a, b):
                if 1 <= v <= N and v not in own:
                    out.add(v)
    return out


def _graph(own):
    g = {u: set() for u in own}
    for u in own:
        for b in own:
            for v in _ops(u, b):
                if v != u and v in own:
                    g[u].add(v)
    return g


def _cycle(own, cap=700):
    g = _graph(own)
    best = [0]
    nodes = [0]

    def dfs(start, cur, ln, path, seen):
        if nodes[0] > cap:
            return
        for nxt in g[cur]:
            nodes[0] += 1
            if nxt == start and ln >= 3:
                s = sum(path)
                if s > best[0]:
                    best[0] = s
            elif nxt not in seen:
                seen.add(nxt)
                path.append(nxt)
                dfs(start, nxt, ln + 1, path, seen)
                path.pop()
                seen.discard(nxt)

    for v in sorted(own, reverse=True)[:16]:
        dfs(v, v, 1, [v], {v})
        if nodes[0] > cap:
            break
    return best[0]


def _xor3(own):
    vs = sorted(own, reverse=True)[:48]
    best = 0
    for i, a in enumerate(vs):
        for b in vs[i + 1:]:
            c = a ^ b
            if c in own and c not in (a, b):
                s = a + b + c
                if s > best:
                    best = s
    return best


def _extends_run(mine, r):
    """1 si r continúa un tramo consecutivo grande ya empezado."""
    if r > BIG and (r - 1) in mine:
        return 1
    if r > BIG and (r + 1) in mine:
        return 1
    return 0


def choose_move(turn: int, seat: int, owned: dict[int, list[int]]) -> int:
    mine = set(owned[seat])
    if not mine or len(mine) >= MAXO:
        return 1
    cand = _reach(mine)
    if not cand:
        return 1

    others = set()
    for s, v in owned.items():
        if s != seat:
            others |= set(v)

    cand = sorted(cand)
    if len(cand) > 300:
        step = max(1, len(cand) // 260)
        cand = sorted(set(cand[::step][:260]) | set(cand[-40:]))

    scored = []
    for r in cand:
        k = _xor3(mine | {r}) * 1000 + r
        if _extends_run(mine, r):
            k += 10**10
        if r in others:
            k -= 10**12
        scored.append((k, r))
    scored.sort(reverse=True)

    top = [r for _, r in scored[:6]]
    best_r, best_k = top[0], -1
    for r in top:
        s = _cycle(mine | {r}, 600)
        k = s * 1000 + r
        if k > best_k:
            best_k, best_r = k, r
    return best_r

