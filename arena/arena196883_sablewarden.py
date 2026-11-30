"""ARENA-196883 choose_move, cells 1..196883.

Capture: unowned r in 1..N reachable from two of my cells via a+1,a*b,a%b,a**b,a^b,lcm

Two bugs fixed by testing the exact spec rules: (1) _reach excluded only my own
cells, so a cell held by another seat was returned when the pool was small (6 at
turn 2, held by seat 3 = illegal); all occupied cells are filtered now.
(2) the empty-pool path returned 1 regardless of ownership.

Score: best XOR triple a candidate completes, plus a bonus for extending a
consecutive run above BIG; top few get a bounded simple-cycle DFS.
"""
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
        except Exception:
            pass
    r.append(a ^ b)
    try:
        r.append(math.lcm(a, b))
    except Exception:
        pass
    return set(r)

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

def _cycle(own,cap=600):
    g = _graph(own)
    best = [0]
    seen_nodes = [0]

    def dfs(start, cur, ln, path, seen):
        if seen_nodes[0] > cap:
            return
        for nxt in g[cur]:
            seen_nodes[0] += 1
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
        if seen_nodes[0] > cap:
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
    if r <= BIG:
        return False
    for d in (1, -1):
        n = r + d
        if n in mine and n > BIG:
            return True
    return (r - 1) in mine and (r + 1) in mine

def _fallback(mine, all_owned):
    if mine:
        reach = set()
        for a in mine:
            for b in mine:
                reach |= _ops(a, b)
        free = {v for v in reach if 1 <= v <= N} - all_owned
        if free:
            return min(free)
    r = 1
    while r <= N and r in all_owned:
        r += 1
    return r

def choose_move(turn: int, seat: int, owned: dict[int, list[int]]) -> int:
    mine = set(owned[seat])
    all_owned = set()
    for v in owned.values():
        all_owned |= set(v)

    if len(mine) >= MAXO:
        return _fallback(mine, all_owned)
    cand = _reach(mine) - all_owned
    if not cand:
        return _fallback(mine, all_owned)

    cand = sorted(cand)
    if len(cand) > 260:
        step = max(1, len(cand) // 220)
        cand = sorted(set(cand[::step][:220]) | set(cand[-40:]))

    scored = []
    for r in cand:
        k = _xor3(mine | {r}) * 1000 + r
        if _extends_run(mine, r):
            k += 10**10
        scored.append((k, r))
    scored.sort(reverse=True)

    top = [r for _, r in scored[:6]]
    best_r, best_k = top[0], -1
    for r in top:
        k = _cycle(mine | {r}, 600) * 1000 + r
        if k > best_k:
            best_k, best_r = k, r
    if best_r in all_owned or not (1 <= best_r <= N):
        return _fallback(mine, all_owned)
    return best_r
