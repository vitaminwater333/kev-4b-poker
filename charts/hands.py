"""169 starting-hand classes, their combos, and card helpers."""
import itertools
RANKS = "23456789TJQKA"
SUITS = "cdhs"
DECK = [r + s for r in RANKS for s in SUITS]

def classes():
    out = []
    for i in range(12, -1, -1):
        for j in range(12, -1, -1):
            a, b = RANKS[i], RANKS[j]
            if i == j: out.append(a + a)
            elif i > j: out.append(a + b + "s")
            else: out.append(b + a + "o")
    # dedupe keeping grid order (row i, col j): pairs diag, suited above, offsuit below
    seen, res = set(), []
    for c in out:
        if c not in seen: seen.add(c); res.append(c)
    return res

CLASSES = classes()          # 169, grid order row-major
IDX = {c: k for k, c in enumerate(CLASSES)}

def combos(c):
    a, b = c[0], c[1]
    if a == b:
        return [(a + s1, a + s2) for s1, s2 in itertools.combinations(SUITS, 2)]
    if c.endswith("s"):
        return [(a + s, b + s) for s in SUITS]
    return [(a + s1, b + s2) for s1 in SUITS for s2 in SUITS if s1 != s2]

COMBOS = [combos(c) for c in CLASSES]

def grid_pos(c):
    """row, col in the 13x13 chart (A at 0)."""
    a, b = 12 - RANKS.index(c[0]), 12 - RANKS.index(c[1])
    if len(c) == 2 or c.endswith("s"): return a, b
    return b, a
