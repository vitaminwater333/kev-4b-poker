"""Heads-up preflop all-in equity between the 169 classes (Monte Carlo, card removal exact in the weights)."""
import random, sys, numpy as np, eval7
from multiprocessing import Pool
from hands import CLASSES, COMBOS
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
CARD = {}
def card(s):
    if s not in CARD: CARD[s] = eval7.Card(s)
    return CARD[s]
DECK = [card(r + s) for r in "23456789TJQKA" for s in "cdhs"]

def row(i):
    rng = random.Random(1000 + i)
    eq = np.zeros(169); cnt = np.zeros(169)
    for j in range(169):
        if j < i: continue
        pairs = [(a, b) for a in COMBOS[i] for b in COMBOS[j] if not set(a) & set(b)]
        cnt[j] = len(pairs)
        if not pairs: continue
        w = 0.0
        for k in range(N):
            a, b = pairs[k % len(pairs)] if len(pairs) <= N else rng.choice(pairs)
            h1 = [card(a[0]), card(a[1])]; h2 = [card(b[0]), card(b[1])]
            used = set(a) | set(b)
            rest = [c for c in DECK if str(c) not in used]
            board = rng.sample(rest, 5)
            v1 = eval7.evaluate(h1 + board); v2 = eval7.evaluate(h2 + board)
            w += 1.0 if v1 > v2 else 0.5 if v1 == v2 else 0.0
        eq[j] = w / N
    return i, eq, cnt

if __name__ == "__main__":
    E = np.zeros((169, 169)); C = np.zeros((169, 169))
    with Pool(2) as p:
        for n, (i, eq, cnt) in enumerate(p.imap_unordered(row, range(169))):
            for j in range(i, 169):
                E[i, j] = eq[j]; E[j, i] = 1 - eq[j]; C[i, j] = C[j, i] = cnt[j]
            print(f"row {n+1}/169", flush=True)
    for i in range(169): E[i, i] = 0.5
    np.savez("equity2.npz", E=E, C=C, classes=np.array(CLASSES))
    print("DONE")
