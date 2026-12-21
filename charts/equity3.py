"""3-handed all-in data: for random deals (BTN, SB, BB hands + board), accumulate per class triple
the deal count and each seat's share of a 3-way pot (ties split). Card removal is exact because deals are real."""
import sys, random, numpy as np, eval7
from multiprocessing import Pool
from hands import CLASSES, COMBOS
CHUNK = 250_000
K = int(sys.argv[1]) if len(sys.argv) > 1 else 160          # chunks -> K*CHUNK deals
RS = "23456789TJQKA"; SS = "cdhs"
DECK = [eval7.Card(r + s) for r in RS for s in SS]
NAME = [r + s for r in RS for s in SS]
CLS = {}
for k, cs in enumerate(COMBOS):
    for a, b in cs:
        ia, ib = NAME.index(a), NAME.index(b); CLS[(ia, ib)] = k; CLS[(ib, ia)] = k

def chunk(seed):
    rng = random.Random(seed); idx = list(range(52)); ev = eval7.evaluate
    cls = np.empty((CHUNK, 3), np.int32); sh = np.empty((CHUNK, 3), np.float32)
    for n in range(CHUNK):
        d = rng.sample(idx, 11); board = [DECK[i] for i in d[6:]]
        v = [ev([DECK[d[0]], DECK[d[1]]] + board), ev([DECK[d[2]], DECK[d[3]]] + board), ev([DECK[d[4]], DECK[d[5]]] + board)]
        m = max(v); w = [1.0 if x == m else 0.0 for x in v]; t = sum(w)
        cls[n] = (CLS[(d[0], d[1])], CLS[(d[2], d[3])], CLS[(d[4], d[5])]); sh[n] = [x / t for x in w]
    return cls, sh

if __name__ == "__main__":
    N = np.zeros(169 ** 3); T = [np.zeros(169 ** 3) for _ in range(3)]
    with Pool(2) as p:
        for k, (cls, sh) in enumerate(p.imap_unordered(chunk, range(7000, 7000 + K))):
            flat = (cls[:, 0] * 169 + cls[:, 1]) * 169 + cls[:, 2]
            N += np.bincount(flat, minlength=169 ** 3)
            for s in range(3): T[s] += np.bincount(flat, weights=sh[:, s], minlength=169 ** 3)
            print(f"chunk {k+1}/{K}", flush=True)
            if (k + 1) % 20 == 0 or k + 1 == K:
                np.savez("equity3_partial.npz", N=N.astype(np.float32), T0=T[0].astype(np.float32), T1=T[1].astype(np.float32), T2=T[2].astype(np.float32), chunks=k + 1)
    import os; os.replace("equity3_partial.npz", "equity3.npz"); print("DONE")
