"""How easy is it to fool the circuit?  For test digits, flip the single most harmful pixel again and again
until the answer changes; report how many flips that took.  Run: python3 -m gatenet.robust [model.npz] [n]"""
import pathlib
import sys

import numpy as np

from . import mnist
from .model import GateNet

ROOT = pathlib.Path(__file__).resolve().parent.parent


def flips_to_fool(net, x, y, limit=12):
    """Greedy attack on correctly recognised digits. Returns the number of flips per digit (limit+1 = not fooled)."""
    x = x.copy(); n = len(x)
    need = np.full(n, limit + 1)
    alive = np.where(net.predict(x) == y)[0]
    for step in range(1, limit + 1):
        if not len(alive):
            break
        xa = x[alive]
        trials = np.repeat(xa, 144, axis=0)
        idx = np.tile(np.arange(144), len(alive))
        trials[np.arange(len(trials)), idx] = 1 - trials[np.arange(len(trials)), idx]
        s = net.hard_scores(trials).reshape(len(alive), 144, -1).astype(float)
        own = s[np.arange(len(alive)), :, y[alive]]
        s[np.arange(len(alive)), :, y[alive]] = -1
        margin = own - s.max(2)                                  # < 0 means fooled
        best = margin.argmin(1)
        x[alive, best] = 1 - x[alive, best]
        fooled = margin[np.arange(len(alive)), best] < 0
        need[alive[fooled]] = step
        alive = alive[~fooled]
    return need


def report(net, n=300, seed=1):
    _, (x, y) = mnist.load()
    pick = np.random.default_rng(seed).choice(len(x), n, replace=False)
    right = net.predict(x[pick]) == y[pick]
    need = flips_to_fool(net, x[pick][right], y[pick][right])
    return {"tested": int(right.sum()), "median": float(np.median(need)), "one_flip": float((need == 1).mean()),
            "le3": float((need <= 3).mean()), "mean": float(need.mean())}


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "gatenet/trained.npz"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    print(report(GateNet.load(path), n))
