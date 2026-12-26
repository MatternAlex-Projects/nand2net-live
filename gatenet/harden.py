"""Make the trained circuit harder to fool: continue training on its own worst single-pixel flips (adversarial training).
Starts from gatenet/trained.npz, writes data/variants/hard_e<N>.npz after every epoch.  Run: python3 -m gatenet.harden [epochs] [k]"""
import json
import pathlib
import sys
import time

import numpy as np

from . import mnist, robust
from .dataset import load
from .model import GateNet

ROOT = pathlib.Path(__file__).resolve().parent.parent


def worst_flip(net, x, y, k=1):
    """For every picture, apply the k single-pixel flips (one after another) that hurt the right answer most."""
    x = x.copy()
    for _ in range(k):
        n = len(x)
        trials = np.repeat(x, 144, axis=0)
        idx = np.tile(np.arange(144), n)
        trials[np.arange(len(trials)), idx] = 1 - trials[np.arange(len(trials)), idx]
        s = net.hard_scores(trials).reshape(n, 144, -1).astype(float)
        own = s[np.arange(n), :, y]
        s[np.arange(n), :, y] = -1
        best = (own - s.max(2)).argmin(1)
        x[np.arange(n), best] = 1 - x[np.arange(n), best]
    return x


def main(epochs=4, k=1, seed=0):
    (xf, yf), (xb, yb) = load()
    (xm, ym), (xh, yh) = mnist.load()
    xa, ya = np.concatenate([xf, xm]), np.concatenate([yf, ym])
    net = GateNet.load(ROOT / "gatenet/trained.npz")
    # the saved file keeps only the chosen gate per position; give the soft model back what training needs
    net.tau, net.beta, net.t = 2.0, 4.0, 0
    net._sparse()
    net.m = [np.zeros_like(l) for l in net.logits]
    net.v = [np.zeros_like(l) for l in net.logits]
    rng = np.random.default_rng(seed)
    start = time.time()
    for epoch in range(epochs):
        order = rng.permutation(len(xa))
        for i in range(0, len(order) - 99, 100):
            idx = order[i:i + 100]
            adv = worst_flip(net, xa[idx[:50]], ya[idx[:50]], k)
            net.train_step(np.concatenate([xa[idx], adv]), np.concatenate([ya[idx], ya[idx[:50]]]), 0.0125)
        hand = float((net.predict(xh) == yh).mean()); fonts = float((net.predict(xb) == yb).mean())
        r = robust.report(net, 300)
        net.save(ROOT / f"data/variants/hard_e{epoch + 1}.npz")
        print("RESULT", json.dumps({"epoch": epoch + 1, "k": k, "hand": hand, "fonts": fonts, **r, "seconds": round(time.time() - start)}), flush=True)


if __name__ == "__main__":
    main(*[int(a) for a in sys.argv[1:]])
