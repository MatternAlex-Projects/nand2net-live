"""What does the circuit look at?  Average effect of flipping each pixel, per digit class (for docs/visual/detective.js).
Run: python3 -m gatenet.detective"""
import json
import pathlib

import numpy as np

from . import mnist
from .model import GateNet

ROOT = pathlib.Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    net = GateNet.load(ROOT / "gatenet/trained.npz")
    _, (x, y) = mnist.load()
    x, y = x[:1500], y[:1500]
    base = net.hard_scores(x)
    right = base.argmax(1) == y
    gain = np.zeros((10, 144)); lose = np.zeros((10, 144)); n = np.zeros(10)
    for c in range(10):
        idx = np.where((y == c) & right)[0]
        n[c] = len(idx)
        for p in range(144):
            f = x[idx].copy(); f[:, p] = 1 - f[:, p]
            s = net.hard_scores(f)
            own = s[:, c] - base[idx, c]                      # change in the vote count of the true class
            gain[c, p] = own.mean()
    mean_img = np.stack([x[y == c].mean(0) for c in range(10)])
    out = {"effect": np.round(gain, 3).tolist(), "mean": np.round(mean_img, 3).tolist(), "n": n.astype(int).tolist()}
    (ROOT / "docs/visual/detective.js").write_text("window.DETECTIVE = " + json.dumps(out, separators=(",", ":")) + ";\n")
    print("ok", n.astype(int).tolist(), "max effect", np.abs(gain).max())
