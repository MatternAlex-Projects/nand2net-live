"""Train the convolutional gate network.  Run: python3 -m gatenet.train_conv <channels> <epochs> <name> [width]"""
import json
import pathlib
import sys
import time

import numpy as np

from . import mnist, robust
from .convnet import ConvGateNet
from .dataset import load

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main(channels=32, epochs=16, name="conv", width=2000, seed=0):
    (xf, yf), (xb, yb) = load()
    (xm, ym), (xh, yh) = mnist.load()
    xa, ya = np.concatenate([xf, xm]), np.concatenate([yf, ym])
    net = ConvGateNet(channels, (width, width, 1000), seed=seed)
    rng = np.random.default_rng(seed)
    start = time.time()
    for epoch in range(epochs):
        order = rng.permutation(len(xa))
        net.beta = 1 + 3 * epoch / max(1, epochs - 1)
        lr = 0.05 if epoch < epochs * 0.7 else 0.0125
        losses = [net.train_step(xa[order[i:i + 100]], ya[order[i:i + 100]], lr) for i in range(0, len(order) - 99, 100)]
        hand = float((net.predict(xh) == yh).mean()); fonts = float((net.predict(xb) == yb).mean())
        print(f"epoch {epoch + 1:2d}  loss {np.mean(losses):.3f}  fonts {fonts * 100:.1f} %  handwriting {hand * 100:.1f} %  ({time.time() - start:.0f} s)", flush=True)
    net.save(ROOT / f"data/variants/{name}.npz")
    r = robust.report(net, 1000, seed=7)
    print("RESULT", json.dumps({"name": name, "channels": channels, "width": width, "epochs": epochs, "hand": hand, "fonts": fonts, **r}), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]), int(a[1]), a[2], int(a[3]) if len(a) > 3 else 2000)
