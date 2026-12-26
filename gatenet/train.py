"""Train the gate network on font digits plus real handwriting (MNIST).  Run: python3 -m gatenet.train [width] [layers] [epochs]"""
import pathlib
import sys
import time

import numpy as np

from . import mnist
from .dataset import load
from .model import GateNet

ROOT = pathlib.Path(__file__).resolve().parent.parent


def augment(x, rng, noise=0.0, shift=0):
    """Training-time changes so the circuit cannot rely on exact pixels: move each digit by up to `shift` pixels, flip pixels with probability `noise`."""
    if shift:
        img = x.reshape(-1, 12, 12)
        out = np.zeros_like(img)
        dx, dy = rng.integers(-shift, shift + 1, len(x)), rng.integers(-shift, shift + 1, len(x))
        for sx in range(-shift, shift + 1):
            for sy in range(-shift, shift + 1):
                m = (dx == sx) & (dy == sy)
                if m.any():
                    r = np.roll(img[m], (sy, sx), axis=(1, 2))
                    if sy > 0: r[:, :sy] = 0
                    if sy < 0: r[:, sy:] = 0
                    if sx > 0: r[:, :, :sx] = 0
                    if sx < 0: r[:, :, sx:] = 0
                    out[m] = r
        x = out.reshape(len(x), -1)
    if noise:
        x = np.where(rng.random(x.shape) < noise, 1 - x, x)
    return x


def main(width=2000, layers=5, epochs=16, seed=0, save=True, last=1000, on_epoch=None, noise=0.02, shift=0, out=None, prep=None, margin=0):
    """noise: probability of flipping each training pixel (2 % since 24 Dec 2026: a quarter fewer one-pixel failures, see journal).
    prep: optional fixed filter applied to every picture (train and test), see gatenet/prep.py."""
    (xf, yf), (xb, yb) = load()
    (xm, ym), (xh, yh) = mnist.load()
    if prep:
        xf, xb, xm, xh = prep(xf), prep(xb), prep(xm), prep(xh)
    xa, ya = np.concatenate([xf, xm]), np.concatenate([yf, ym])
    out_width = (last // 10) * 10        # a narrower last layer means a much smaller counting circuit (journal, 23 Dec)
    net = GateNet(xa.shape[1], [width] * (layers - 1) + [out_width], seed=seed, tau=2.0, grid=12)
    for logit in net.logits:
        logit[:, 3] = 3.0
    net.margin = margin     # in votes; 0 = plain cross-entropy as before      # found by experiment (see docs/JOURNAL.md): weaker pass-through start learns better
    rng = np.random.default_rng(seed)
    start = time.time()
    for epoch in range(epochs):
        order = rng.permutation(len(xa))
        net.beta = 1 + 3 * epoch / max(1, epochs - 1)      # gates commit to one type as training goes on
        losses = []
        lr = 0.05 if epoch < epochs * 0.7 else 0.0125
        for i in range(0, len(order) - 99, 100):
            idx = order[i:i + 100]
            xb_ = augment(xa[idx], rng, noise, shift) if (noise or shift) else xa[idx]
            losses.append(net.train_step(xb_, ya[idx], lr))
        acc, acc_hand = (net.predict(xb) == yb).mean(), (net.predict(xh) == yh).mean()
        if on_epoch:
            on_epoch(epoch, net, float(np.mean(losses)), float(acc), float(acc_hand))
        print(f"epoch {epoch + 1:2d}  loss {np.mean(losses):.3f}  as pure logic: fonts {acc * 100:.1f} %  handwriting {acc_hand * 100:.1f} %  ({time.time() - start:.0f} s)", flush=True)
    if save:
        net.save(out or ROOT / "gatenet/trained.npz")
    return net, acc, acc_hand


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]]
    main(*args)
