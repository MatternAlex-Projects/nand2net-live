"""Fixed pre-filters in front of the gate network, against single-pixel tricks (experiment, 24 Dec 2026).

A majority filter replaces every pixel by the majority of a small neighbourhood. One flipped pixel then only changes the
filtered picture where the neighbourhood was already balanced. Both filters are plain logic (a majority of 5 or 9 bits),
so they can become NAND gates in front of the trained circuit. Pixels outside the 12 x 12 picture count as 0.
"""
import numpy as np


def _shifted(img, dy, dx):
    out = np.zeros_like(img)
    h, w = img.shape[1:]
    out[:, max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)] = img[:, max(0, -dy):h + min(0, -dy), max(0, -dx):w + min(0, -dx)]
    return out


def majority(x, kind="plus"):
    """x: (n, 144) of 0/1. 'plus' = pixel and its 4 neighbours, at least 3 of 5; 'box' = 3 x 3, at least 5 of 9."""
    img = x.reshape(-1, 12, 12).astype(np.int16)
    offs = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)] if kind == "plus" else [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    total = sum(_shifted(img, dy, dx) for dy, dx in offs)
    return (total * 2 > len(offs)).reshape(len(x), 144).astype(x.dtype)


class Filtered:
    """A trained GateNet with a fixed filter in front, with the methods robust.py and the tests use."""

    def __init__(self, net, kind):
        self.net, self.kind = net, kind

    def predict(self, x):
        return self.net.predict(majority(x, self.kind))

    def hard_scores(self, x):
        return self.net.hard_scores(majority(x, self.kind))
