"""Real handwriting: MNIST, brought into the same 12x12 black/white form as the font digits.

The four .gz files are not in the repo (downloaded 23 Dec 2026 from the PyTorch mirror
https://ossci-datasets.s3.amazonaws.com/mnist/, MD5 checked). Run: python3 -m gatenet.mnist -> data/mnist12.npz
"""
import gzip
import pathlib

import numpy as np

from .dataset import SIZE, normalise

ROOT = pathlib.Path(__file__).resolve().parent.parent


def read(kind):
    folder = ROOT / "data/mnist"
    with gzip.open(folder / f"{kind}-images-idx3-ubyte.gz") as f:
        images = np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(-1, 28, 28)
    with gzip.open(folder / f"{kind}-labels-idx1-ubyte.gz") as f:
        labels = np.frombuffer(f.read(), dtype=np.uint8, offset=8)
    return images, labels


def convert(images):
    out = np.zeros((len(images), SIZE * SIZE), dtype=np.uint8)
    for i, img in enumerate(images):
        bits = normalise(img.astype(np.float32))
        if bits is not None:
            out[i] = bits.reshape(-1)
    return out


def load():
    d = np.load(ROOT / "data/mnist12.npz")
    unpack = lambda a: np.unpackbits(a, axis=1)[:, :SIZE * SIZE]
    return (unpack(d["x_train"]), d["y_train"]), (unpack(d["x_test"]), d["y_test"])


if __name__ == "__main__":
    (xa, ya), (xb, yb) = read("train"), read("t10k")
    xa, xb = convert(xa), convert(xb)
    np.savez_compressed(ROOT / "data/mnist12.npz", x_train=np.packbits(xa, axis=1), y_train=ya, x_test=np.packbits(xb, axis=1), y_test=yb)
    print("train", xa.shape, "test", xb.shape)
    for k in range(3):
        print("\n".join("".join("#" if v else "." for v in row) for row in xb[k].reshape(SIZE, SIZE)), " label", yb[k], "\n")
