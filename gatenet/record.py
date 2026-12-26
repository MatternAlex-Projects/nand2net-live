"""Train once more, with the same settings and seed, and record how the gates find their roles (for docs/visual/training.js).
Run: python3 -m gatenet.record     (does not touch gatenet/trained.npz)"""
import json
import pathlib

import numpy as np

from . import train

ROOT = pathlib.Path(__file__).resolve().parent.parent
frames = []


def snap(epoch, net, loss, acc, acc_hand):
    layers = []
    for lg, k in zip(net.logits, net.kinds()):
        p = np.exp(net.beta * (lg - lg.max(1, keepdims=True)))
        p /= p.sum(1, keepdims=True)
        layers.append({"hist": np.bincount(k, minlength=16).tolist(), "commit": round(float(p.max(1).mean()), 4),
                       "settled": round(float((p.max(1) > 0.9).mean()), 4)})
    frames.append({"epoch": epoch + 1, "loss": round(loss, 4), "fonts": round(acc, 4), "hand": round(acc_hand, 4),
                   "beta": round(float(net.beta), 3), "layers": layers, "l1": net.kinds()[0].tolist()})


if __name__ == "__main__":
    net, acc, acc_hand = train.main(save=False, on_epoch=snap)
    (ROOT / "docs/visual/training.js").write_text("window.TRAINING = " + json.dumps({"frames": frames, "final_hand": round(acc_hand, 4)}, separators=(",", ":")) + ";\n")
    print("recorded", len(frames), "epochs; final handwriting", acc_hand)
