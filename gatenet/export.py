"""Write the NAND circuit for the visual lab.  Run: python3 -m gatenet.export  ->  docs/visual/gatenet.js"""
import json
import pathlib

import numpy as np

from . import mnist
from .dataset import load
from .model import GateNet
from .netlist import from_gatenet

ROOT = pathlib.Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    net = GateNet.load(ROOT / "gatenet/trained.npz")
    nl = from_gatenet(net)
    (_, _), (x, y) = load()
    (_, _), (xh, yh) = mnist.load()

    def accuracy(xs, ys):
        v = nl.evaluate(xs)
        return round(float((np.stack([v[n] for n in nl.outputs["winner"]], axis=1).argmax(1) == ys).mean()) * 100, 1)
    data = {"inputs": nl.n_inputs, "a": nl.a, "b": nl.b, "winner": nl.outputs["winner"],
            "counts": [nl.outputs[f"count{c}"] for c in range(10)], "learned": int(nl.learned_gates),
            "group": net.widths[-1] // 10, "layers": net.widths,
            "accuracy_fonts": accuracy(x, y), "tested_fonts": int(len(y)), "accuracy_hand": accuracy(xh, yh), "tested_hand": int(len(yh)), "depth": max(nl.levels()),
            "l1": {"a": net.ia[0].tolist(), "b": net.ib[0].tolist(), "k": net.kinds()[0].tolist()}}
    (ROOT / "docs/visual/gatenet.js").write_text("window.GATENET = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(len(nl.a), "NAND gates,", data["learned"], "learned, depth", data["depth"], "| handwriting", data["accuracy_hand"], "% | fonts", data["accuracy_fonts"], "%")
