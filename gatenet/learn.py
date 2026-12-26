"""Learn a NAND circuit from examples: binary feature rows and class labels -> trained gate network -> pure NAND.
Small and quick on purpose (seconds to a minute). Reports accuracy on held-out rows and the size of the circuit."""
import numpy as np

from .model import GateNet
from .netlist import from_gatenet


def learn(rows, labels, width=256, layers=3, group=16, epochs=60, seed=0, test_share=0.2):
    x = np.asarray(rows, dtype=np.uint8)
    y = np.asarray(labels, dtype=int)
    if x.ndim != 2 or len(x) != len(y) or len(x) < 4:
        raise ValueError("need at least 4 rows of equal length and one label per row")
    if not set(np.unique(x)) <= {0, 1}:
        raise ValueError("features must be 0 or 1")
    classes = int(y.max()) + 1
    if classes < 2 or y.min() < 0:
        raise ValueError("labels must be 0, 1, 2, ...")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    n_test = max(1, int(len(x) * test_share)) if len(x) >= 10 else 0
    test, train = order[:n_test], order[n_test:]
    net = GateNet(x.shape[1], [width] * (layers - 1) + [classes * group], n_classes=classes, seed=seed, tau=max(1.0, group / 8))
    for logit in net.logits:
        logit[:, 3] = 3.0
    batch = min(100, len(train))
    for epoch in range(epochs):
        net.beta = 1 + 3 * epoch / max(1, epochs - 1)
        lr = 0.05 if epoch < epochs * 0.7 else 0.0125
        perm = rng.permutation(train)
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            if len(idx):
                net.train_step(x[idx], y[idx], lr)
    acc = lambda idx: float((net.predict(x[idx]) == y[idx]).mean()) if len(idx) else None
    nl = from_gatenet(net)
    v = nl.evaluate(x)
    nand_pred = np.stack([v[n] for n in nl.outputs["winner"]], axis=1).argmax(1)
    return {"net": net, "netlist": nl, "classes": classes, "train_accuracy": acc(train), "test_accuracy": acc(test),
            "test_rows": int(len(test)), "nand_gates": len(nl.a), "depth": max(nl.levels()),
            "nand_equals_model": bool((nand_pred == net.predict(x)).all())}
