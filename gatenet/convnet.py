"""Convolutional logic gate network: small learned logic trees slide over the picture (same gates at every place),
an OR over each 2 x 2 block, then the random-wired gate layers from model.py, then the vote count.
Idea after Petersen et al., "Convolutional Differentiable Logic Gate Networks" (2024); this is my own small numpy version.

Why: in the first network every gate looks at two fixed pixels. A tree that is the same at every place sees a stroke
wherever it is, and the OR lets it move by a pixel. That should make the circuit less dependent on single pixels.
"""
import numpy as np

from .model import COEFF, GateNet, hard_gate

SIDE, WIN = 12, 3
OUT = SIDE - WIN + 1          # 10 x 10 places
POOL = OUT // 2               # 5 x 5 after the OR


def patches(x):
    img = x.reshape(len(x), SIDE, SIDE)
    return np.stack([img[:, dy:dy + OUT, dx:dx + OUT] for dy in range(WIN) for dx in range(WIN)], axis=-1)   # (n,10,10,9)


def softmax(logit, beta):
    p = np.exp(beta * (logit - logit.max(-1, keepdims=True)))
    return p / p.sum(-1, keepdims=True)


class ConvGateNet:
    """K trees of 7 gates (4 leaves -> 2 -> 1). Leaf j of tree c reads window pixels ia[c,j] and ib[c,j]."""

    def __init__(self, channels=32, widths=(2000, 2000, 1000), seed=0, tau=2.0):
        rng = np.random.default_rng(seed)
        self.K = channels
        self.ia = rng.integers(0, 9, (channels, 4))
        self.ib = (self.ia + rng.integers(1, 9, (channels, 4))) % 9          # always a different pixel
        self.logits = rng.normal(0, 1, (channels, 7, 16)).astype(np.float32)
        self.logits[:, 4:, 3] += 2.0                                         # upper tree gates start close to "pass A"
        self.dense = GateNet(POOL * POOL * channels, list(widths), seed=seed + 1, tau=tau)
        for logit in self.dense.logits:
            logit[:, 3] = 3.0
        self.m, self.v, self.t = np.zeros_like(self.logits), np.zeros_like(self.logits), 0
        self.beta = 1.0

    # ---- soft (training) ----
    def conv_forward(self, P):
        p = softmax(self.logits, self.beta)
        w = p @ COEFF                                                         # (K,7,4)
        A, B = P[..., self.ia], P[..., self.ib]                               # (n,10,10,K,4)
        g = lambda w, a, b: w[..., 0] + w[..., 1] * a + w[..., 2] * b + w[..., 3] * a * b
        L = g(w[:, :4], A, B)
        a2, b2 = L[..., [0, 2]], L[..., [1, 3]]
        M = g(w[:, 4:6], a2, b2)
        a3, b3 = M[..., 0], M[..., 1]
        O = g(w[:, 6], a3, b3)                                                # (n,10,10,K)
        blocks = O.reshape(len(P), POOL, 2, POOL, 2, self.K)
        F = blocks.max(axis=(2, 4))                                           # soft OR = max
        return F.reshape(len(P), -1), (p, w, A, B, a2, b2, a3, b3, blocks, F)

    def conv_backward(self, gF, cache):
        p, w, A, B, a2, b2, a3, b3, blocks, F = cache
        n = len(A)
        gF = gF.reshape(n, POOL, 1, POOL, 1, self.K)
        mask = blocks == F.reshape(n, POOL, 1, POOL, 1, self.K)
        mask = mask / mask.sum(axis=(2, 4), keepdims=True)
        gO = (gF * mask).reshape(n, OUT, OUT, self.K)
        S = (0, 1, 2)
        dw = np.zeros((self.K, 7, 4), dtype=np.float64)
        dw[:, 6] = np.stack([gO.sum(S), (gO * a3).sum(S), (gO * b3).sum(S), (gO * a3 * b3).sum(S)], -1)
        gM = np.stack([gO * (w[:, 6, 1] + w[:, 6, 3] * b3), gO * (w[:, 6, 2] + w[:, 6, 3] * a3)], -1)
        dw[:, 4:6] = np.stack([gM.sum(S), (gM * a2).sum(S), (gM * b2).sum(S), (gM * a2 * b2).sum(S)], -1)
        ga2 = gM * (w[:, 4:6, 1] + w[:, 4:6, 3] * b2)
        gb2 = gM * (w[:, 4:6, 2] + w[:, 4:6, 3] * a2)
        gL = np.stack([ga2[..., 0], gb2[..., 0], ga2[..., 1], gb2[..., 1]], -1)
        dw[:, :4] = np.stack([gL.sum(S), (gL * A).sum(S), (gL * B).sum(S), (gL * A * B).sum(S)], -1)
        dp = dw @ COEFF.T
        return self.beta * p * (dp - (p * dp).sum(-1, keepdims=True))

    def train_step(self, x, y, lr):
        F, cache = self.conv_forward(patches(x.astype(np.float32)))
        self.dense.beta = self.beta
        loss, gF = self.dense.train_step(F, y, lr, input_grad=True)
        d = self.conv_backward(gF, cache)
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * d
        self.v = 0.999 * self.v + 0.001 * d ** 2
        self.logits -= (lr * (self.m / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.999 ** self.t)) + 1e-8)).astype(np.float32)
        return loss

    def soft_loss(self, x, y):
        F, _ = self.conv_forward(patches(x.astype(np.float32)))
        scores, _ = self.dense.forward(F)
        z = scores - scores.max(1, keepdims=True)
        return float(-(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean())

    # ---- hard (pure logic) ----
    def kinds(self):
        return self.logits.argmax(-1)

    def hard_features(self, x):
        P = patches(x.astype(bool))
        k = self.kinds()
        out = np.empty((len(x), OUT, OUT, self.K), dtype=bool)
        for c in range(self.K):
            L = [hard_gate(k[c, j], P[..., self.ia[c, j]], P[..., self.ib[c, j]]) for j in range(4)]
            M = [hard_gate(k[c, 4], L[0], L[1]), hard_gate(k[c, 5], L[2], L[3])]
            out[..., c] = hard_gate(k[c, 6], M[0], M[1])
        return out.reshape(len(x), POOL, 2, POOL, 2, self.K).any(axis=(2, 4)).reshape(len(x), -1)

    def hard_scores(self, x):
        return self.dense.hard_scores(self.hard_features(x))

    def predict(self, x):
        out = []
        for i in range(0, len(x), 2000):
            out.append(self.hard_scores(x[i:i + 2000]).argmax(1))
        return np.concatenate(out)

    # ---- files ----
    def save(self, path):
        d = self.dense
        np.savez_compressed(path, K=self.K, ia=self.ia, ib=self.ib, kinds=self.kinds().astype(np.uint8), widths=d.widths,
                            **{f"dia{i}": a for i, a in enumerate(d.ia)}, **{f"dib{i}": b for i, b in enumerate(d.ib)},
                            **{f"dkind{i}": k.astype(np.uint8) for i, k in enumerate(d.kinds())})

    @classmethod
    def load(cls, path):
        f = np.load(path)
        net = cls.__new__(cls)
        net.K, net.ia, net.ib = int(f["K"]), f["ia"], f["ib"]
        net.logits = np.eye(16, dtype=np.float32)[f["kinds"]]
        widths = [int(w) for w in f["widths"]]
        d = GateNet.__new__(GateNet)
        d.n_in, d.widths, d.n_classes, d.tau = POOL * POOL * net.K, widths, 10, 2.0
        d.ia = [f[f"dia{i}"] for i in range(len(widths))]
        d.ib = [f[f"dib{i}"] for i in range(len(widths))]
        d.logits = [np.eye(16, dtype=np.float32)[f[f"dkind{i}"]] for i in range(len(widths))]
        net.dense = d
        return net


def to_netlist(net):
    """The convolutional classifier as NAND gates: trees at all 100 places, OR per 2 x 2 block, gate layers, counters, argmax."""
    from .netlist import Netlist
    nl = Netlist(SIDE * SIDE)
    k = net.kinds()
    pix = lambda y, x: nl.input(y * SIDE + x)
    tree = {}
    for oy in range(OUT):
        for ox in range(OUT):
            win = [pix(oy + dy, ox + dx) for dy in range(WIN) for dx in range(WIN)]
            for c in range(net.K):
                L = [nl.gate16(int(k[c, j]), win[net.ia[c, j]], win[net.ib[c, j]]) for j in range(4)]
                M = [nl.gate16(int(k[c, 4]), L[0], L[1]), nl.gate16(int(k[c, 5]), L[2], L[3])]
                tree[oy, ox, c] = nl.gate16(int(k[c, 6]), M[0], M[1])
    feats = []
    for py in range(POOL):
        for px in range(POOL):
            for c in range(net.K):
                v = [tree[2 * py + dy, 2 * px + dx, c] for dy in (0, 1) for dx in (0, 1)]
                feats.append(nl.or_(nl.or_(v[0], v[1]), nl.or_(v[2], v[3])))
    nodes = feats
    for a_idx, b_idx, kinds in zip(net.dense.ia, net.dense.ib, net.dense.kinds()):
        nodes = [nl.gate16(int(kk), nodes[a], nodes[b]) for a, b, kk in zip(a_idx, b_idx, kinds)]
    group = len(nodes) // 10
    counts = [nl.popcount(nodes[c * group:(c + 1) * group]) for c in range(10)]
    width = max(len(c) for c in counts)
    counts = [c + [0] * (width - len(c)) for c in counts]
    nl.outputs = {"winner": nl.argmax(counts), "last_layer": nodes, **{f"count{c}": bits for c, bits in enumerate(counts)}}
    nl.prune()
    nl.learned_gates = max(nl.outputs["last_layer"]) - nl.first + 1
    return nl
