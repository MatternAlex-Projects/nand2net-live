"""A network made of logic gates that learns (differentiable logic gate network, after Petersen et al. 2022).

Every gate has two fixed, randomly chosen inputs. What is learned is WHICH of the 16 possible two-input gates it is.
During training a gate is a soft mixture of all 16 (values between 0 and 1); afterwards the strongest one wins
and the network is plain logic. Written in numpy with hand-derived gradients, no ML library.
"""
import numpy as np
from scipy import sparse

GATE_NAMES = ["FALSE", "A AND B", "A AND NOT B", "A", "NOT A AND B", "B", "XOR", "OR",
              "NOR", "XNOR", "NOT B", "A OR NOT B", "NOT A", "NOT A OR B", "NAND", "TRUE"]
# gate(a, b) = c0 + c1*a + c2*b + c3*a*b  (exact for 0/1, smooth in between)
COEFF = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, -1], [0, 1, 0, 0], [0, 0, 1, -1], [0, 0, 1, 0], [0, 1, 1, -2], [0, 1, 1, -1],
                  [1, -1, -1, 1], [1, -1, -1, 2], [1, 0, -1, 0], [1, 0, -1, 1], [1, -1, 0, 0], [1, -1, 0, 1], [1, 0, 0, -1], [1, 0, 0, 0]], dtype=np.float32)


def hard_gate(kind, a, b):
    """The 16 gates on boolean arrays."""
    return [np.zeros_like(a), a & b, a & ~b, a, ~a & b, b, a ^ b, a | b,
            ~(a | b), ~(a ^ b), ~b, a | ~b, ~a, ~a | b, ~(a & b), np.ones_like(a)][kind]


class GateNet:
    def __init__(self, n_in, widths, n_classes=10, seed=0, tau=10.0, grid=None):
        """grid=12 wires the first layer locally: both inputs of a gate are pixels next to each other on a 12x12 image."""
        rng = np.random.default_rng(seed)
        assert widths[-1] % n_classes == 0
        self.n_in, self.widths, self.n_classes, self.tau = n_in, list(widths), n_classes, tau
        self.ia, self.ib, self.logits = [], [], []
        prev = n_in
        for w in widths:
            # every output of the previous layer is used at least once, the rest is random
            a = np.concatenate([rng.permutation(prev), rng.integers(0, prev, max(0, w - prev))])[:w]
            b = rng.integers(0, prev, w)
            b = np.where(b == a, (b + 1 + rng.integers(0, prev - 1, w)) % prev, b)
            if grid and prev == n_in:          # neighbours see strokes and edges; random far-apart pixels rarely do
                a = np.concatenate([rng.permutation(prev) for _ in range(w // prev + 1)])[:w]
                y = np.clip(a // grid + rng.integers(-1, 2, w), 0, grid - 1)
                x = np.clip(a % grid + rng.integers(-1, 2, w), 0, grid - 1)
                b = y * grid + x
                b = np.where(b == a, np.where(a % grid < grid - 1, a + 1, a - 1), b)
            logit = np.zeros((w, 16), dtype=np.float32)
            logit[:, 3] = 5.0                      # start as "pass input A through": keeps signals alive in deep nets
            self.ia.append(a); self.ib.append(b); self.logits.append(logit)
            prev = w
        self._sparse()
        self.m = [np.zeros_like(l) for l in self.logits]
        self.v = [np.zeros_like(l) for l in self.logits]
        self.t = 0
        self.beta = 1.0        # sharpness of the gate choice; raised during training so every gate commits to one type

    def _sparse(self):
        self.sa, self.sb = [], []
        prev = self.n_in
        for a, b in zip(self.ia, self.ib):
            w = len(a)
            ones, rows = np.ones(w, dtype=np.float32), np.arange(w)
            self.sa.append(sparse.csr_matrix((ones, (rows, a)), shape=(w, prev)))
            self.sb.append(sparse.csr_matrix((ones, (rows, b)), shape=(w, prev)))
            prev = w

    # ---- soft network (training) ----
    def forward(self, x):
        cache, h = [], x.astype(np.float32)
        for a_idx, b_idx, logit in zip(self.ia, self.ib, self.logits):
            p = np.exp(self.beta * (logit - logit.max(1, keepdims=True)))
            p /= p.sum(1, keepdims=True)
            w = p @ COEFF                                  # (gates, 4)
            a, b = h[:, a_idx], h[:, b_idx]
            out = w[:, 0] + w[:, 1] * a + w[:, 2] * b + w[:, 3] * a * b
            cache.append((a, b, p, w))
            h = out
        scores = h.reshape(len(x), self.n_classes, -1).sum(2) / self.tau
        return scores, cache

    def train_step(self, x, y, lr=0.01, input_grad=False):
        """One Adam step. With input_grad=True also returns the gradient of the loss with respect to x (for layers in front)."""
        scores, cache = self.forward(x)
        if getattr(self, "margin", 0):          # additive margin: the right digit must win by `margin` votes before the loss is small
            scores = scores.copy(); scores[np.arange(len(y)), y] -= self.margin / self.tau
        z = scores - scores.max(1, keepdims=True)
        prob = np.exp(z); prob /= prob.sum(1, keepdims=True)
        loss = -np.log(prob[np.arange(len(y)), y] + 1e-9).mean()
        d = prob; d[np.arange(len(y)), y] -= 1
        d /= len(y) * self.tau
        g = np.repeat(d, self.widths[-1] // self.n_classes, axis=1)      # gradient at last layer outputs
        self.t += 1
        for layer in reversed(range(len(self.widths))):
            a, b, p, w = cache[layer]
            dw = np.stack([g.sum(0), (g * a).sum(0), (g * b).sum(0), (g * a * b).sum(0)], axis=1)   # (gates, 4)
            dp = dw @ COEFF.T                                                                       # (gates, 16)
            dlogit = self.beta * p * (dp - (p * dp).sum(1, keepdims=True))
            if layer or input_grad:
                ga = g * (w[:, 1] + w[:, 3] * b)
                gb = g * (w[:, 2] + w[:, 3] * a)
                g = ga @ self.sa[layer] + gb @ self.sb[layer]
            self.m[layer] = 0.9 * self.m[layer] + 0.1 * dlogit
            self.v[layer] = 0.999 * self.v[layer] + 0.001 * dlogit ** 2
            mh, vh = self.m[layer] / (1 - 0.9 ** self.t), self.v[layer] / (1 - 0.999 ** self.t)
            self.logits[layer] -= lr * mh / (np.sqrt(vh) + 1e-8)
        return (loss, g) if input_grad else loss

    # ---- hard network (after training): pure logic ----
    def kinds(self):
        return [l.argmax(1) for l in self.logits]

    def hard_layers(self, x):
        """Outputs of every layer as boolean arrays."""
        h, layers = x.astype(bool), []
        for a_idx, b_idx, kinds in zip(self.ia, self.ib, self.kinds()):
            a, b = h[:, a_idx], h[:, b_idx]
            out = np.empty_like(a)
            for k in range(16):
                sel = kinds == k
                if sel.any():
                    out[:, sel] = hard_gate(k, a[:, sel], b[:, sel])
            layers.append(out)
            h = out
        return layers

    def hard_scores(self, x):
        return self.hard_layers(x)[-1].reshape(len(x), self.n_classes, -1).sum(2)

    def predict(self, x):
        return self.hard_scores(x).argmax(1)

    def save(self, path):
        np.savez_compressed(path, n_in=self.n_in, widths=self.widths, n_classes=self.n_classes,
                            **{f"ia{i}": a for i, a in enumerate(self.ia)}, **{f"ib{i}": b for i, b in enumerate(self.ib)},
                            **{f"kind{i}": k.astype(np.uint8) for i, k in enumerate(self.kinds())})

    @classmethod
    def load(cls, path):
        d = np.load(path)
        net = cls.__new__(cls)
        net.n_in, net.widths, net.n_classes, net.tau = int(d["n_in"]), [int(w) for w in d["widths"]], int(d["n_classes"]), 10.0
        net.ia = [d[f"ia{i}"] for i in range(len(net.widths))]
        net.ib = [d[f"ib{i}"] for i in range(len(net.widths))]
        net.logits = [np.eye(16, dtype=np.float32)[d[f"kind{i}"]] for i in range(len(net.widths))]
        return net
