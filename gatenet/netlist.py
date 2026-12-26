"""Turns the trained gate network into a circuit that contains nothing but NAND gates.

Node numbering: 0 = constant 0, 1 = constant 1, then the inputs, then one node per NAND gate.
The builder simplifies while it builds (constants, double negation, identical gates are shared),
and `prune` removes every gate that no output depends on.
"""
import numpy as np


class Netlist:
    def __init__(self, n_inputs):
        self.n_inputs = n_inputs
        self.a, self.b = [], []              # inputs of NAND gate i (node id = first + i)
        self.first = 2 + n_inputs
        self._seen = {}
        self.outputs = {}

    def input(self, i):
        return 2 + i

    def nand(self, a, b):
        if a > b:
            a, b = b, a
        if a == 0:
            return 1                         # NAND(0, x) = 1
        if a == 1:
            a = b                            # NAND(1, x) = NOT x = NAND(x, x)
        if a == b and a >= self.first:       # NOT(NOT y) = y
            i = a - self.first
            if self.a[i] == self.b[i]:
                return self.a[i]
        if a == b == 1:
            return 0
        key = (a, b)
        if key not in self._seen:
            self.a.append(a); self.b.append(b)
            self._seen[key] = self.first + len(self.a) - 1
        return self._seen[key]

    # everything below is built from self.nand only
    def not_(self, a): return self.nand(a, a)
    def and_(self, a, b): return self.not_(self.nand(a, b))
    def or_(self, a, b): return self.nand(self.not_(a), self.not_(b))

    def xor(self, a, b):
        n = self.nand(a, b)
        return self.nand(self.nand(a, n), self.nand(b, n))

    def mux(self, a, b, sel):                # sel = 0 -> a, sel = 1 -> b
        return self.nand(self.nand(a, self.not_(sel)), self.nand(b, sel))

    def gate16(self, kind, a, b):
        """One of the 16 two-input gates (same numbering as gatenet.model)."""
        n = self.not_
        return [lambda: 0, lambda: self.and_(a, b), lambda: self.and_(a, n(b)), lambda: a, lambda: self.and_(n(a), b), lambda: b,
                lambda: self.xor(a, b), lambda: self.or_(a, b), lambda: n(self.or_(a, b)), lambda: n(self.xor(a, b)), lambda: n(b),
                lambda: self.nand(n(a), b), lambda: n(a), lambda: self.nand(a, n(b)), lambda: self.nand(a, b), lambda: 1][kind]()

    def full_adder(self, a, b, c):
        s1 = self.xor(a, b)
        return self.xor(s1, c), self.nand(self.nand(a, b), self.nand(s1, c))

    def popcount(self, bits):
        """How many of the bits are 1, as a binary number (LSB first). Built from full and half adders."""
        columns = {0: list(bits)}
        out, weight = [], 0
        while weight in columns:
            col = columns[weight]
            while len(col) > 1:
                if len(col) >= 3:
                    s, c = self.full_adder(col.pop(), col.pop(), col.pop())
                else:
                    x, y = col.pop(), col.pop()
                    s, c = self.xor(x, y), self.and_(x, y)
                col.insert(0, s)
                columns.setdefault(weight + 1, []).append(c)
            out.append(col[0] if col else 0)
            weight += 1
        return out

    def greater(self, x, y):
        """1 if number x > number y (bit lists, LSB first, same length)."""
        gt = 0
        for xi, yi in zip(x, y):
            gt = self.or_(self.and_(xi, self.not_(yi)), self.and_(self.not_(self.xor(xi, yi)), gt))
        return gt

    def argmax(self, numbers):
        """One line per number; exactly the line of the largest number is 1 (first one wins a tie)."""
        best, lines = numbers[0], [1]
        for num in numbers[1:]:
            g = self.greater(num, best)
            best = [self.mux(bi, ni, g) for bi, ni in zip(best, num)]
            lines = [self.and_(l, self.not_(g)) for l in lines] + [g]
        return lines

    # ---- housekeeping ----
    def prune(self):
        """Drop gates no output needs and renumber. `outputs` maps a name to a list of node ids."""
        need = np.zeros(self.first + len(self.a), dtype=bool)
        for ids in self.outputs.values():
            need[list(ids)] = True
        for i in range(len(self.a) - 1, -1, -1):
            if need[self.first + i]:
                need[self.a[i]] = need[self.b[i]] = True
        new_id = np.arange(self.first + len(self.a))
        keep = [i for i in range(len(self.a)) if need[self.first + i]]
        self.kept = keep                       # which old gates survived (lets callers carry per-gate labels across)
        for k, i in enumerate(keep):
            new_id[self.first + i] = self.first + k
        self.a = [int(new_id[self.a[i]]) for i in keep]
        self.b = [int(new_id[self.b[i]]) for i in keep]
        self.outputs = {name: [int(new_id[n]) for n in ids] for name, ids in self.outputs.items()}
        self._seen = {(a, b): self.first + i for i, (a, b) in enumerate(zip(self.a, self.b))}

    def levels(self):
        """Longest path from an input to each gate (0 for inputs and constants)."""
        lev = [0] * (self.first + len(self.a))
        for i, (a, b) in enumerate(zip(self.a, self.b)):
            lev[self.first + i] = 1 + max(lev[a], lev[b])
        return lev

    def evaluate(self, x):
        """x: (samples, n_inputs) of 0/1. Returns boolean values of every node, shape (nodes, samples)."""
        x = np.asarray(x, dtype=bool)
        values = np.empty((self.first + len(self.a), len(x)), dtype=bool)
        values[0], values[1] = False, True
        values[2:self.first] = x.T
        for i, (a, b) in enumerate(zip(self.a, self.b)):
            values[self.first + i] = ~(values[a] & values[b])
        return values


def from_gatenet(net):
    """The whole classifier as NAND gates: gate layers, one counter per class, and the 'largest count wins' circuit."""
    nl = Netlist(net.n_in)
    nodes = [nl.input(i) for i in range(net.n_in)]
    for a_idx, b_idx, kinds in zip(net.ia, net.ib, net.kinds()):
        nodes = [nl.gate16(int(k), nodes[a], nodes[b]) for a, b, k in zip(a_idx, b_idx, kinds)]
    group = len(nodes) // net.n_classes
    counts = [nl.popcount(nodes[c * group:(c + 1) * group]) for c in range(net.n_classes)]
    width = max(len(c) for c in counts)
    counts = [c + [0] * (width - len(c)) for c in counts]
    nl.outputs = {"winner": nl.argmax(counts), "last_layer": nodes, **{f"count{c}": bits for c, bits in enumerate(counts)}}
    nl.prune()
    nl.learned_gates = max(nl.outputs["last_layer"]) - nl.first + 1     # gates before this index are the learned part
    return nl
