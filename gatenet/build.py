"""Word-level circuit builder: numbers in, numbers out, NAND gates only.

    inputs  {"a": 8, "b": 8}                  name -> width in bits (unsigned)
    outputs {"p": "a * b", "big": "a > b"}    name -> expression

Expressions use Python syntax: + - * & | ^ ~ << >> (shift by a constant), == != < <= > >=,
`x if c else y`, a[3] (one bit), a[0:4] (bits 0..3), and the functions popcount(x), max(x, y), min(x, y), cat(hi, lo).
All numbers are unsigned. Widths grow so that nothing overflows (a + b has one bit more than the wider input,
a * b has the sum of both widths), except `-`, which wraps around at the wider width, and `~`, which keeps the width.

Every expression is compiled twice from the same syntax tree: once into NAND gates and once into plain integer
arithmetic. The circuit is then checked against the integers on every input combination (up to 18 input bits)
or on 20,000 random and edge-case inputs, and optionally inside the Verilator Verilog simulator.
"""
import ast
import pathlib
import subprocess
import tempfile

import numpy as np

from .netlist import Netlist

MAX_WIDTH = 62
FUNCS = ("popcount", "max", "min", "cat")


class BuildError(ValueError):
    pass


def _parse(text):
    try:
        return ast.parse(text, mode="eval").body
    except SyntaxError as e:
        raise BuildError(f"cannot read {text!r}: {e.msg}")


def _const(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool) and node.value >= 0:
        return node.value
    raise BuildError("expected a non-negative whole number here")


class _Compiler:
    """Walks the expression tree. Values are (bits, ints): a list of node ids (LSB first) and a numpy uint64 array."""

    def __init__(self, nl, env_bits, env_ints, n_samples):
        self.nl, self.env_bits, self.env_ints, self.n = nl, env_bits, env_ints, n_samples
        self.parts = {}
        self._lev = [0] * nl.first

    def _count(self, label, fn):
        before = len(self.nl.a)
        out = fn()
        self.parts[label] = self.parts.get(label, 0) + len(self.nl.a) - before
        return out

    # ---- gate helpers on bit lists ----
    def _ext(self, x, w):
        return list(x[:w]) + [0] * max(0, w - len(x))

    def level(self, node):
        """Longest NAND path to a node (kept up to date as gates are added)."""
        lev, nl = self._lev, self.nl
        while len(lev) < nl.first + len(nl.a):
            i = len(lev) - nl.first
            lev.append(1 + max(lev[nl.a[i]], lev[nl.b[i]]))
        return lev[node]

    def _add_columns(self, columns, width):
        """Add up columns of bits (column k has weight 2^k). Always combines the bits that are ready earliest,
        so the circuit stays shallow (the idea behind Wallace and Dadda multipliers)."""
        nl = self.nl
        out = []
        for weight in range(width):
            col = list(columns.get(weight, []))
            while len(col) > 1:
                col.sort(key=self.level)
                if len(col) >= 3:
                    s, c = nl.full_adder(col.pop(0), col.pop(0), col.pop(0))
                else:
                    x, y = col.pop(0), col.pop(0)
                    s, c = nl.xor(x, y), nl.and_(x, y)
                col.append(s)
                columns.setdefault(weight + 1, []).append(c)
            out.append(col[0] if col else 0)
        return out

    def _or_all(self, bits):
        acc = 0
        for b in bits:
            acc = self.nl.or_(acc, b)
        return acc

    def _equal(self, x, y):
        w = max(len(x), len(y))
        x, y = self._ext(x, w), self._ext(y, w)
        return self.nl.not_(self._or_all([self.nl.xor(a, b) for a, b in zip(x, y)]))

    def _greater(self, x, y):
        w = max(len(x), len(y))
        return self.nl.greater(self._ext(x, w), self._ext(y, w))

    # ---- the walk ----
    def go(self, node):
        nl, mask = self.nl, lambda w: np.uint64((1 << w) - 1)
        if isinstance(node, ast.Name):
            if node.id not in self.env_bits:
                raise BuildError(f"unknown input {node.id!r}")
            return self.env_bits[node.id], self.env_ints[node.id]
        if isinstance(node, ast.Constant):
            v = _const(node)
            w = max(1, v.bit_length())
            if w > MAX_WIDTH:
                raise BuildError("number too large")
            return [(v >> i) & 1 for i in range(w)], np.full(self.n, v, dtype=np.uint64)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            bits, ints = self.go(node.operand)
            return self._count("not", lambda: [nl.not_(b) for b in bits]), (~ints) & mask(len(bits))
        if isinstance(node, ast.BinOp):
            op = type(node.op)
            if op in (ast.LShift, ast.RShift):
                bits, ints = self.go(node.left)
                k = _const(node.right)
                if op is ast.LShift:
                    if len(bits) + k > MAX_WIDTH:
                        raise BuildError("result wider than 62 bits")
                    return [0] * k + bits, ints << np.uint64(k)
                return (bits[k:] or [0]), ints >> np.uint64(k)
            (xb, xi), (yb, yi) = self.go(node.left), self.go(node.right)
            w = max(len(xb), len(yb))
            if op in (ast.BitAnd, ast.BitOr, ast.BitXor):
                f = {ast.BitAnd: nl.and_, ast.BitOr: nl.or_, ast.BitXor: nl.xor}[op]
                name = {ast.BitAnd: "and", ast.BitOr: "or", ast.BitXor: "xor"}[op]
                g = {ast.BitAnd: np.bitwise_and, ast.BitOr: np.bitwise_or, ast.BitXor: np.bitwise_xor}[op]
                return self._count(name, lambda: [f(a, b) for a, b in zip(self._ext(xb, w), self._ext(yb, w))]), g(xi, yi)
            if op is ast.Add:
                if w + 1 > MAX_WIDTH:
                    raise BuildError("result wider than 62 bits")
                cols = {i: [b for b in (self._ext(xb, w)[i], self._ext(yb, w)[i]) if b != 0] for i in range(w)}
                return self._count("add", lambda: self._add_columns(cols, w + 1)), xi + yi
            if op is ast.Sub:
                cols = {i: [self._ext(xb, w)[i], nl.not_(self._ext(yb, w)[i])] for i in range(w)}
                cols[0].append(1)
                return self._count("subtract", lambda: self._add_columns(cols, w)), (xi - yi) & mask(w)
            if op is ast.Mult:
                if len(xb) + len(yb) > MAX_WIDTH:
                    raise BuildError("result wider than 62 bits")
                def mul():
                    cols = {}
                    for i, a in enumerate(xb):
                        for j, b in enumerate(yb):
                            p = nl.and_(a, b)
                            if p != 0:
                                cols.setdefault(i + j, []).append(p)
                    return self._add_columns(cols, len(xb) + len(yb))
                return self._count("multiply", mul), xi * yi
            raise BuildError(f"operator {op.__name__} is not available (use + - * & | ^ << >>)")
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1:
                raise BuildError("one comparison at a time, e.g. (a < b) & (b < c)")
            (xb, xi), (yb, yi) = self.go(node.left), self.go(node.comparators[0])
            op = type(node.ops[0])
            table = {ast.Eq: (lambda: self._equal(xb, yb), xi == yi), ast.NotEq: (lambda: nl.not_(self._equal(xb, yb)), xi != yi),
                     ast.Gt: (lambda: self._greater(xb, yb), xi > yi), ast.Lt: (lambda: self._greater(yb, xb), xi < yi),
                     ast.GtE: (lambda: nl.not_(self._greater(yb, xb)), xi >= yi), ast.LtE: (lambda: nl.not_(self._greater(xb, yb)), xi <= yi)}
            if op not in table:
                raise BuildError("comparisons: == != < <= > >=")
            f, ref = table[op]
            return [self._count("compare", f)], ref.astype(np.uint64)
        if isinstance(node, ast.IfExp):
            (cb, ci), (xb, xi), (yb, yi) = self.go(node.test), self.go(node.body), self.go(node.orelse)
            w = max(len(xb), len(yb))
            def sel():
                c = self._or_all(cb)
                return [nl.mux(b, a, c) for a, b in zip(self._ext(xb, w), self._ext(yb, w))]
            return self._count("choose", sel), np.where(ci != 0, xi, yi)
        if isinstance(node, ast.Subscript):
            bits, ints = self.go(node.value)
            s = node.slice
            if isinstance(s, ast.Slice):
                lo = _const(s.lower) if s.lower else 0
                hi = _const(s.upper) if s.upper else len(bits)
                if not 0 <= lo < hi:
                    raise BuildError("slice a[lo:hi] needs lo < hi")
                return self._ext(bits[lo:hi], hi - lo), (ints >> np.uint64(lo)) & mask(hi - lo)
            k = _const(s)
            return [bits[k] if k < len(bits) else 0], (ints >> np.uint64(k)) & np.uint64(1)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCS:
            args = [self.go(a) for a in node.args]
            name = node.func.id
            if name == "popcount" and len(args) == 1:
                bits, ints = args[0]
                ref = np.zeros(self.n, dtype=np.uint64)
                for i in range(len(bits)):
                    ref += (ints >> np.uint64(i)) & np.uint64(1)
                return self._count("popcount", lambda: self.nl.popcount(list(bits))), ref
            if name in ("max", "min") and len(args) == 2:
                (xb, xi), (yb, yi) = args
                w = max(len(xb), len(yb))
                def mm():
                    g = self._greater(xb, yb)
                    x, y = self._ext(xb, w), self._ext(yb, w)
                    return [nl.mux(b, a, g) if name == "max" else nl.mux(a, b, g) for a, b in zip(x, y)]
                return self._count(name, mm), (np.maximum if name == "max" else np.minimum)(xi, yi)
            if name == "cat" and len(args) == 2:
                (hb, hi), (lb, li) = args
                if len(hb) + len(lb) > MAX_WIDTH:
                    raise BuildError("result wider than 62 bits")
                return lb + hb, (hi << np.uint64(len(lb))) | li
            raise BuildError(f"{name} takes {'one argument' if name == 'popcount' else 'two arguments'}")
        raise BuildError(f"not allowed here: {ast.unparse(node)}")


def _vectors(inputs, total, samples, seed):
    if total <= 18:
        rows = np.arange(2 ** total, dtype=np.uint64)
        return rows, True
    rng = np.random.default_rng(seed)
    rows = [rng.integers(0, 2, total).astype(np.uint64) for _ in range(samples)]
    words = []
    edges = [0, None, "alt", "alt2"]                     # all zero, all one per input, patterns
    for e in edges:
        bits = []
        for name, w in inputs.items():
            if e == 0:
                bits += [0] * w
            elif e is None:
                bits += [1] * w
            else:
                bits += [(i + (e == "alt2")) % 2 for i in range(w)]
        words.append(np.array(bits, dtype=np.uint64))
    return np.stack(words + rows), False


def build(inputs, outputs, widths=None, samples=20000, seed=0):
    if not inputs or not outputs:
        raise BuildError("need at least one input and one output")
    for name, w in inputs.items():
        if not name.isidentifier() or name in FUNCS:
            raise BuildError(f"bad input name {name!r}")
        if not 1 <= int(w) <= 32:
            raise BuildError(f"input {name}: width 1 to 32 bits")
    inputs = {k: int(v) for k, v in inputs.items()}
    total = sum(inputs.values())
    vec, exhaustive = _vectors(inputs, total, samples, seed)
    n = len(vec)
    # input bits of every sample
    if exhaustive:
        xbits = np.stack([(vec >> np.uint64(i)) & np.uint64(1) for i in range(total)], axis=1)
    else:
        xbits = vec
    env_bits, env_ints, pos = {}, {}, 0
    for name, w in inputs.items():
        env_bits[name] = [2 + pos + i for i in range(w)]
        env_ints[name] = sum(xbits[:, pos + i] << np.uint64(i) for i in range(w))
        pos += w
    nl = Netlist(total)
    comp = _Compiler(nl, env_bits, env_ints, n)
    refs, outs = {}, {}
    for name, text in outputs.items():
        if not name.isidentifier() or name in inputs:
            raise BuildError(f"bad output name {name!r}")
        bits, ints = comp.go(_parse(text))
        w = int((widths or {}).get(name, len(bits)))
        if not 1 <= w <= MAX_WIDTH:
            raise BuildError(f"output {name}: width 1 to 62 bits")
        bits = comp._ext(bits, w)
        refs[name] = ints & np.uint64((1 << w) - 1)
        outs[name] = bits
    nl.outputs = {k: list(v) for k, v in outs.items()}
    nl.prune()
    # check the gates against the integer arithmetic
    vals = nl.evaluate(xbits.astype(bool))
    wrong = 0
    for name, bits in nl.outputs.items():
        got = sum(vals[b].astype(np.uint64) << np.uint64(i) for i, b in enumerate(bits))
        wrong += int((got != refs[name]).sum())
    if wrong:
        raise AssertionError(f"internal error: {wrong} wrong results")       # would be a bug in this file
    levels = nl.levels()
    depth = max([levels[b] for bits in nl.outputs.values() for b in bits] + [0])
    # gates per part were counted while building; unused gates were pruned since, so scale to what is left
    built = sum(comp.parts.values()) or 1
    comp.parts = {k: round(v * len(nl.a) / built) for k, v in comp.parts.items()}
    return {"netlist": nl, "inputs": inputs, "nand_gates": len(nl.a), "depth": depth, "checked": n, "exhaustive": exhaustive,
            "parts": {k: v for k, v in sorted(comp.parts.items(), key=lambda kv: -kv[1]) if v},
            "output_widths": {k: len(v) for k, v in nl.outputs.items()}}


def verilog(r, module="built"):
    nl, inputs = r["netlist"], r["inputs"]
    names = []
    for name, w in inputs.items():
        names += [f"{name}[{i}]" for i in range(w)]
    ref = lambda node: f"1'b{node}" if node < 2 else (names[node - 2] if node < nl.first else f"n{node}")
    ports = [f"input wire [{w - 1}:0] {k}" for k, w in inputs.items()] + [f"output wire [{len(v) - 1}:0] {k}" for k, v in nl.outputs.items()]
    lines = [f"// Generated by Nand2Net gatenet/build.py: {len(nl.a)} NAND gates, nothing else.", f"module {module}({', '.join(ports)});"]
    lines += [f"  wire n{nl.first + i} = ~({ref(a)} & {ref(b)});" for i, (a, b) in enumerate(zip(nl.a, nl.b))]
    for k, bits in nl.outputs.items():
        lines.append(f"  assign {k} = {{" + ", ".join(ref(b) for b in reversed(bits)) + "};")
    return "\n".join(lines + ["endmodule"]) + "\n"


def reference(inputs, outputs, rows):
    """Integer results of the expressions for the given input rows (dicts), from the same syntax tree."""
    n = len(rows)
    env_ints = {k: np.array([row[k] for row in rows], dtype=np.uint64) for k in inputs}
    env_bits = {k: [0] * w for k, w in inputs.items()}
    comp = _Compiler(Netlist(sum(inputs.values())), env_bits, env_ints, n)
    return {k: comp.go(_parse(text))[1] for k, text in outputs.items()}


def verilator_check(r, outputs_expr, vectors=3000, seed=1):
    """Simulate the generated Verilog in Verilator and compare with the integer arithmetic on random inputs."""
    inputs, outs = r["inputs"], r["netlist"].outputs
    rng = np.random.default_rng(seed)
    rows = [{k: int(rng.integers(0, 2 ** w)) for k, w in inputs.items()} for _ in range(vectors)]
    ref = reference(inputs, outputs_expr, rows)
    tin = sum(inputs.values())
    tout = sum(len(b) for b in outs.values())
    def line_in(row):
        return "".join(format(row[k], f"0{w}b") for k, w in reversed(list(inputs.items())))
    def line_out(i):
        return "".join(format(int(ref[k][i]) & ((1 << len(b)) - 1), f"0{len(b)}b") for k, b in reversed(list(outs.items())))
    conn, pos = [], 0
    for k, w in inputs.items():
        conn.append(f".{k}(x[{pos + w - 1}:{pos}])"); pos += w
    pos = 0
    for k, bits in outs.items():
        conn.append(f".{k}(y[{pos + len(bits) - 1}:{pos}])"); pos += len(bits)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "built.v").write_text(verilog(r))
        (tmp / "in.mem").write_text("\n".join(line_in(row) for row in rows) + "\n")
        (tmp / "out.mem").write_text("\n".join(line_out(i) for i in range(vectors)) + "\n")
        (tmp / "tb.v").write_text(f"""module tb;
  reg [{tin - 1}:0] xs [0:{vectors - 1}];
  reg [{tout - 1}:0] ys [0:{vectors - 1}];
  reg [{tin - 1}:0] x;
  wire [{tout - 1}:0] y;
  integer i, bad;
  built dut({", ".join(conn)});
  initial begin
    $readmemb("in.mem", xs); $readmemb("out.mem", ys); bad = 0;
    for (i = 0; i < {vectors}; i = i + 1) begin x = xs[i]; #1; if (y !== ys[i]) bad = bad + 1; end
    $display("MISMATCHES %0d", bad); $finish;
  end
endmodule
""")
        run = subprocess.run(["verilator", "--binary", "--timing", "-Wno-fatal", "-Wno-lint", "-O1", "--top-module", "tb", "tb.v", "built.v", "-o", "sim"],
                             cwd=tmp, capture_output=True, text=True, timeout=900)
        if run.returncode != 0:
            return {"ran": False, "error": run.stderr[-600:]}
        sim = subprocess.run([str(tmp / "obj_dir" / "sim")], cwd=tmp, capture_output=True, text=True, timeout=600)
        found = [l for l in sim.stdout.splitlines() if l.startswith("MISMATCHES")]
        return {"ran": True, "vectors": vectors, "mismatches": int(found[0].split()[1]) if found else None}
