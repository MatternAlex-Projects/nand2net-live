"""Logic synthesis to pure NAND: describe any Boolean function, get a verified NAND circuit and Verilog.

Input: input names and, per output, either an expression (`a & ~b | c ^ d`, also `and or not`, 0 and 1)
or a truth table column. The circuit is built by Shannon expansion (f = x ? f1 : f0) with every sub-function
shared, several variable orders are tried and the smallest kept, then the result is checked against the
specification on every input combination (so at most 16 inputs).
"""
import ast
import itertools

import numpy as np

from .netlist import Netlist

MAX_INPUTS = 16


def _eval(node, env):
    if isinstance(node, ast.Expression):
        return _eval(node.body, env)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"unknown input {node.id!r}")
        return env[node.id]
    if isinstance(node, ast.Constant) and node.value in (0, 1, True, False):
        return np.full_like(next(iter(env.values())), bool(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Invert, ast.Not)):
        return ~_eval(node.operand, env)
    if isinstance(node, ast.BinOp):
        l, r = _eval(node.left, env), _eval(node.right, env)
        ops = {ast.BitAnd: np.logical_and, ast.BitOr: np.logical_or, ast.BitXor: np.logical_xor}
        if type(node.op) in ops:
            return ops[type(node.op)](l, r)
    if isinstance(node, ast.BoolOp):
        vals = [_eval(v, env) for v in node.values]
        f = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
        out = vals[0]
        for v in vals[1:]:
            out = f(out, v)
        return out
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
        l, r = _eval(node.left, env), _eval(node.comparators[0], env)
        return (l == r) if isinstance(node.ops[0], ast.Eq) else (l != r)
    raise ValueError(f"not allowed in a logic expression: {ast.dump(node)[:60]}")


def table(inputs, spec):
    """All 2^n rows, input k is bit k of the row number. spec: expression string or list of 0/1 of length 2^n."""
    n = len(inputs)
    rows = np.arange(2 ** n)
    env = {name: ((rows >> k) & 1).astype(bool) for k, name in enumerate(inputs)}
    if isinstance(spec, str):
        return np.asarray(_eval(ast.parse(spec.replace("!", "~"), mode="eval"), env), dtype=bool)
    col = np.asarray(spec, dtype=bool)
    if col.shape != (2 ** n,):
        raise ValueError(f"truth table needs {2 ** n} entries, got {col.size}")
    return col


def _build(nl, order, columns, n_inputs):
    memo = {}

    def go(col, depth):
        """col: boolean array over the remaining variables order[depth:] (bit j = order[depth + j])."""
        if not col.any():
            return 0
        if col.all():
            return 1
        key = (depth, col.tobytes())
        if key in memo:
            return memo[key]
        var = nl.input(order[depth])
        lo, hi = col[0::2], col[1::2]
        f0, f1 = go(lo, depth + 1), go(hi, depth + 1)
        if f0 == f1:
            out = f0
        elif f0 == 0 and f1 == 1:
            out = var
        elif f0 == 1 and f1 == 0:
            out = nl.not_(var)
        elif f0 == 0:
            out = nl.and_(var, f1)
        elif f1 == 0:
            out = nl.and_(nl.not_(var), f0)
        elif f0 == 1:
            out = nl.nand(var, nl.not_(f1))          # x ? f1 : 1
        elif f1 == 1:
            out = nl.nand(nl.not_(var), nl.not_(f0))  # x ? 1 : f0
        else:
            out = nl.mux(f0, f1, var)
        memo[key] = out
        return out

    outs = {}
    for name, col in columns.items():
        # reorder the table so that row bit j means input order[j]
        rows = np.arange(2 ** n_inputs)
        src = np.zeros_like(rows)
        for j, k in enumerate(order):
            src |= ((rows >> j) & 1) << k
        outs[name] = go(col[src], 0)
    return outs


def synthesize(inputs, outputs, tries=24, seed=0):
    """inputs: list of names; outputs: {name: expression or truth table}. Returns a dict with the circuit."""
    n = len(inputs)
    if not 1 <= n <= MAX_INPUTS:
        raise ValueError(f"1 to {MAX_INPUTS} inputs, got {n}")
    columns = {name: table(inputs, spec) for name, spec in outputs.items()}
    rng = np.random.default_rng(seed)
    orders = [list(range(n)), list(reversed(range(n)))] + [list(rng.permutation(n)) for _ in range(max(0, tries - 2))]
    best = None
    for order in orders:
        nl = Netlist(n)
        outs = _build(nl, order, columns, n)
        nl.outputs = {k: [v] for k, v in outs.items()}
        nl.prune()
        if best is None or len(nl.a) < len(best[0].a):
            best = (nl, order)
    nl, order = best
    # exhaustive check against the specification
    rows = np.arange(2 ** n)
    x = np.stack([(rows >> k) & 1 for k in range(n)], axis=1)
    values = nl.evaluate(x)
    for name, col in columns.items():
        if not np.array_equal(values[nl.outputs[name][0]], col):
            raise AssertionError(f"internal error: output {name} does not match")       # never expected
    levels = nl.levels()
    depth = max([levels[nl.outputs[k][0]] for k in nl.outputs] + [0])
    return {"netlist": nl, "nand_gates": len(nl.a), "depth": depth, "order": [inputs[k] for k in order],
            "verified_rows": int(2 ** n), "verilog": verilog(nl, inputs, list(outputs))}


def verilog(nl, input_names, output_names, module="nand_circuit"):
    ref = lambda node: f"1'b{node}" if node < 2 else (input_names[node - 2] if node < nl.first else f"n{node}")
    ports = ", ".join([f"input wire {i}" for i in input_names] + [f"output wire {o}" for o in output_names])
    lines = [f"// Generated by Nand2Net gatenet/synth.py: {len(nl.a)} NAND gates, nothing else, checked on every input combination.",
             f"module {module}({ports});"]
    lines += [f"  wire n{nl.first + i} = ~({ref(a)} & {ref(b)});" for i, (a, b) in enumerate(zip(nl.a, nl.b))]
    lines += [f"  assign {o} = {ref(nl.outputs[o][0])};" for o in output_names]
    return "\n".join(lines + ["endmodule"]) + "\n"


def naive_size(inputs, outputs):
    """NAND count of a plain sum of products (one AND per true row), for comparison."""
    n = len(inputs)
    total = 0
    for spec in outputs.values():
        ones = int(table(inputs, spec).sum())
        if ones:
            total += n + ones * (2 * (n - 1) + 1) + max(0, ones - 1) * 3     # inverters, AND trees, OR tree
    return total


if __name__ == "__main__":
    r = synthesize(["a", "b", "cin"], {"sum": "a ^ b ^ cin", "cout": "(a & b) | (cin & (a ^ b))"})
    print(r["nand_gates"], "NAND, depth", r["depth"], "| naive", naive_size(["a", "b", "cin"], {"sum": "a ^ b ^ cin", "cout": "(a & b) | (cin & (a ^ b))"}))
    print(r["verilog"])
