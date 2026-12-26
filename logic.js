// JavaScript twin of the Python chips, used by the visual lab (index.html).
// Same rule as in Python: NAND is the only primitive. tests/test_visual_logic.py checks both agree.
const nand = (a, b) => (a === 1 && b === 1 ? 0 : 1);
const not_ = (a) => nand(a, a);
const and_ = (a, b) => not_(nand(a, b));
const or_ = (a, b) => nand(not_(a), not_(b));
const xor = (a, b) => and_(or_(a, b), nand(a, b));
const mux = (a, b, sel) => or_(and_(a, not_(sel)), and_(b, sel));

const ZERO16 = new Array(16).fill(0);
const not16 = (a) => a.map(not_);
const and16 = (a, b) => a.map((x, i) => and_(x, b[i]));
const mux16 = (a, b, sel) => a.map((x, i) => mux(x, b[i], sel));
const or16way = (a) => a.reduce((acc, x) => or_(acc, x), 0);
const halfAdder = (a, b) => [xor(a, b), and_(a, b)];
function fullAdder(a, b, c) {
  const [s1, c1] = halfAdder(a, b);
  const [s2, c2] = halfAdder(s1, c);
  return [s2, or_(c1, c2)];
}
function add16(a, b) {
  const out = [];
  let carry = 0;
  for (let i = 0; i < a.length; i++) {
    const [s, c] = fullAdder(a[i], b[i], carry);
    out.push(s);
    carry = c;
  }
  return out;
}
function alu(x, y, zx, nx, zy, ny, f, no) {
  x = mux16(x, ZERO16, zx);
  x = mux16(x, not16(x), nx);
  y = mux16(y, ZERO16, zy);
  y = mux16(y, not16(y), ny);
  let out = mux16(and16(x, y), add16(x, y), f);
  out = mux16(out, not16(out), no);
  return [out, not_(or16way(out)), out[15]];
}
const toBits = (n, w = 16) => Array.from({ length: w }, (_, i) => (n >> i) & 1);
const fromBits = (bits, signed = true) => {
  let n = 0;
  bits.forEach((b, i) => { n += b * 2 ** i; });
  return signed && bits[bits.length - 1] === 1 ? n - 2 ** bits.length : n;
};

const OPS = {
  "0": [1, 0, 1, 0, 1, 0], "1": [1, 1, 1, 1, 1, 1], "-1": [1, 1, 1, 0, 1, 0],
  "x": [0, 0, 1, 1, 0, 0], "y": [1, 1, 0, 0, 0, 0], "NOT x": [0, 0, 1, 1, 0, 1],
  "-x": [0, 0, 1, 1, 1, 1], "x + 1": [0, 1, 1, 1, 1, 1], "x - 1": [0, 0, 1, 1, 1, 0],
  "x + y": [0, 0, 0, 0, 1, 0], "x - y": [0, 1, 0, 0, 1, 1], "y - x": [0, 0, 0, 1, 1, 1],
  "x AND y": [0, 0, 0, 0, 0, 0], "x OR y": [0, 1, 0, 1, 0, 1],
};

class DLatch {
  constructor() { this.q = 0; this.qn = 1; }
  update(d, en) {
    const sn = nand(d, en), rn = nand(not_(d), en);
    for (let i = 0; i < 8; i++) {
      const q = nand(sn, this.qn), qn = nand(rn, q);
      if (q === this.q && qn === this.qn) break;
      this.q = q; this.qn = qn;
    }
    return this.q;
  }
}

// Gate netlists drawn by the lab. Nodes are NANDs in evaluation order.
const NETLISTS = {
  "NOT":  { inputs: ["A"], nodes: [["n1", "A", "A"]], out: "n1" },
  "AND":  { inputs: ["A", "B"], nodes: [["n1", "A", "B"], ["n2", "n1", "n1"]], out: "n2" },
  "OR":   { inputs: ["A", "B"], nodes: [["na", "A", "A"], ["nb", "B", "B"], ["n3", "na", "nb"]], out: "n3" },
  "XOR":  { inputs: ["A", "B"], nodes: [["n1", "A", "B"], ["n2", "A", "n1"], ["n3", "B", "n1"], ["n4", "n2", "n3"]], out: "n4" },
  "Halbaddierer": { inputs: ["A", "B"], nodes: [["n1", "A", "B"], ["n2", "A", "n1"], ["n3", "B", "n1"], ["Summe", "n2", "n3"], ["Übertrag", "n1", "n1"]], out: ["Summe", "Übertrag"] },
  "Volladdierer": { inputs: ["A", "B", "Cin"], nodes: [
    ["n1", "A", "B"], ["n2", "A", "n1"], ["n3", "B", "n1"], ["s1", "n2", "n3"],
    ["n4", "s1", "Cin"], ["n5", "s1", "n4"], ["n6", "Cin", "n4"], ["Summe", "n5", "n6"], ["Übertrag", "n1", "n4"]],
    out: ["Summe", "Übertrag"] },
};
function evalNetlist(net, inputValues) {
  const v = { ...inputValues };
  for (const [id, a, b] of net.nodes) v[id] = nand(v[a], v[b]);
  return v;
}

if (typeof module !== "undefined") {
  module.exports = { nand, not_, and_, or_, xor, mux, add16, alu, toBits, fromBits, OPS, DLatch, NETLISTS, evalNetlist, fullAdder };
}
