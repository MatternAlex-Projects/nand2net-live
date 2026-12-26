// The whole N2 computer as one NAND netlist, simulated gate by gate (data: chipdata.js from tools/make_chip_web.py).
// Used by index.html (Chip live): evaluates every NAND gate of the computer once per clock tick.
(function (root) {
  function ChipSim(C) {
    this.C = C;
    this.G = C.a.length;
    this.A = Int32Array.from(C.a);
    this.B = Int32Array.from(C.b);
    this.next = Int32Array.from(C.next);
    this.v = new Uint8Array(C.first + this.G);
    this.prev = new Uint8Array(C.first + this.G);
    this.v[1] = 1;
    this.NS = C.n_state;
    this.reset(C.programs[Object.keys(C.programs)[0]].words, {});
  }
  // memory: {address: value}; pictures go to words as 16 bits each
  ChipSim.prototype.reset = function (words, memory) {
    const C = this.C;
    this.rom = new Uint16Array(256).fill(0xF000);
    for (let i = 0; i < words.length && i < 256; i++) this.rom[i] = words[i] & 0xFFFF;
    this.state = Uint8Array.from(C.init);
    for (const [addr, val] of Object.entries(memory || {}))
      for (let k = 0; k < 16; k++) this.state[72 + 16 * Number(addr) + k] = (val >> k) & 1;
    this.ticks = 0;
    this.v.fill(0); this.v[1] = 1; this.prev.fill(0);
  };
  ChipSim.picture = function (bits, base) {      // 144 picture bits -> {base + w: word}
    const m = {};
    for (let w = 0; w < 9; w++) { let x = 0; for (let k = 0; k < 16; k++) if (bits[16 * w + k]) x |= 1 << k; m[base + w] = x; }
    return m;
  };
  ChipSim.prototype.word = function (i, w) { let x = 0; for (let k = 0; k < 16; k++) x |= this.state[i + k] << k; return w ? x : (x & 0x8000 ? x - 65536 : x); };
  ChipSim.prototype.pc = function () { let x = 0; for (let k = 0; k < 8; k++) x |= this.state[k] << k; return x; };
  ChipSim.prototype.halted = function () { return this.state[this.NS - 1] === 1; };
  ChipSim.prototype.reg = function (i) { return this.word(8 + 16 * i); };
  ChipSim.prototype.mem = function (i) { return this.word(72 + 16 * i); };
  ChipSim.prototype.busy = function () { const s = this.state, n = this.NS; return s.length > n ? s[n] | (s[n + 1] << 1) | (s[n + 2] << 2) : 0; };
  // one clock tick: evaluate all gates in order (the netlist is topologically sorted), then clock all flip-flops
  ChipSim.prototype.step = function () {
    const v = this.v, A = this.A, B = this.B, first = this.C.first, NS = this.NS, st = this.state;
    this.prev.set(v);
    const ins = this.rom[this.pc()];
    for (let i = 0; i < NS; i++) v[2 + i] = st[i];
    for (let i = 0; i < 16; i++) v[2 + NS + i] = (ins >> i) & 1;
    for (let i = NS; i < st.length; i++) v[2 + 16 + i] = st[i];
    for (let g = 0, n = this.G; g < n; g++) v[first + g] = (v[A[g]] & v[B[g]]) ^ 1;
    const nx = this.next;
    for (let i = 0; i < st.length; i++) st[i] = v[nx[i]];
    this.ticks++;
    return ins;
  };
  ChipSim.prototype.run = function (max) {
    while (!this.halted() && this.ticks < max) this.step();
    return this.ticks;
  };
  if (typeof module !== "undefined") module.exports = ChipSim; else root.ChipSim = ChipSim;
})(this);
