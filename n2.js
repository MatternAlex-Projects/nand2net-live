// N2 CPU in JavaScript, with the gate circuit as coprocessor (same memory map as cpu/soc.py and hdl/n2_soc.v).
// Behaviour follows docs/isa.md; tests/test_n2_js.py checks it against the NAND-level Python model.
class N2 {
  constructor(words, circuit, run) {
    this.rom = Array.from({ length: 256 }, (_, i) => (i < words.length ? words[i] : 0xf000) & 0xffff);
    this.ram = new Uint16Array(64); this.r = new Uint16Array(4);
    this.pc = 0; this.halted = false; this.steps = 0; this.circuit = circuit; this.runCircuit = run;
    this.asks = 0; this.lastPic = null; this.lastAnswer = 0; this.lastLoad = -1;
  }
  picture() { const bits = []; for (let w = 0; w < 9; w++) for (let k = 0; k < 16; k++) bits.push((this.ram[16 + w] >> k) & 1); return bits; }
  read(addr) {
    if (addr !== 25) return this.ram[addr];
    const pic = this.picture(), key = pic.join("");
    if (key !== this.lastPic) { this.lastPic = key; this.lastAnswer = this.runCircuit(this.circuit, pic).winner; this.asks++; }
    return this.lastAnswer;
  }
  step() {
    if (this.halted) return true;
    const ins = this.rom[this.pc], op = ins >> 12, rd = (ins >> 10) & 3, rs = (ins >> 8) & 3, imm = ins & 0xff;
    const a = this.r[rd], b = this.r[rs], addr = b & 63, sx = imm & 0x80 ? imm - 256 : imm;
    let next = (this.pc + 1) & 0xff; this.lastLoad = -1;
    switch (op) {
      case 1: this.r[rd] = sx & 0xffff; break;
      case 2: this.r[rd] = b; break;
      case 3: this.r[rd] = (a + b) & 0xffff; break;
      case 4: this.r[rd] = (a - b) & 0xffff; break;
      case 5: this.r[rd] = a & b; break;
      case 6: this.r[rd] = a | b; break;
      case 7: this.r[rd] = ~a & 0xffff; break;
      case 8: this.r[rd] = this.read(addr); this.lastLoad = addr; break;
      case 9: this.ram[addr] = a; break;
      case 10: next = imm; break;
      case 11: if (a === 0) next = imm; break;
      case 12: if (a & 0x8000) next = imm; break;
      case 13: this.r[rd] = Math.imul(a, b) & 0xffff; break;
      case 15: this.halted = true; next = this.pc; break;
    }
    this.pc = next; this.steps++;
    return this.halted;
  }
  run(max = 300000) { while (!this.halted && this.steps < max) this.step(); return this.halted; }
  static signed(v) { return v & 0x8000 ? v - 65536 : v; }
}
if (typeof module !== "undefined") module.exports = { N2 };
