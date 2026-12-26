// The N2 language compiler and assembler in JavaScript: a line-by-line port of lang/parser.py, lang/compiler.py
// and cpu/assembler.py. tests/test_n2lang_js.py checks that both produce exactly the same assembly and machine words.
const N2Lang = (() => {
  const KEYWORDS = new Set(["while", "if", "else", "mem"]);
  const OPCODES = { NOP: 0, LDI: 1, MOV: 2, ADD: 3, SUB: 4, AND: 5, OR: 6, NOT: 7, LD: 8, ST: 9, JMP: 10, JZ: 11, JN: 12, MUL: 13, HALT: 15 };
  class N2Error extends Error { constructor(msg, line) { super(msg); this.line = line; } }

  function tokenize(source) {
    const tokens = [], re = /\s*(?:(\d+)|([A-Za-z_]\w*)|(==|!=|<=|>=|[-+*&|<>=(){}\[\]]))/y;
    source.split(/\r?\n/).forEach((raw, idx) => {
      const number = idx + 1, line = raw.split("#")[0].replace(/\s+$/, "");
      let pos = 0;
      while (pos < line.length) {
        if (line.slice(pos).trim() === "") break;
        re.lastIndex = pos; const m = re.exec(line);
        if (!m) throw new N2Error(`Zeile ${number}: kann ${JSON.stringify(line.slice(pos).trim())} nicht lesen`, number);
        if (m[1] !== undefined) tokens.push(["num", parseInt(m[1], 10), number]);
        else if (m[2] !== undefined) tokens.push([KEYWORDS.has(m[2]) ? m[2] : "name", m[2], number]);
        else tokens.push([m[3], m[3], number]);
        pos = re.lastIndex;
      }
    });
    tokens.push(["end", null, 0]);
    return tokens;
  }

  function parse(source) {
    const t = tokenize(source); let i = 0;
    const peek = () => t[i][0];
    const take = (kind) => { const tok = t[i]; if (kind !== undefined && tok[0] !== kind) throw new N2Error(`Zeile ${tok[2]}: erwartet ${kind}, gefunden ${tok[1]}`, tok[2]); i++; return tok; };
    const block = () => { take("{"); const body = []; while (peek() !== "}") { if (peek() === "end") throw new N2Error("} fehlt am Ende", t[i - 1][2]); body.push(statement()); } take("}"); return body; };
    function statement() {
      const kind = peek();
      if (kind === "while") { take(); const c = condition(); return ["while", c, block()]; }
      if (kind === "if") { take(); const c = condition(), then = block(); let other = []; if (peek() === "else") { take(); other = block(); } return ["if", c, then, other]; }
      if (kind === "mem") { take(); take("["); const idx = expr(); take("]"); take("="); return ["store", idx, expr()]; }
      const name = take("name")[1]; take("="); return ["assign", name, expr()];
    }
    function condition() {
      const left = expr(), op = take();
      if (!["==", "!=", "<", ">", "<=", ">="].includes(op[0])) throw new N2Error(`Zeile ${op[2]}: Vergleich erwartet, gefunden ${op[1]}`, op[2]);
      return [op[0], left, expr()];
    }
    function expr() { let n = andExpr(); while (peek() === "|") { take(); n = ["|", n, andExpr()]; } return n; }
    function andExpr() { let n = sumExpr(); while (peek() === "&") { take(); n = ["&", n, sumExpr()]; } return n; }
    function sumExpr() { let n = product(); while (peek() === "+" || peek() === "-") { const op = take()[0]; n = [op, n, product()]; } return n; }
    function product() { let n = unary(); while (peek() === "*") { take(); n = ["*", n, unary()]; } return n; }
    function unary() { if (peek() === "-") { take(); const inner = unary(); return inner[0] === "num" ? ["num", -inner[1]] : ["-", ["num", 0], inner]; } return primary(); }
    function primary() {
      const tok = take();
      if (tok[0] === "num") return ["num", tok[1]];
      if (tok[0] === "name") return ["var", tok[1]];
      if (tok[0] === "mem") { take("["); const idx = expr(); take("]"); return ["mem", idx]; }
      if (tok[0] === "(") { const n = expr(); take(")"); return n; }
      throw new N2Error(`Zeile ${tok[2]}: unerwartet ${tok[1]}`, tok[2]);
    }
    const body = []; while (peek() !== "end") body.push(statement()); return body;
  }

  const OPS = { "+": "ADD", "-": "SUB", "*": "MUL", "&": "AND", "|": "OR" }, VAR_BASE = 32, TEMP_TOP = 63;
  function compile(source) {
    const code = [], vars = new Map(); let depth = 0, labels = 0;
    const emit = (s) => code.push("    " + s), label = () => `L${++labels}`, place = (n) => code.push(`${n}:`);
    const address = (name) => { if (!vars.has(name)) { vars.set(name, VAR_BASE + vars.size); if (vars.get(name) > TEMP_TOP - 8) throw new N2Error("zu viele Variablen (höchstens 24)"); } return vars.get(name); };
    const check = (n) => { if (n < -128 || n > 127) throw new N2Error(`Zahl ${n} liegt außerhalb von -128..127 (Grenze von LDI)`); return n; };
    const simpleInto = (node, reg) => {
      if (node[0] === "num") { emit(`LDI ${reg}, ${check(node[1])}`); return true; }
      if (node[0] === "var") { emit(`LDI r3, ${address(node[1])}`); emit(`LD ${reg}, r3`); return true; }
      return false;
    };
    function expr(node) {
      if (simpleInto(node, "r0")) return;
      if (node[0] === "mem") { expr(node[1]); emit("LD r0, r0"); return; }
      binary(node[1], node[2]); emit(`${OPS[node[0]]} r0, r1`);
    }
    function binary(left, right) {
      if (right[0] === "num" || right[0] === "var") { expr(left); simpleInto(right, "r1"); return; }
      const temp = TEMP_TOP - depth; depth++;
      if (depth > 8) throw new N2Error("Ausdruck zu tief verschachtelt");
      expr(left); emit(`LDI r3, ${temp}`); emit("ST r0, r3"); expr(right); emit("MOV r1, r0"); emit(`LDI r3, ${temp}`); emit("LD r0, r3");
      depth--;
    }
    function jumpIfFalse(cond, target) {
      let [op, left, right] = cond;
      if (op === ">" || op === "<=") { [left, right] = [right, left]; op = op === ">" ? "<" : ">="; }
      binary(left, right); emit("SUB r0, r1");
      if (op === "!=") emit(`JZ r0, ${target}`);
      else if (op === ">=") emit(`JN r0, ${target}`);
      else { const yes = label(); emit(`${op === "==" ? "JZ" : "JN"} r0, ${yes}`); emit(`JMP ${target}`); place(yes); }
    }
    function statement(node) {
      const kind = node[0];
      if (kind === "assign") { expr(node[2]); emit(`LDI r3, ${address(node[1])}`); emit("ST r0, r3"); }
      else if (kind === "store") { binary(node[2], node[1]); emit("ST r0, r1"); }
      else if (kind === "while") { const s = label(), e = label(); place(s); jumpIfFalse(node[1], e); node[2].forEach(statement); emit(`JMP ${s}`); place(e); }
      else if (kind === "if") {
        const other = label(), end = label(); jumpIfFalse(node[1], other); node[2].forEach(statement);
        if (node[3].length) emit(`JMP ${end}`); place(other); node[3].forEach(statement); if (node[3].length) place(end);
      }
    }
    parse(source).forEach(statement); emit("HALT");
    return { asm: code.join("\n") + "\n", vars: Object.fromEntries(vars) };
  }

  function assemble(source) {
    const lines = [], labelsAt = {};
    for (const raw of source.split(/\r?\n/)) {
      let text = raw.split(";")[0].trim(); if (!text) continue;
      while (text.includes(":")) { const k = text.indexOf(":"); labelsAt[text.slice(0, k).trim()] = lines.length; text = text.slice(k + 1).trim(); }
      if (text) lines.push(text);
    }
    const reg = (s) => { const m = /^[rR]([0-3])$/.exec(s); if (!m) throw new N2Error(`falsches Register: ${s}`); return +m[1]; };
    const num = (s) => (s in labelsAt ? labelsAt[s] : parseInt(s, s.startsWith("0x") ? 16 : 10));
    const words = lines.map((text) => {
      const parts = text.replace(/,/g, " ").split(/\s+/), name = parts[0].toUpperCase(), args = parts.slice(1);
      if (!(name in OPCODES)) throw new N2Error(`unbekannter Befehl: ${name}`);
      let rd = 0, rs = 0, imm = 0;
      if (name === "LDI") { rd = reg(args[0]); imm = parseInt(args[1], 10); }
      else if (["MOV", "ADD", "SUB", "AND", "OR", "LD", "ST", "MUL"].includes(name)) { rd = reg(args[0]); rs = reg(args[1]); }
      else if (name === "NOT") rd = reg(args[0]);
      else if (name === "JMP") imm = num(args[0]);
      else if (name === "JZ" || name === "JN") { rd = reg(args[0]); imm = num(args[1]); }
      if (imm < -128 || imm > 255) throw new N2Error(`Zahl außerhalb des Bereichs: ${imm}`);
      return (OPCODES[name] << 12) | (rd << 10) | (rs << 8) | (imm & 0xff);
    });
    if (words.length > 256) throw new N2Error(`Programm zu lang: ${words.length} Befehle, höchstens 256`);
    return words;
  }

  function listing(source) {
    const out = [];
    for (const raw of source.split(/\r?\n/)) { let text = raw.split(";")[0].trim(); while (text.includes(":")) text = text.slice(text.indexOf(":") + 1).trim(); if (text) out.push(text.replace(/,/g, ", ").split(/\s+/).join(" ")); }
    return out;
  }
  return { tokenize, parse, compile, assemble, listing, N2Error };
})();
if (typeof module !== "undefined") module.exports = N2Lang;
