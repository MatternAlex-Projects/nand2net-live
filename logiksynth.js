/* Nand2Net · Logik-Aufgabe zu Chip: logic function -> smallest NAND circuit we can find.
 * Pure functions, no DOM, no network. Works in the browser (window.LogikSynth) and in Node (module.exports).
 *
 * Conventions
 *   - Variables are single letters, sorted alphabetically; with n inputs, variable i (0 = first) is bit (n-1-i)
 *     of the row number, so the first variable is the most significant bit (textbook order 000, 001, ...).
 *   - A truth table column is an array of length 2^n with 0, 1 or 2 (2 = "x", don't care).
 *   - Netlist: node 0 = constant 0, node 1 = constant 1, nodes 2..n+1 = inputs, then one node per 2-input NAND gate.
 *   - Exact results: for up to 3 inputs and one output the minimum comes from a table of all 256 functions that was
 *     produced by exhaustive enumeration (exactJoint3, about 55 s in Node; re-proved by tests/test_logik_web.py).
 *     Several outputs or 4 inputs: iterative deepening over all circuits with fewer gates than the heuristic result,
 *     limited by a fixed number of visited partial circuits (deterministic).
 */
(function (root) {
  "use strict";

  var MAX_INPUTS = 6, MAX_OUTPUTS = 8;

  function LogikError(message, pos) { this.message = message; this.pos = pos; }
  LogikError.prototype = Object.create(Error.prototype);
  LogikError.prototype.name = "LogikError";

  /* ------------------------------------------------------------------ parser */
  // Precedence: NOT > AND > XOR > OR. Juxtaposition is AND ("AB", "A B", "(A+B)(C+D)").
  var WORDS = { UND: "and", AND: "and", ODER: "or", OR: "or", NICHT: "not", NOT: "not", XOR: "xor", NAND: "nand", NOR: "nor", XNOR: "xnor" };
  var OPWORD = /UND|AND|ODER|OR|NICHT|NOT|XOR|NOR/;

  function tokenize(src, offset) {
    var toks = [], i = 0, c, m;
    while (i < src.length) {
      c = src[i];
      if (/\s/.test(c)) { i++; continue; }
      var pos = offset + i;
      if (/[A-Za-zÄÖÜäöüß_]/.test(c)) {
        m = /^[A-Za-zÄÖÜäöüß_][A-Za-zÄÖÜäöüß_0-9]*/.exec(src.slice(i));
        var w = m[0], up = w.toUpperCase();
        if (WORDS[up]) toks.push({ t: WORDS[up], pos: pos, len: w.length });
        else if (/^([A-Z]+|[a-z]+)$/.test(w)) {
          if (w.length > 1 && OPWORD.test(up)) throw new LogikError("\u201E" + w + "\u201C enth\u00E4lt ein Operator-Wort. Fehlt ein Leerzeichen, zum Beispiel A UND B?", pos);
          for (var k = 0; k < w.length; k++) toks.push({ t: "var", v: w[k].toUpperCase(), pos: pos + k, len: 1 });
        } else throw new LogikError("Unbekanntes Wort \u201E" + w + "\u201C. Variablen sind einzelne Buchstaben A bis Z.", pos);
        i += w.length; continue;
      }
      if (c === "0" || c === "1") { toks.push({ t: "const", v: +c, pos: pos, len: 1 }); i++; continue; }
      if ("&\u00B7*\u2227\u22C5".indexOf(c) >= 0) { toks.push({ t: "and", pos: pos, len: 1 }); i++; continue; }
      if ("|+\u2228".indexOf(c) >= 0) { toks.push({ t: "or", pos: pos, len: 1 }); i++; continue; }
      if ("!\u00AC~".indexOf(c) >= 0) { toks.push({ t: "not", pos: pos, len: 1 }); i++; continue; }
      if ("'\u2019\u2032\u00B4`".indexOf(c) >= 0) { toks.push({ t: "post", pos: pos, len: 1 }); i++; continue; }
      if ("^\u2295".indexOf(c) >= 0) { toks.push({ t: "xor", pos: pos, len: 1 }); i++; continue; }
      if (c === "(" || c === "[") { toks.push({ t: "(", pos: pos, len: 1 }); i++; continue; }
      if (c === ")" || c === "]") { toks.push({ t: ")", pos: pos, len: 1 }); i++; continue; }
      throw new LogikError("Zeichen \u201E" + c + "\u201C kenne ich nicht.", pos);
    }
    return toks;
  }

  function parseExpr(toks, endPos) {
    var k = 0;
    function peek() { return toks[k]; }
    function fail(msg) { throw new LogikError(msg, k < toks.length ? toks[k].pos : endPos); }
    function startsPrimary(t) { return t && (t.t === "var" || t.t === "const" || t.t === "(" || t.t === "not"); }
    function primary() {
      var t = peek(), node;
      if (!t) fail("Hier fehlt noch etwas: eine Variable, 0, 1 oder eine Klammer.");
      if (t.t === "not") { k++; node = { op: "not", a: primary() }; }
      else if (t.t === "var") { k++; node = { op: "var", name: t.v }; }
      else if (t.t === "const") { k++; node = { op: "const", v: t.v }; }
      else if (t.t === "(") {
        k++; node = orExpr();
        if (!peek() || peek().t !== ")") fail("Hier fehlt eine schlie\u00DFende Klammer.");
        k++;
      } else fail(t.t === ")" ? "Diese Klammer wurde nie ge\u00F6ffnet." : "Hier erwarte ich eine Variable, 0, 1 oder eine Klammer.");
      while (peek() && peek().t === "post") { k++; node = { op: "not", a: node }; }
      return node;
    }
    function andExpr() {
      var node = primary();
      for (;;) {
        var t = peek();
        if (t && t.t === "and") { k++; node = { op: "and", a: node, b: primary() }; }
        else if (t && t.t === "nand") { k++; node = { op: "not", gate: "nand", a: { op: "and", a: node, b: primary() } }; }
        else if (startsPrimary(t)) node = { op: "and", a: node, b: primary() };
        else return node;
      }
    }
    function xorExpr() {
      var node = andExpr();
      while (peek() && (peek().t === "xor" || peek().t === "xnor")) {
        var x = peek().t; k++; node = { op: "xor", a: node, b: andExpr() };
        if (x === "xnor") node = { op: "not", a: node };
      }
      return node;
    }
    function orExpr() {
      var node = xorExpr();
      while (peek() && (peek().t === "or" || peek().t === "nor")) {
        var o = peek().t; k++; node = { op: "or", a: node, b: xorExpr() };
        if (o === "nor") node = { op: "not", a: node };
      }
      return node;
    }
    if (!toks.length) fail("Die Formel ist leer.");
    var ast = orExpr();
    if (k < toks.length) fail(toks[k].t === ")" ? "Diese Klammer wurde nie ge\u00F6ffnet." : "Hier fehlt ein Operator (UND, ODER, XOR).");
    return ast;
  }

  function collectVars(ast, set) {
    if (ast.op === "var") set[ast.name] = 1;
    else if (ast.a) { collectVars(ast.a, set); if (ast.b) collectVars(ast.b, set); }
  }

  /** text: one or more lines "Name = Formel" (Name optional), separated by newlines or ';'. */
  function parse(text) {
    var parts = [], start = 0, i;
    for (i = 0; i <= text.length; i++) {
      if (i === text.length || text[i] === "\n" || text[i] === ";") {
        if (text.slice(start, i).trim()) parts.push({ s: text.slice(start, i), off: start });
        start = i + 1;
      }
    }
    if (!parts.length) throw new LogikError("Die Formel ist leer.", 0);
    if (parts.length > MAX_OUTPUTS) throw new LogikError("H\u00F6chstens " + MAX_OUTPUTS + " Ausg\u00E4nge.", 0);
    var outs = [], vars = {}, names = {};
    parts.forEach(function (p, idx) {
      var s = p.s, off = p.off, name = null;
      var m = /^\s*([A-Za-z_][A-Za-z_0-9]*)\s*=/.exec(s);
      if (m && !WORDS[m[1].toUpperCase()]) { name = m[1]; off += m[0].length; s = s.slice(m[0].length); }
      else if (s.indexOf("=") >= 0) throw new LogikError("Links vom = muss ein Name stehen, zum Beispiel Y = A UND B.", p.off + s.indexOf("="));
      var ast = parseExpr(tokenize(s, off), off + s.length);
      if (!name) name = parts.length === 1 ? "Y" : "Y" + (idx + 1);
      if (names[name]) throw new LogikError("Der Ausgang " + name + " kommt zweimal vor.", p.off);
      names[name] = 1;
      collectVars(ast, vars);
      outs.push({ name: name, ast: ast });
    });
    var inputs = Object.keys(vars).sort();
    if (inputs.length > MAX_INPUTS) throw new LogikError("H\u00F6chstens " + MAX_INPUTS + " Variablen, hier sind es " + inputs.length + " (" + inputs.join(", ") + ").", 0);
    if (!inputs.length) inputs = ["A"];
    return { inputs: inputs, outputs: outs };
  }

  function evalAst(ast, env) {
    switch (ast.op) {
      case "var": return env[ast.name];
      case "const": return ast.v;
      case "not": return 1 - evalAst(ast.a, env);
      case "and": return evalAst(ast.a, env) & evalAst(ast.b, env);
      case "or": return evalAst(ast.a, env) | evalAst(ast.b, env);
      case "xor": return evalAst(ast.a, env) ^ evalAst(ast.b, env);
    }
    throw new Error("bad ast");
  }

  function bit(r, n, i) { return (r >> (n - 1 - i)) & 1; }

  /** Parsed formula -> spec {inputs, outputs:[{name, vals, ast}]} */
  function specFromParsed(p) {
    var n = p.inputs.length, R = 1 << n;
    return {
      inputs: p.inputs.slice(),
      outputs: p.outputs.map(function (o) {
        var vals = new Array(R);
        for (var r = 0; r < R; r++) {
          var env = {};
          p.inputs.forEach(function (v, i) { env[v] = bit(r, n, i); });
          vals[r] = evalAst(o.ast, env);
        }
        return { name: o.name, vals: vals, ast: o.ast };
      })
    };
  }

  var PREC = { or: 1, xor: 2, and: 3, not: 4, var: 5, const: 5 };
  var STYLES = {
    de: { and: "\u00B7", or: " + ", xor: " \u2295 ", not: function (s) { return "\u00AC" + s; } },
    ascii: { and: " & ", or: " | ", xor: " ^ ", not: function (s) { return "!" + s; } },
    word: { and: " UND ", or: " ODER ", xor: " XOR ", not: function (s) { return "NICHT " + s; } }
  };
  function formatAst(ast, style) {
    var S = STYLES[style || "de"];
    function go(a, parentPrec) {
      var s, p = PREC[a.op];
      if (a.op === "var") s = a.name;
      else if (a.op === "const") s = String(a.v);
      else if (a.op === "not") s = S.not(go(a.a, 4));
      else s = go(a.a, p) + S[a.op] + go(a.b, p + 0.5);
      return p < parentPrec ? "(" + s + ")" : s;
    }
    return go(ast, 0);
  }

  /* ------------------------------------------------------------- truth tables */
  function ttFromVals(vals, want) {  // bits where vals[r] === want  -> [lo, hi]
    var lo = 0, hi = 0;
    for (var r = 0; r < vals.length; r++) if (vals[r] === want) { if (r < 32) lo |= 1 << r; else hi |= 1 << (r - 32); }
    return [lo >>> 0, hi >>> 0];
  }
  function fullMask(n) {
    var R = 1 << n;
    return [R >= 32 ? 0xFFFFFFFF : ((1 << R) - 1) >>> 0, R === 64 ? 0xFFFFFFFF : 0];
  }
  function varTT(n, i) {
    var lo = 0, hi = 0, R = 1 << n;
    for (var r = 0; r < R; r++) if (bit(r, n, i)) { if (r < 32) lo |= 1 << r; else hi |= 1 << (r - 32); }
    return [lo >>> 0, hi >>> 0];
  }

  /* ------------------------------------------------------------ netlist + builder */
  function Builder(n) {
    this.n = n; this.first = n + 2; this.a = []; this.b = []; this.seen = Object.create(null);
  }
  Builder.prototype.clone = function () {
    var c = new Builder(this.n); c.a = this.a.slice(); c.b = this.b.slice();
    for (var k in this.seen) c.seen[k] = this.seen[k];
    return c;
  };
  Builder.prototype.size = function () { return this.a.length; };
  Builder.prototype.input = function (i) { return 2 + i; };
  Builder.prototype.isNot = function (x) { var i = x - this.first; return i >= 0 && this.a[i] === this.b[i]; };
  Builder.prototype.nand = function (x, y) {
    if (x > y) { var t = x; x = y; y = t; }
    if (x === 0) return 1;
    if (x === 1) x = y;                                   // NAND(1, y) = NOT y
    if (x === 1 && y === 1) return 0;
    if (x === y && this.isNot(x)) return this.a[x - this.first];   // NOT NOT z = z
    if (x !== y && ((this.isNot(y) && this.a[y - this.first] === x) || (this.isNot(x) && this.a[x - this.first] === y))) return 1; // NAND(z, NOT z)
    var key = x + "," + y;
    var id = this.seen[key];
    if (id === undefined) { this.a.push(x); this.b.push(y); id = this.first + this.a.length - 1; this.seen[key] = id; }
    return id;
  };
  Builder.prototype.not = function (x) { return x === 0 ? 1 : x === 1 ? 0 : this.nand(x, x); };
  Builder.prototype.and = function (x, y) { return this.not(this.nand(x, y)); };
  Builder.prototype.or = function (x, y) { return this.nand(this.not(x), this.not(y)); };
  Builder.prototype.xor = function (x, y) {
    if (x === 0) return y; if (y === 0) return x; if (x === 1) return this.not(y); if (y === 1) return this.not(x);
    if (x === y) return 0;
    var m = this.nand(x, y);
    return this.nand(this.nand(x, m), this.nand(y, m));
  };
  Builder.prototype.mux = function (f0, f1, sel) { return this.nand(this.nand(f0, this.not(sel)), this.nand(f1, sel)); };
  Builder.prototype.andN = function (xs) { return this.tree(xs, "and", 1); };
  Builder.prototype.orN = function (xs) { return this.tree(xs, "or", 0); };
  Builder.prototype.tree = function (xs, op, unit) {
    xs = xs.slice();
    if (!xs.length) return unit;
    while (xs.length > 1) {
      var nx = [];
      for (var i = 0; i + 1 < xs.length; i += 2) nx.push(this[op](xs[i], xs[i + 1]));
      if (xs.length % 2) nx.push(xs[xs.length - 1]);
      xs = nx;
    }
    return xs[0];
  };
  Builder.prototype.ast = function (ast, inputIndex) {
    var self = this;
    function flat(a, op, out) { if (a.op === op) { flat(a.a, op, out); flat(a.b, op, out); } else out.push(a); return out; }
    function go(a) {
      switch (a.op) {
        case "var": return self.input(inputIndex[a.name]);
        case "const": return a.v;
        case "not": return self.not(go(a.a));
        case "and": return self.andN(flat(a, "and", []).map(go));
        case "or": return self.orN(flat(a, "or", []).map(go));
        case "xor": return self.xor(go(a.a), go(a.b));
      }
    }
    return go(ast);
  };
  /** Copy gates (in order) through a fresh builder, keeping only what the outputs need. */
  function compact(n, a, b, outs) {
    var first = n + 2, need = new Uint8Array(first + a.length), i;
    outs.forEach(function (o) { need[o] = 1; });
    for (i = a.length - 1; i >= 0; i--) if (need[first + i]) { need[a[i]] = 1; need[b[i]] = 1; }
    var B = new Builder(n), map = new Int32Array(first + a.length);
    for (i = 0; i < first; i++) map[i] = i;
    for (i = 0; i < a.length; i++) if (need[first + i]) map[first + i] = B.nand(map[a[i]], map[b[i]]);
    // a second pass removes gates that became dead through simplification
    var outs2 = outs.map(function (o) { return map[o]; });
    var need2 = new Uint8Array(first + B.a.length);
    outs2.forEach(function (o) { need2[o] = 1; });
    for (i = B.a.length - 1; i >= 0; i--) if (need2[first + i]) { need2[B.a[i]] = 1; need2[B.b[i]] = 1; }
    var C = new Builder(n), map2 = new Int32Array(first + B.a.length);
    for (i = 0; i < first; i++) map2[i] = i;
    for (i = 0; i < B.a.length; i++) if (need2[first + i]) map2[first + i] = C.nand(map2[B.a[i]], map2[B.b[i]]);
    return { n: n, a: C.a, b: C.b, outs: outs2.map(function (o) { return map2[o]; }) };
  }
  function netFromBuilder(B, outs) { return compact(B.n, B.a, B.b, outs); }

  /** All-row simulation, returns per node [lo, hi]. */
  function simAll(net) {
    var n = net.n, first = n + 2, lo = new Uint32Array(first + net.a.length), hi = new Uint32Array(first + net.a.length);
    var fm = fullMask(n);
    lo[1] = fm[0]; hi[1] = fm[1];
    for (var i = 0; i < n; i++) { var v = varTT(n, i); lo[2 + i] = v[0]; hi[2 + i] = v[1]; }
    for (var g = 0; g < net.a.length; g++) {
      lo[first + g] = (~(lo[net.a[g]] & lo[net.b[g]]) & fm[0]) >>> 0;
      hi[first + g] = (~(hi[net.a[g]] & hi[net.b[g]]) & fm[1]) >>> 0;
    }
    return { lo: lo, hi: hi };
  }
  /** One row: array of node values. */
  function simulate(net, row) {
    var n = net.n, first = n + 2, v = new Uint8Array(first + net.a.length);
    v[1] = 1;
    for (var i = 0; i < n; i++) v[2 + i] = bit(row, n, i);
    for (var g = 0; g < net.a.length; g++) v[first + g] = 1 - (v[net.a[g]] & v[net.b[g]]);
    return v;
  }
  function meetsSpec(net, outsTT) {   // outsTT: [{on:[lo,hi], care:[lo,hi]}]
    var s = simAll(net);
    for (var k = 0; k < outsTT.length; k++) {
      var o = net.outs[k];
      if (((s.lo[o] ^ outsTT[k].on[0]) & outsTT[k].care[0]) !== 0) return false;
      if (((s.hi[o] ^ outsTT[k].on[1]) & outsTT[k].care[1]) !== 0) return false;
    }
    return true;
  }
  /** Row-by-row check of every care row; returns number of rows checked or throws. */
  function verify(net, spec) {
    var R = 1 << net.n;
    for (var r = 0; r < R; r++) {
      var v = simulate(net, r);
      for (var k = 0; k < spec.outputs.length; k++) {
        var want = spec.outputs[k].vals[r];
        if (want !== 2 && v[net.outs[k]] !== want) throw new Error("Pr\u00FCfung fehlgeschlagen: Ausgang " + spec.outputs[k].name + ", Zeile " + r);
      }
    }
    return R;
  }

  /* ------------------------------------------------------------ Quine-McCluskey */
  function popcount(x) { var c = 0; while (x) { x &= x - 1; c++; } return c; }

  /** Minimal sum of products. vals: column with 0/1/2. Returns [{v, m}] (m = bits that are free). */
  function qm(vals, n) {
    var R = 1 << n, ones = [], cand = [], r;
    for (r = 0; r < R; r++) { if (vals[r] === 1) ones.push(r); if (vals[r] !== 0) cand.push(r); }
    if (!ones.length) { var e = []; e.exact = true; return e; }
    if (cand.length === R) { var one = [{ v: 0, m: R - 1 }]; one.exact = true; return one; }
    var cur = cand.map(function (x) { return { v: x, m: 0 }; }), primes = [];
    while (cur.length) {
      var next = {}, used = new Uint8Array(cur.length);
      for (var i = 0; i < cur.length; i++) for (var j = i + 1; j < cur.length; j++) {
        var A = cur[i], B = cur[j];
        if (A.m !== B.m) continue;
        var d = A.v ^ B.v;
        if (d && !(d & (d - 1))) { used[i] = used[j] = 1; var nv = A.v & ~d, nm = A.m | d; next[nv + "," + nm] = { v: nv, m: nm }; }
      }
      for (i = 0; i < cur.length; i++) if (!used[i]) primes.push(cur[i]);
      cur = Object.keys(next).map(function (k) { return next[k]; });
    }
    function covers(p, x) { return (x & ~p.m) === p.v; }
    function cost(p) { return 2 * (n - popcount(p.m)) + 1; }
    // essential primes, then branch and bound
    var chosen = [], left = ones.slice();
    var changed = true;
    while (changed && left.length) {
      changed = false;
      for (var a = 0; a < left.length; a++) {
        var cov = primes.filter(function (p) { return covers(p, left[a]); });
        if (cov.length === 1) {
          var p = cov[0];
          chosen.push(p);
          left = left.filter(function (x) { return !covers(p, x); });
          primes = primes.filter(function (q) { return q !== p; });
          changed = true; break;
        }
      }
    }
    if (!left.length) { var r0 = sortTerms(chosen, n); r0.exact = true; return r0; }
    primes = primes.filter(function (p) { return left.some(function (x) { return covers(p, x); }); });
    var best = null, bestCost = Infinity, nodes = 0;
    // greedy upper bound
    (function greedy() {
      var L = left.slice(), pick = [];
      while (L.length) {
        var bp = null, bs = -1;
        primes.forEach(function (p) {
          var c = L.filter(function (x) { return covers(p, x); }).length;
          var s = c / cost(p);
          if (c && s > bs) { bs = s; bp = p; }
        });
        pick.push(bp); L = L.filter(function (x) { return !covers(bp, x); });
      }
      best = pick; bestCost = pick.reduce(function (s, p) { return s + cost(p); }, 0);
    })();
    (function bb(L, pick, c) {
      if (++nodes > 40000 || c >= bestCost) return;
      if (!L.length) { best = pick.slice(); bestCost = c; return; }
      var x = L[0];
      primes.forEach(function (p) {
        if (!covers(p, x)) return;
        pick.push(p);
        bb(L.filter(function (y) { return !covers(p, y); }), pick, c + cost(p));
        pick.pop();
      });
    })(left, [], 0);
    var res = sortTerms(chosen.concat(best), n);
    res.exact = nodes <= 40000;     // false: the cover search stopped early, the cover may not be the shortest
    return res;
  }
  function sortTerms(ts, n) {
    return ts.slice().sort(function (p, q) { return popcount(q.m) - popcount(p.m) || p.v - q.v; });
  }
  /** literals of a term: [{i, neg}] */
  function termLits(t, n) {
    var out = [];
    for (var i = 0; i < n; i++) { var b = 1 << (n - 1 - i); if (!(t.m & b)) out.push({ i: i, neg: !(t.v & b) }); }
    return out;
  }
  function dnfAst(terms, n, names) {
    if (!terms.length) return { op: "const", v: 0 };
    var ors = terms.map(function (t) {
      var lits = termLits(t, n).map(function (l) { var v = { op: "var", name: names[l.i] }; return l.neg ? { op: "not", a: v } : v; });
      return lits.length ? lits.reduce(function (x, y) { return { op: "and", a: x, b: y }; }) : { op: "const", v: 1 };
    });
    return ors.reduce(function (x, y) { return { op: "or", a: x, b: y }; });
  }
  /** KNF from implicants of the complement: each term of !f becomes a clause with negated literals. */
  function knfAst(termsOfNot, n, names) {
    if (!termsOfNot.length) return { op: "const", v: 1 };
    var ands = termsOfNot.map(function (t) {
      var lits = termLits(t, n).map(function (l) { var v = { op: "var", name: names[l.i] }; return l.neg ? v : { op: "not", a: v }; });
      return lits.length ? lits.reduce(function (x, y) { return { op: "or", a: x, b: y }; }) : { op: "const", v: 0 };
    });
    return ands.reduce(function (x, y) { return { op: "and", a: x, b: y }; });
  }
  function formatDNF(terms, n, names) {
    if (!terms.length) return "0";
    return terms.map(function (t) {
      var l = termLits(t, n);
      return l.length ? l.map(function (x) { return (x.neg ? "\u00AC" : "") + names[x.i]; }).join("\u00B7") : "1";
    }).join(" + ");
  }
  function formatKNF(termsOfNot, n, names) {
    if (!termsOfNot.length) return "1";
    return termsOfNot.map(function (t) {
      var l = termLits(t, n);
      if (!l.length) return "0";
      var s = l.map(function (x) { return (x.neg ? "" : "\u00AC") + names[x.i]; }).join(" + ");
      return termsOfNot.length > 1 && l.length > 1 ? "(" + s + ")" : s;
    }).join("\u00B7");
  }
  /** Algebraic factoring of a sum of products: pull out the most frequent literal again and again. */
  function factorAst(terms, n, names) {
    var T = terms.map(function (t) { return termLits(t, n).map(function (l) { return 2 * l.i + (l.neg ? 1 : 0); }); });
    function lit(id) { var v = { op: "var", name: names[id >> 1] }; return id & 1 ? { op: "not", a: v } : v; }
    function and(xs) { return xs.reduce(function (x, y) { return { op: "and", a: x, b: y }; }); }
    function or(xs) { return xs.reduce(function (x, y) { return { op: "or", a: x, b: y }; }); }
    function go(ts) {
      if (!ts.length) return { op: "const", v: 0 };
      if (ts.some(function (t) { return !t.length; })) return { op: "const", v: 1 };
      if (ts.length === 1) return and(ts[0].map(lit));
      var cnt = {}, bestL = -1, bestC = 1;
      ts.forEach(function (t) { t.forEach(function (l) { cnt[l] = (cnt[l] || 0) + 1; }); });
      Object.keys(cnt).forEach(function (l) { if (cnt[l] > bestC || (cnt[l] === bestC && bestL >= 0 && +l < bestL)) { bestC = cnt[l]; bestL = +l; } });
      if (bestL < 0) return or(ts.map(function (t) { return and(t.map(lit)); }));
      var withL = [], rest = [];
      ts.forEach(function (t) { if (t.indexOf(bestL) >= 0) withL.push(t.filter(function (l) { return l !== bestL; })); else rest.push(t); });
      var inner = go(withL);
      var part = inner.op === "const" && inner.v === 1 ? lit(bestL) : { op: "and", a: lit(bestL), b: inner };
      return rest.length ? { op: "or", a: part, b: go(rest) } : part;
    }
    return go(T);
  }

  /* -------------------------------------------------- Shannon expansion (don't-care aware) */
  function shannon(B, vals, order, memo) {
    // vals: column over all n inputs; order: permutation of input indices; memo shared between outputs
    var n = B.n;
    function go(col, depth) {          // col: array over remaining vars order[depth..], first remaining var is MSB
      var any1 = false, any0 = false, i;
      for (i = 0; i < col.length; i++) { if (col[i] === 1) any1 = true; else if (col[i] === 0) any0 = true; }
      if (!any1) return 0;
      if (!any0) return 1;
      var key = depth + ":" + col.join("");
      if (memo[key] !== undefined) return memo[key];
      var half = col.length >> 1, c0 = col.slice(0, half), c1 = col.slice(half), v = B.input(order[depth]);
      var merged = merge(c0, c1), out;
      if (merged) out = go(merged, depth + 1);
      else {
        var x1 = merge(c0, inv(c1));
        if (x1) out = B.xor(v, go(x1, depth + 1));   // f1 = NOT f0
        else {
          var f0 = go(c0, depth + 1), f1 = go(c1, depth + 1);
          if (f0 === 0) out = f1 === 1 ? v : B.and(v, f1);
          else if (f1 === 0) out = f0 === 1 ? B.not(v) : B.and(B.not(v), f0);
          else if (f0 === 1) out = B.nand(v, B.not(f1));
          else if (f1 === 1) out = B.nand(B.not(v), B.not(f0));
          else out = B.mux(f0, f1, v);
        }
      }
      memo[key] = out;
      return out;
    }
    // reorder the column so that the first var in `order` is the MSB
    var R = 1 << n, col = new Array(R);
    for (var r = 0; r < R; r++) {
      var src = 0;
      for (var j = 0; j < n; j++) if ((r >> (n - 1 - j)) & 1) src |= 1 << (n - 1 - order[j]);
      col[r] = vals[src];
    }
    return go(col, 0);
  }
  function merge(x, y) {
    var out = new Array(x.length);
    for (var i = 0; i < x.length; i++) {
      if (x[i] === 2) out[i] = y[i]; else if (y[i] === 2 || y[i] === x[i]) out[i] = x[i]; else return null;
    }
    return out;
  }
  function inv(x) { return x.map(function (v) { return v === 2 ? 2 : 1 - v; }); }

  /* ------------------------------------------------- exact: table for 3 inputs, one output */
  // TABLE3[f] for the 256 functions of A,B,C (A = MSB): gates as pairs of node letters, nodes "0","1","2" = A,B,C,
  // then gates "3", "4", ...; the last gate is the output. Empty string: f is an input or a constant (no gate needed).
  var TABLE3 = ["000344","00112234565788","001123454677","00113455","001213454677","00223455","00121323564788","00123455","0012343566","0011122246573899","002344","0011233456","001344","0011243566","00132345","00","010203454677","11223455","02031123465788","02113455","01031322456788","01223455","00010413362728568:9;","00011122354678","01020312564788","012314154567","01020322564788","0211233456","01020313454768","0111243566","11223405065678","01023405","0102343566","0002112236475899","112344","0011243456","00021213465788","012304054567","00121322564788","0012243456","010212453677","00011124356768789:","012344","000111243567","010211453677","112304054567","01132345","012304","010344","0011234566","11032345","11","00011215364788","0001234566","00223415165678","00123415","000112354677","002314154567","01032345","002314","01031345","000113234657","00011123354768","01","0102334566","0001112235476899","00011223465788","021304054567","121344","0022143456","00111223465788","0012143456","010212354677","00011325263548697:","010222354677","121304054567","021344","000214223657","02132345","021304","020344","0013224566","00021125364788","0002134566","22031345","22","00113425265678","00113425","000212354677","001324254567","02032345","000213234567","02031345","001324","00021123354768","02","010212345677","0102031325564879::","011222354677","020314154567","010324152567","010324254567","12132345","010312254567","0102123345374689","00011135462728789:","010223334657","0012142435560879","010214343657","0012142436560879","0102142356","010203234567","120344","010313225647","12032345","020314","12031345","010324","00111224345768","12","001204343657","0012041314267859","0012042356","000212354617","0012041356","000111354627","00012215354768","012324","01232455","0001221535476899","00011135462788","000214153567","00021235461788","000124253567","0103132456576789","1203043456","1233","0011122234576859","00122345","0011123456","00121345","0012223546","0103132456","1203","01020323456788","010214235677","0103132546476789","0213143456","0103132326456879","0123243456","0103134526276789","0001121524356789","01020312454768","1112223546","01020325454768","0211123456","01020415353768","0112223546","0102031325564879","0102123456","0233","0002112235476849","00132455","0002113546","00021213465748","0002223546","00121325454768","0002123546","021234","0011223426565879","","0011223456","00021345","000211253647","00132245","0203","01020345","0211224536","0103132546","0213","00121405353768","0102223546","0012140524573869","0102123546","01031245","001112234657","01032245","1213","000213140657","000112234657","00011122354768","01023345","0133","0001112235476849","00011123465748","0001113546","00231455","0001223546","00112315454768","0001123546","011234","0011223516464879","00012345","000112153647","","0011223546","00112345","0103","01020435","0111224536","00112405353768","0102114536","0123041456","0123","0012142406563879","0102124536","02031245","001213225647","000123240657","000212134657","02031145","1123","00021122364758","01023435","010234","0011224506363879","01112435","010203135647","02121435","010203225647","001123152467","010203125647","000111352647","00011122352747698:","012234","010313224567","021134","020311234657","112234","0102034546","","0011224536","00112435","0013","00121435","0023","00111222465738","00123435","001234","001213235647","002234","0012134546","001134","0011234546","001122345657","0003"];

  function table3Circuit(f) {      // -> {cost, gates:[[p,q]], out} with nodes 0..2 inputs, 3.. gates; out -1/-2 = const 0/1
    f &= 255;
    if (f === 0) return { cost: 0, gates: [], out: -1 };
    if (f === 255) return { cost: 0, gates: [], out: -2 };
    if (f === 0xF0) return { cost: 0, gates: [], out: 0 };
    if (f === 0xCC) return { cost: 0, gates: [], out: 1 };
    if (f === 0xAA) return { cost: 0, gates: [], out: 2 };
    var s = TABLE3[f], gates = [];
    for (var i = 0; i < s.length; i += 2) gates.push([s.charCodeAt(i) - 48, s.charCodeAt(i + 1) - 48]);
    return { cost: gates.length, gates: gates, out: 2 + gates.length };
  }
  /** Function of a 1..3 input column (0/1/2 values, length 2^k) padded to A,B,C; minimum over all don't-care completions. */
  function exactSmall(vals, k) {
    var R = 1 << k, dc = [], base = 0, r;
    for (r = 0; r < R; r++) { if (vals[r] === 2) dc.push(r); else if (vals[r] === 1) base |= 1 << r; }
    var best = null;
    for (var mask = 0; mask < (1 << dc.length); mask++) {
      var f = base;
      for (var j = 0; j < dc.length; j++) if (mask & (1 << j)) f |= 1 << dc[j];
      var f3 = 0;                                   // pad: variables k..2 are ignored
      for (r = 0; r < 8; r++) if ((f >> (r >> (3 - k))) & 1) f3 |= 1 << r;
      var c = table3Circuit(f3);
      if (!best || c.cost < best.cost) { best = c; best.f = f; }
    }
    return best;
  }
  /** Place a table circuit into a builder; leaves: builder nodes for A, B, C (missing ones -> leaves[0]). */
  function placeTable(B, c, leaves) {
    if (c.out === -1) return 0;
    if (c.out === -2) return 1;
    var node = [leaves[0], leaves[1] !== undefined ? leaves[1] : leaves[0], leaves[2] !== undefined ? leaves[2] : leaves[0]];
    c.gates.forEach(function (g) { node.push(B.nand(node[g[0]], node[g[1]])); });
    return node[c.out];
  }

  /** Exhaustive enumeration of all NAND circuits with up to K gates over 3 inputs. Returns {cost: Int32Array(256), circ}.
   *  Valid pruning: gates in canonical order (independent neighbours sorted), no gate repeats a known function,
   *  every gate except the last must be used (a minimal one-output circuit has no dangling gate). */
  function exactJoint3(K) {
    var n = 3, N = 8, MASK = 255, inputs = [0xF0, 0xCC, 0xAA];
    var cost = new Int32Array(256).fill(99), circ = {};
    inputs.forEach(function (t) { cost[t] = 0; });
    var funcs = new Int32Array(64), used = new Int32Array(64), present = new Uint8Array(256), gp = new Int32Array(64), gq = new Int32Array(64);
    inputs.forEach(function (t, i) { funcs[i] = t; present[t] = 1; });
    var m = n, unused = 0, visited = 0;
    function dfs(level, lastP, lastQ) {
      for (var p = 0; p < m; p++) for (var q = p; q < m; q++) {
        if (m > n && q !== m - 1 && p !== m - 1 && (p < lastP || (p === lastP && q <= lastQ))) continue;
        var f = (~(funcs[p] & funcs[q])) & MASK;
        if (present[f]) continue;
        var du = 0;
        if (p >= n && used[p]++ === 0) du--;
        if (q !== p && q >= n && used[q]++ === 0) du--;
        var U = unused + du + 1, rem = K - (level + 1);
        visited++;
        if (U - 1 <= rem) {
          if (U === 1 && cost[f] > level + 1) {
            cost[f] = level + 1;
            var s = "";
            for (var i = n; i < m; i++) s += String.fromCharCode(48 + gp[i], 48 + gq[i]);
            circ[f] = s + String.fromCharCode(48 + p, 48 + q);
          }
          if (rem > 0) {
            funcs[m] = f; gp[m] = p; gq[m] = q; used[m] = 0; present[f] = 1; m++;
            var su = unused; unused = U; dfs(level + 1, p, q); unused = su;
            m--; present[f] = 0;
          }
        }
        if (p >= n) used[p]--;
        if (q !== p && q >= n) used[q]--;
      }
    }
    dfs(0, -1, -1);
    return { cost: cost, circ: circ, visited: visited };
  }

  /** Exact multi-output search for n <= 4 inputs. targets: [{on, care}] as ints over 2^n rows.
   *  Tries every gate count k = lb .. ub-1 (iterative deepening). Returns
   *  {found: {gates, outs} | null, provedBelow: k (no circuit with fewer than k gates exists), complete, visited}. */
  function exactSearch(n, targets, lb, ub, budget) {
    var R = 1 << n, MASK = R === 32 ? 0xFFFFFFFF : (1 << R) - 1;
    var inputs = []; for (var i = 0; i < n; i++) inputs.push(varTT(n, i)[0]);
    var T = targets.length, outs = new Array(T), open = [];
    targets.forEach(function (t, j) {
      var on = t.on & t.care;
      if (((0 ^ on) & t.care) === 0) outs[j] = 0;
      else if (((MASK ^ on) & t.care) === 0) outs[j] = 1;
      else {
        for (var k = 0; k < n; k++) if (((inputs[k] ^ on) & t.care) === 0) { outs[j] = 2 + k; break; }
        if (outs[j] === undefined) open.push(j);
      }
    });
    var visited = 0, stop = false;
    if (!open.length) return { found: { gates: [], outs: outs }, provedBelow: 0, complete: true, visited: 0 };
    var tOn = open.map(function (j) { return targets[j].on & targets[j].care; }), tCare = open.map(function (j) { return targets[j].care; });
    var Tn = open.length;
    var funcs = new Int32Array(64), used = new Int32Array(64), present = new Uint8Array(1 << R), gp = new Int32Array(64), gq = new Int32Array(64);
    var sat = new Int32Array(Tn), satBy = new Int32Array(64);   // satBy[node]: number of targets this node satisfies
    inputs.forEach(function (t, k) { funcs[k] = t; present[t] = 1; });
    var m = n, dangling = 0, unsat = Tn, K = 0, result = null;
    function dfs(level, lastP, lastQ) {
      for (var p = 0; p < m && !stop; p++) for (var q = p; q < m; q++) {
        if (m > n && q !== m - 1 && p !== m - 1 && (p < lastP || (p === lastP && q <= lastQ))) continue;
        var f = (~(funcs[p] & funcs[q])) & MASK;
        if (present[f]) continue;
        if (++visited > budget) { stop = true; return; }
        // which open targets does f satisfy?
        var newly = 0, hits = 0;
        for (var j = 0; j < Tn; j++) if (((f ^ tOn[j]) & tCare[j]) === 0) { hits++; if (sat[j]++ === 0) newly++; }
        var dd = 0;
        if (p >= n && used[p]++ === 0 && satBy[p] === 0) dd--;
        if (q !== p && q >= n && used[q]++ === 0 && satBy[q] === 0) dd--;
        var D = dangling + dd + (hits ? 0 : 1), U = unsat - newly, rem = K - (level + 1);
        if (U === 0 && D === 0) {
          var gs = [];
          for (var g = n; g < m; g++) gs.push([gp[g], gq[g]]);
          gs.push([p, q]);
          result = gs; stop = true;
        } else if (rem > 0 && D <= rem + Math.min(rem, U) && (U === 0 || rem >= 1)) {
          funcs[m] = f; gp[m] = p; gq[m] = q; used[m] = 0; satBy[m] = hits; present[f] = 1; m++;
          var sd = dangling, su = unsat; dangling = D; unsat = U;
          dfs(level + 1, p, q);
          dangling = sd; unsat = su; m--; present[f] = 0;
        }
        for (j = 0; j < Tn; j++) if (((f ^ tOn[j]) & tCare[j]) === 0) sat[j]--;
        if (p >= n) used[p]--;
        if (q !== p && q >= n) used[q]--;
        if (stop) return;
      }
    }
    var provedBelow = lb;
    for (K = Math.max(1, lb); K < ub; K++) {
      stop = false; dfs(0, -1, -1);
      if (result) break;
      if (visited > budget) break;
      provedBelow = K + 1;
    }
    if (!result) return { found: null, provedBelow: provedBelow, complete: provedBelow >= ub, visited: Math.min(visited, budget) };
    // map: search nodes 0..n-1 inputs, n.. gates  ->  netlist ids 2.., n+2..
    var gates = result.map(function (g) { return [g[0] + 2, g[1] + 2]; });
    var F = inputs.slice();
    result.forEach(function (g) { F.push((~(F[g[0]] & F[g[1]])) & MASK); });
    open.forEach(function (j, idx) {
      for (var x = n; x < F.length; x++) if (((F[x] ^ tOn[idx]) & tCare[idx]) === 0) { outs[j] = x + 2; return; }
    });
    return { found: { gates: gates, outs: outs }, provedBelow: result.length, complete: true, visited: visited };
  }

  /* ----------------------------------------------------------- local improvements */
  /** Replace a small cone (up to 3 leaves) by its exact minimum from TABLE3 when that is smaller. */
  function rewrite3(net, outsTT) {
    var n = net.n, first = n + 2, G = net.a.length, N = first + G, i;
    var cuts = new Array(N);
    for (i = 0; i < first; i++) cuts[i] = [[i]];
    for (i = 0; i < G; i++) {
      var x = first + i, A = cuts[net.a[i]], Bc = cuts[net.b[i]], seen = {}, list = [[x]];
      for (var u = 0; u < A.length; u++) for (var v = 0; v < Bc.length; v++) {
        var c = A[u].slice();
        Bc[v].forEach(function (l) { if (c.indexOf(l) < 0) c.push(l); });
        if (c.length > 3) continue;
        c.sort(function (p, q) { return p - q; });
        var k = c.join(",");
        if (!seen[k]) { seen[k] = 1; list.push(c); }
        if (list.length > 24) break;
      }
      cuts[x] = list;
    }
    var fanout = new Int32Array(N);
    for (i = 0; i < G; i++) { fanout[net.a[i]]++; fanout[net.b[i]]++; }
    net.outs.forEach(function (o) { fanout[o]++; });
    var best = null;
    for (i = 0; i < G; i++) {
      var root = first + i;
      cuts[root].forEach(function (cut) {
        if (cut.length === 1 && cut[0] === root) return;
        if (cut.some(function (l) { return l < 2; })) return;
        // function of root over the cut leaves (leaf j = variable j, MSB first)
        var val = {}, k = cut.length;
        cut.forEach(function (l, j) { var t = 0; for (var r = 0; r < 8; r++) if ((r >> (2 - j)) & 1) t |= 1 << r; val[l] = t; });
        val[0] = 0; val[1] = 255;
        var cone = [];
        (function walk(x) {
          if (val[x] !== undefined) return;
          var g = x - first; walk(net.a[g]); walk(net.b[g]);
          val[x] = (~(val[net.a[g]] & val[net.b[g]])) & 255; cone.push(x);
        })(root);
        // size of the part that disappears (maximum fanout-free cone)
        var ref = {}, free = 0;
        cone.forEach(function (x) { ref[x] = fanout[x]; });
        (function deref(x) {
          free++;
          var g = x - first;
          [net.a[g], net.b[g]].forEach(function (y, idx) {
            if (idx === 1 && net.a[g] === net.b[g]) return;
            if (ref[y] !== undefined && --ref[y] === 0) deref(y);
          });
        })(root);
        var f = val[root];
        var colv = []; for (var r = 0; r < (1 << k); r++) colv.push((f >> (r << (3 - k))) & 1);
        var c = exactSmall(colv, k);
        var gain = free - c.cost;
        if (gain > 0 && (!best || gain > best.gain)) best = { gain: gain, root: root, cut: cut, c: c };
      });
    }
    if (!best) return null;
    var B = new Builder(n), map = new Int32Array(N);
    for (i = 0; i < first; i++) map[i] = i;
    for (i = 0; i < G; i++) {
      var id = first + i;
      if (id === best.root) map[id] = placeTable(B, best.c, best.cut.map(function (l) { return map[l]; }));
      else map[id] = B.nand(map[net.a[i]], map[net.b[i]]);
    }
    var res = compact(n, B.a, B.b, net.outs.map(function (o) { return map[o]; }));
    return res.a.length < G && meetsSpec(res, outsTT) ? res : null;
  }

  /** Try to reroute every gate or one of its inputs to an existing signal; keep any change that still meets
   *  the specification (care rows only) and makes the circuit smaller. */
  function substitute(net, outsTT, st) {
    var n = net.n, first = n + 2;
    var G = net.a.length;
    // 1) a whole gate replaced by an earlier node or a constant (resumes where the last success was)
    var startG = st.g === undefined ? G - 1 : Math.min(st.g, G - 1), wrapped = false;
    for (var g = startG; ; g--) {
      if (g < 0) { if (startG === G - 1 || wrapped) break; g = G - 1; wrapped = true; }
      if (wrapped && g === startG) break;
      for (var c = 0; c < first + g; c++) {
        if (++st.tries > st.limit) return null;
        var a = net.a.slice(), b = net.b.slice(), x = first + g;
        for (var h = g + 1; h < G; h++) { if (a[h] === x) a[h] = c; if (b[h] === x) b[h] = c; }
        var outs = net.outs.map(function (o) { return o === x ? c : o; });
        var res = compact(n, a, b, outs);
        if (res.a.length < G && meetsSpec(res, outsTT)) { st.g = g; return res; }
      }
    }
    // 2) one input of a gate replaced
    for (g = 0; g < G; g++) for (var side = 0; side < 2; side++) for (c = 0; c < first + g; c++) {
      if (++st.tries > st.limit) return null;
      var a2 = net.a.slice(), b2 = net.b.slice();
      if (side === 0) { if (a2[g] === c) continue; a2[g] = c; } else { if (b2[g] === c) continue; b2[g] = c; }
      var r2 = compact(n, a2, b2, net.outs);
      if (r2.a.length < G && meetsSpec(r2, outsTT)) return r2;
    }
    return null;
  }

  function improve(net, outsTT, effort) {
    var rounds = 0, st = { tries: 0, limit: effort || 25000 };
    for (;;) {
      if (++rounds > 300) break;
      var r = rewrite3(net, outsTT);
      if (r) { net = r; continue; }
      var s = substitute(net, outsTT, st);
      if (s) { net = s; continue; }
      break;
    }
    return net;
  }

  /* -------------------------------------------------------------- textbook count */
  /** Formula as written: every operator its own textbook block (NOT 1, AND 2, OR 3, XOR 4 NAND), one shared
   *  inverter per input variable, nothing else shared. */
  function textbookAst(asts) {
    var invVars = {}, count = 0;
    function go(a) {
      switch (a.op) {
        case "var": case "const": return;
        case "not": if (a.gate === "nand") { count += 1; go(a.a.a); go(a.a.b); return; }
          if (a.a.op === "var") invVars[a.a.name] = 1; else { count += 1; go(a.a); } return;
        case "and": count += 2; break;
        case "or": count += 3; break;
        case "xor": count += 4; break;
      }
      go(a.a); go(a.b);
    }
    asts.forEach(go);
    return count + Object.keys(invVars).length;
  }
  /** Minimised DNF: one inverter per complemented variable, a term with k literals 2(k-1) NAND, OR of m terms 3(m-1). */
  function textbookDNF(termsList, n) {
    var inv = {}, count = 0;
    termsList.forEach(function (terms) {
      terms.forEach(function (t) { var l = termLits(t, n); l.forEach(function (x) { if (x.neg) inv[x.i] = 1; }); count += 2 * Math.max(0, l.length - 1); });
      count += 3 * Math.max(0, terms.length - 1);
    });
    return count + Object.keys(inv).length;
  }
  function textbookKNF(termsList, n) {     // clause with k literals: OR = 3(k-1); AND of m clauses: 2(m-1)
    var inv = {}, count = 0;
    termsList.forEach(function (terms) {
      terms.forEach(function (t) { var l = termLits(t, n); l.forEach(function (x) { if (!x.neg) inv[x.i] = 1; }); count += 3 * Math.max(0, l.length - 1); });
      count += 2 * Math.max(0, terms.length - 1);
    });
    return count + Object.keys(inv).length;
  }

  /* ------------------------------------------------------------------- synthesis */
  function permutations(n, max, seedOrders) {
    var out = [], seen = {};
    function add(p) { var k = p.join(","); if (!seen[k]) { seen[k] = 1; out.push(p); } }
    (seedOrders || []).forEach(add);
    var idx = []; for (var i = 0; i < n; i++) idx.push(i);
    add(idx.slice()); add(idx.slice().reverse());
    if (n <= 4) {
      (function perm(a, k) {
        if (k === a.length) { add(a.slice()); return; }
        for (var i = k; i < a.length; i++) { var t = a[k]; a[k] = a[i]; a[i] = t; perm(a, k + 1); a[i] = a[k]; a[k] = t; }
      })(idx.slice(), 0);
    } else {
      var s = 12345;
      while (out.length < max) {
        var p = idx.slice();
        for (i = p.length - 1; i > 0; i--) { s = (s * 1103515245 + 12345) & 0x7fffffff; var j = s % (i + 1), t = p[i]; p[i] = p[j]; p[j] = t; }
        add(p);
      }
    }
    return out;
  }

  /**
   * spec: {inputs: [names], outputs: [{name, vals: [0|1|2...], ast?}]}
   * opts: {budget: visited partial circuits for the exact search (default 4e6), effort}
   */
  function synthesize(spec, opts) {
    opts = opts || {};
    var n = spec.inputs.length, R = 1 << n, names = spec.inputs;
    if (n < 1 || n > MAX_INPUTS) throw new LogikError("1 bis " + MAX_INPUTS + " Eing\u00E4nge.", 0);
    if (!spec.outputs.length || spec.outputs.length > MAX_OUTPUTS) throw new LogikError("1 bis " + MAX_OUTPUTS + " Ausg\u00E4nge.", 0);
    var idx = {}; names.forEach(function (v, i) { idx[v] = i; });
    var outsTT = spec.outputs.map(function (o) {
      if (o.vals.length !== R) throw new LogikError("Die Tabelle f\u00FCr " + o.name + " braucht " + R + " Zeilen.", 0);
      var on = ttFromVals(o.vals, 1), dc = ttFromVals(o.vals, 2), fm = fullMask(n);
      return { on: on, care: [(fm[0] & ~dc[0]) >>> 0, (fm[1] & ~dc[1]) >>> 0] };
    });
    var dnf = spec.outputs.map(function (o) { return qm(o.vals, n); });
    var knfNot = spec.outputs.map(function (o) { return qm(o.vals.map(function (v) { return v === 2 ? 2 : 1 - v; }), n); });
    var hasAst = spec.outputs.every(function (o) { return !!o.ast; });

    // completed columns (don't cares filled the way the DNF / KNF fills them) for the Shannon candidates
    function fillBy(terms, invert) {
      var col = new Array(R);
      for (var r = 0; r < R; r++) {
        var v = terms.some(function (t) { return (r & ~t.m) === t.v; }) ? 1 : 0;
        col[r] = invert ? 1 - v : v;
      }
      return col;
    }

    // per-output candidate builders: function(B) -> node
    var cands = spec.outputs.map(function (o, k) {
      var list = [];
      if (o.ast) list.push({ kind: "formel", f: function (B) { return B.ast(o.ast, idx); } });
      list.push({ kind: "dnf", f: function (B) { return B.ast(dnfAst(dnf[k], n, names), idx); } });
      list.push({ kind: "knf", f: function (B) { return B.ast(knfAst(knfNot[k], n, names), idx); } });
      list.push({ kind: "faktor", f: function (B) { return B.ast(factorAst(dnf[k], n, names), idx); } });
      list.push({ kind: "faktor-neg", f: function (B) { return B.not(B.ast(factorAst(knfNot[k], n, names), idx)); } });
      return list;
    });
    var orders = permutations(n, n === 5 ? 40 : 30);
    var cols = spec.outputs.map(function (o) { return o.vals; });

    var best = null;
    function consider(B, outs, how) {
      var net = netFromBuilder(B, outs);
      if (!best || net.a.length < best.net.a.length) best = { net: net, how: how };
    }
    // whole-circuit candidates: one method for all outputs
    ["formel", "dnf", "knf", "faktor", "faktor-neg"].forEach(function (kind) {
      if (kind === "formel" && !hasAst) return;
      var B = new Builder(n);
      var outs = cands.map(function (list) { return list.filter(function (c) { return c.kind === kind; })[0].f(B); });
      consider(B, outs, kind);
    });
    orders.forEach(function (ord) {
      var B = new Builder(n), memo = {};
      consider(B, cols.map(function (c) { return shannon(B, c, ord, memo); }), "shannon");
    });
    // greedy mix: per output the candidate that adds the fewest gates to what is already there
    var outOrders = [spec.outputs.map(function (_, k) { return k; })];
    if (spec.outputs.length > 1) outOrders.push(outOrders[0].slice().reverse());
    var shOrders = orders.slice(0, n <= 4 ? orders.length : 12);
    outOrders.forEach(function (oo) {
      var B = new Builder(n), outs = new Array(spec.outputs.length);
      oo.forEach(function (k) {
        var bestB = null, bestNode = 0;
        var trial = cands[k].map(function (c) { return c.f; });
        shOrders.forEach(function (ord) { trial.push(function (Bx) { return shannon(Bx, cols[k], ord, {}); }); });
        trial.forEach(function (f) {
          var C = B.clone(), node = f(C);
          var tmpOuts = oo.filter(function (kk) { return outs[kk] !== undefined; }).map(function (kk) { return outs[kk]; }).concat([node]);
          var size = netFromBuilder(C, tmpOuts).a.length;
          if (!bestB || size < bestB.size) bestB = { size: size, B: C, node: node };
        });
        B = bestB.B; outs[k] = bestB.node;
      });
      consider(B, outs, "mix");
    });

    var heurNet = improve(best.net, outsTT, opts.effort);
    var result = { net: heurNet, method: "heuristisch", proven: false, lowerBound: 0, visited: 0, how: best.how };

    // exact part
    var single = spec.outputs.length === 1;
    var lb = 0;
    if (n <= 3) {
      spec.outputs.forEach(function (o) {
        var c = exactSmall(o.vals, n);
        lb = Math.max(lb, c.cost);
      });
    }
    if (n <= 3 && single) {
      var c = exactSmall(spec.outputs[0].vals, n);
      var B = new Builder(n), leaves = []; for (var i = 0; i < n; i++) leaves.push(B.input(i));
      var node = placeTable(B, c, leaves);
      var exNet = netFromBuilder(B, [node]);
      result = { net: exNet, method: "exakt", proven: true, lowerBound: exNet.a.length, visited: 0, how: "tabelle" };
    } else if (n <= 4) {
      var ub = heurNet.a.length;
      var targets = outsTT.map(function (t) { return { on: t.on[0], care: t.care[0] }; });
      var ex = exactSearch(n, targets, lb, ub, opts.budget || 4e6);
      if (ex.found) {
        var B2 = new Builder(n), nodes = [];
        for (var q = 0; q < n + 2; q++) nodes.push(q);
        ex.found.gates.forEach(function (g) { nodes.push(B2.nand(nodes[g[0]], nodes[g[1]])); });
        var net2 = netFromBuilder(B2, ex.found.outs.map(function (o) { return nodes[o]; }));
        result = { net: net2, method: "exakt", proven: true, lowerBound: net2.a.length, visited: ex.visited, how: "suche" };
      } else if (ex.complete) {
        result = { net: heurNet, method: "heuristisch", proven: true, lowerBound: ub, visited: ex.visited, how: best.how };
      } else {
        result.lowerBound = ex.provedBelow; result.visited = ex.visited;
      }
    }

    var net = result.net;
    var rows = verify(net, spec);
    if (!meetsSpec(net, outsTT)) throw new Error("internal: circuit does not meet the table");
    var tbDnf = textbookDNF(dnf, n), tbKnf = textbookKNF(knfNot, n);
    var textbook = hasAst ? { count: textbookAst(spec.outputs.map(function (o) { return o.ast; })), kind: "formel" } : { count: tbDnf, kind: "dnf" };
    var school = tbKnf < tbDnf ? { form: "knf", count: tbKnf } : { form: "dnf", count: tbDnf };
    var depth = levels(net).depth;
    return {
      inputs: names.slice(), outputs: spec.outputs.map(function (o) { return o.name; }), spec: spec,
      net: net, gates: net.a.length, depth: depth, method: result.method, proven: result.proven,
      lowerBound: result.lowerBound, visited: result.visited, how: result.how, heuristicGates: heurNet.a.length,
      verifiedRows: rows, textbook: textbook, school: school,
      dnf: dnf.map(function (t) { return { terms: t, text: formatDNF(t, n, names), exact: !!t.exact }; }),
      knf: knfNot.map(function (t) { return { terms: t, text: formatKNF(t, n, names), exact: !!t.exact }; }),
      textbookDNF: tbDnf, textbookKNF: tbKnf
    };
  }

  /* ---------------------------------------------------------- helpers for the page */
  function levels(net) {
    var first = net.n + 2, lv = new Int32Array(first + net.a.length), d = 0;
    for (var g = 0; g < net.a.length; g++) { lv[first + g] = 1 + Math.max(lv[net.a[g]], lv[net.b[g]]); }
    net.outs.forEach(function (o) { d = Math.max(d, lv[o]); });
    return { level: lv, depth: d };
  }
  /** Function of every node as a column (0/1 per row). */
  function nodeColumns(net) {
    var s = simAll(net), R = 1 << net.n, cols = [];
    for (var x = 0; x < s.lo.length; x++) {
      var c = new Array(R);
      for (var r = 0; r < R; r++) c[r] = r < 32 ? (s.lo[x] >>> r) & 1 : (s.hi[x] >>> (r - 32)) & 1;
      cols.push(c);
    }
    return cols;
  }
  function nodeName(net, names, x) {
    if (x === 0) return "0"; if (x === 1) return "1";
    if (x < net.n + 2) return names[x - 2];
    return "n" + (x - net.n - 1);
  }
  function vlogId(s, fallback) { return /^[A-Za-z_][A-Za-z0-9_]*$/.test(s) && !/^(module|input|output|wire|assign|endmodule|reg|begin|end|not|and|or|nand|nor|xor)$/.test(s) ? s : fallback; }
  function verilog(res, module) {
    var net = res.net, names = res.inputs, first = net.n + 2;
    var outNames = res.outputs.map(function (o, k) { return vlogId(o, "y" + k); });
    var used = {}; outNames = outNames.map(function (o, k) { var x = o; while (used[x] || names.indexOf(x) >= 0 || /^n\d+$/.test(x)) x = (/^n\d+$/.test(o) ? "out_" + o : o) + (x === o ? "" : "_" + k); used[x] = 1; return x; });
    function ref(x) { return x === 0 ? "1'b0" : x === 1 ? "1'b1" : x < first ? names[x - 2] : "n" + (x - first + 1); }
    var L = [];
    L.push("// Nand2Net Logik-Aufgabe zu Chip: " + net.a.length + " NAND-Gatter, " + (res.proven ? "bewiesen minimal" : "heuristisch") + ", gepr\u00FCft auf allen " + res.verifiedRows + " Zeilen.");
    L.push("module " + (module || "logik") + "(" + names.map(function (v) { return "input wire " + v; }).concat(outNames.map(function (o) { return "output wire " + o; })).join(", ") + ");");
    for (var g = 0; g < net.a.length; g++) L.push("  wire n" + (g + 1) + ";");
    for (g = 0; g < net.a.length; g++) L.push("  assign n" + (g + 1) + " = ~(" + ref(net.a[g]) + " & " + ref(net.b[g]) + ");");
    net.outs.forEach(function (o, k) { L.push("  assign " + outNames[k] + " = " + ref(o) + ";"); });
    L.push("endmodule");
    return L.join("\n") + "\n";
  }

  /** Layered drawing: inputs left, gates by level, outputs right; long wires get waypoints so no wire crosses a gate. */
  function layout(net, opt) {
    opt = opt || {};
    var first = net.n + 2, G = net.a.length, lv = levels(net).level, maxL = 0, g, x;
    for (g = 0; g < G; g++) maxL = Math.max(maxL, lv[first + g]);
    var outCol = maxL + 1;
    // columns: list of items {key, kind:'in'|'gate'|'dummy'|'out', node}
    var cols = []; for (var c = 0; c <= outCol; c++) cols.push([]);
    var item = {};
    for (x = 2; x < first; x++) { var it = { key: "n" + x, kind: "in", node: x, col: 0 }; cols[0].push(it); item[it.key] = it; }
    for (g = 0; g < G; g++) { x = first + g; it = { key: "n" + x, kind: "gate", node: x, col: lv[x] }; cols[lv[x]].push(it); item[it.key] = it; }
    net.outs.forEach(function (o, k) { var it2 = { key: "o" + k, kind: "out", node: o, k: k, col: outCol }; cols[outCol].push(it2); item[it2.key] = it2; });
    // edges: source node -> sink item; waypoints shared per (source, column)
    var edges = [];
    function chain(src, sinkKey, sinkCol, pin) {
      var s = item["n" + src], pts = [s.key];
      if (src < 2) { edges.push({ src: src, pts: [sinkKey], pin: pin, konst: true }); return; }
      for (var c2 = s.col + 1; c2 < sinkCol; c2++) {
        var dk = "d" + src + "_" + c2;
        if (!item[dk]) { var d = { key: dk, kind: "dummy", node: src, col: c2 }; item[dk] = d; cols[c2].push(d); }
        pts.push(dk);
      }
      pts.push(sinkKey);
      edges.push({ src: src, pts: pts, pin: pin });
    }
    for (g = 0; g < G; g++) {
      x = first + g;
      if (net.a[g] === net.b[g]) chain(net.a[g], "n" + x, lv[x], 2);
      else { chain(net.a[g], "n" + x, lv[x], 0); chain(net.b[g], "n" + x, lv[x], 1); }
    }
    net.outs.forEach(function (o, k) { if (o >= 2) chain(o, "o" + k, outCol, 0); else edges.push({ src: o, pts: ["o" + k], pin: 0, konst: true }); });
    // predecessor / successor lists for ordering
    var preds = {}, succs = {};
    edges.forEach(function (e) {
      if (e.konst) return;
      for (var i = 0; i + 1 < e.pts.length; i++) {
        (preds[e.pts[i + 1]] = preds[e.pts[i + 1]] || []).push(e.pts[i]);
        (succs[e.pts[i]] = succs[e.pts[i]] || []).push(e.pts[i + 1]);
      }
    });
    function pos(col) { col.forEach(function (it3, i) { it3.ord = i; }); }
    cols.forEach(pos);
    function bary(col, nb) {
      col.forEach(function (it3) {
        var l = nb[it3.key];
        it3.bc = l && l.length ? l.reduce(function (s, k2) { return s + item[k2].ord; }, 0) / l.length : it3.ord;
      });
      col.sort(function (p, q) { return p.bc - q.bc; });
      pos(col);
    }
    for (var it4 = 0; it4 < 6; it4++) {
      for (c = 1; c <= outCol; c++) if (c < outCol || true) bary(cols[c], preds);
      for (c = outCol - 1; c >= 1; c--) bary(cols[c], succs);
    }
    // keep outputs in their given order
    cols[outCol].sort(function (p, q) { return p.k - q.k; }); pos(cols[outCol]);
    var SLOT = { in: 56, gate: 52, out: 56, dummy: 18 }, colW = opt.colW || 96, padY = 24, H = 0;
    cols.forEach(function (col) {
      var y = padY;
      col.forEach(function (it5) { var h = SLOT[it5.kind]; it5.y = y + h / 2; y += h; });
      col.h = y + padY; H = Math.max(H, col.h);
    });
    cols.forEach(function (col, ci) {   // centre every column vertically
      var off = (H - col.h) / 2;
      col.forEach(function (it6) { it6.y += off; it6.x = 40 + ci * colW + (ci === 0 ? 0 : 20); });
    });
    var W = 40 + outCol * colW + 120;
    return { width: W, height: H, items: item, cols: cols, edges: edges, colW: colW };
  }

  var LS = {
    LogikError: LogikError, MAX_INPUTS: MAX_INPUTS, MAX_OUTPUTS: MAX_OUTPUTS,
    parse: parse, specFromParsed: specFromParsed, evalAst: evalAst, formatAst: formatAst,
    qm: qm, termLits: termLits, formatDNF: formatDNF, formatKNF: formatKNF, dnfAst: dnfAst, knfAst: knfAst,
    synthesize: synthesize, simulate: simulate, verify: verify, levels: levels, nodeColumns: nodeColumns,
    nodeName: nodeName, verilog: verilog, layout: layout, exactJoint3: exactJoint3, exactSearch: exactSearch,
    exactSmall: exactSmall, table3Circuit: table3Circuit, textbookAst: textbookAst, Builder: Builder, compact: compact,
    get TABLE3() { return TABLE3; }
  };
  if (typeof module !== "undefined" && module.exports) module.exports = LS;
  else root.LogikSynth = LS;

  if (typeof require !== "undefined" && typeof module !== "undefined" && require.main === module && process.argv[2] === "--table3") {
    var t0 = Date.now(), res = exactJoint3(+(process.argv[3] || 10)), arr = [];
    for (var f = 0; f < 256; f++) arr.push(res.circ[f] || "");
    console.error("visited", res.visited, "ms", Date.now() - t0);
    console.log(JSON.stringify(arr));
  }
})(typeof window !== "undefined" ? window : this);
