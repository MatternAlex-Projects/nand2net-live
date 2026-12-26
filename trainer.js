// Trainiere deinen eigenen KI-Chip: the whole pipeline in plain JS, usable in the browser, in a Web Worker and in Node.
// A JS port of gatenet/model.py (soft logic gates, 16 functions, softmax, group sum, cross-entropy, Adam),
// gatenet/learn.py (small quick trainer) and gatenet/netlist.py (pure NAND circuit with constant folding and pruning).
// Everything lives inside one factory function, so the page can start a Web Worker from its source text
// (new Worker("trainer.js") and fetch() both fail on file://). tests/test_trainer_web.py checks it against Python.
function makeTrainer() {
  "use strict";
  const SIZE = 12, BOX = 10, N_IN = SIZE * SIZE;
  // gate(a, b) = c0 + c1*a + c2*b + c3*a*b, same table and numbering as gatenet/model.py
  const COEFF = [[0,0,0,0],[0,0,0,1],[0,1,0,-1],[0,1,0,0],[0,0,1,-1],[0,0,1,0],[0,1,1,-2],[0,1,1,-1],
    [1,-1,-1,1],[1,-1,-1,2],[1,0,-1,0],[1,0,-1,1],[1,-1,0,0],[1,-1,0,1],[1,0,0,-1],[1,0,0,0]];
  const USES_A = COEFF.map((c) => c[1] !== 0 || c[3] !== 0), USES_B = COEFF.map((c) => c[2] !== 0 || c[3] !== 0);
  const hardGate = (k, a, b) => COEFF[k][0] + COEFF[k][1] * a + COEFF[k][2] * b + COEFF[k][3] * a * b;

  // ---- seeded PRNG (mulberry32): integer only, identical in every browser and in Node ----
  function rng(seed) {
    let s = seed >>> 0;
    const next = () => {
      s = (s + 0x6D2B79F5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    next.int = (n) => Math.floor(next() * n);
    next.perm = (n) => {
      const p = new Int32Array(n);
      for (let i = 0; i < n; i++) p[i] = i;
      for (let i = n - 1; i > 0; i--) { const j = next.int(i + 1), t = p[i]; p[i] = p[j]; p[j] = t; }
      return p;
    };
    return next;
  }

  // ---- wiring: which two outputs of the previous layer every gate looks at (fixed, from the seed alone) ----
  function makeWiring(seed, nIn, widths, grid) {
    const r = rng(seed), ia = [], ib = [];
    let prev = nIn;
    for (const w of widths) {
      const a = new Int32Array(w), b = new Int32Array(w);
      if (grid && prev === nIn) {
        // first layer is local: both inputs are neighbouring pixels (strokes and edges), as in model.py with grid=12
        let k = 0;
        while (k < w) { const p = r.perm(prev); for (let i = 0; i < prev && k < w; i++) a[k++] = p[i]; }
        for (let i = 0; i < w; i++) {
          const y = Math.min(grid - 1, Math.max(0, Math.floor(a[i] / grid) + r.int(3) - 1));
          const x = Math.min(grid - 1, Math.max(0, (a[i] % grid) + r.int(3) - 1));
          b[i] = y * grid + x;
          if (b[i] === a[i]) b[i] = a[i] % grid < grid - 1 ? a[i] + 1 : a[i] - 1;
        }
      } else {
        // every output of the previous layer is used at least once (if there are enough gates), the rest is random
        const p = r.perm(prev);
        for (let i = 0; i < w; i++) {
          a[i] = i < prev ? p[i] : r.int(prev);
          b[i] = r.int(prev);
          if (b[i] === a[i]) b[i] = (b[i] + 1 + r.int(prev - 1)) % prev;
        }
      }
      ia.push(a); ib.push(b); prev = w;
    }
    return { ia, ib };
  }

  // ---- soft network ----
  // opts: {nIn, widths, nClasses, tau, seed, grid, init} or explicit {ia, ib, logits} (arrays per layer; logits flat w*16)
  function createNet(o) {
    const nIn = o.nIn ?? N_IN, widths = o.widths.slice(), nClasses = o.nClasses;
    if (widths[widths.length - 1] % nClasses) throw new Error("last layer must split evenly into classes");
    const wiring = o.ia ? { ia: o.ia.map((x) => Int32Array.from(x)), ib: o.ib.map((x) => Int32Array.from(x)) }
      : makeWiring(o.seed >>> 0, nIn, widths, o.grid === undefined ? SIZE : o.grid);
    const logits = widths.map((w, l) => {
      if (o.logits) return Float64Array.from(o.logits[l].flat ? o.logits[l].flat() : o.logits[l]);
      const x = new Float64Array(w * 16);
      for (let g = 0; g < w; g++) x[g * 16 + 3] = o.init ?? 3;   // start as "pass input A through": keeps signals alive
      return x;
    });
    return { nIn, widths, nClasses, tau: o.tau ?? 1, beta: o.beta ?? 1, seed: o.seed >>> 0, ia: wiring.ia, ib: wiring.ib, logits,
      m: widths.map((w) => new Float64Array(w * 16)), v: widths.map((w) => new Float64Array(w * 16)), t: 0 };
  }

  // softmax over the 16 functions of every gate, then the 4 coefficients of the mixture
  function gateMix(logit, w, beta) {
    const p = new Float64Array(w * 16), W = new Float64Array(w * 4);
    for (let g = 0; g < w; g++) {
      let mx = -Infinity, sum = 0;
      for (let k = 0; k < 16; k++) mx = Math.max(mx, logit[g * 16 + k]);
      for (let k = 0; k < 16; k++) { const e = Math.exp(beta * (logit[g * 16 + k] - mx)); p[g * 16 + k] = e; sum += e; }
      for (let k = 0; k < 16; k++) {
        const q = (p[g * 16 + k] /= sum), c = COEFF[k];
        W[g * 4] += q * c[0]; W[g * 4 + 1] += q * c[1]; W[g * 4 + 2] += q * c[2]; W[g * 4 + 3] += q * c[3];
      }
    }
    return { p, W };
  }

  // X: flat array n*nIn of values in [0, 1]. Returns scores (n*nClasses, already divided by tau) and a cache for training.
  function forward(net, X, n) {
    let h = X instanceof Float64Array ? X : Float64Array.from(X), prev = net.nIn;
    const cache = [];
    for (let l = 0; l < net.widths.length; l++) {
      const w = net.widths[l], ia = net.ia[l], ib = net.ib[l], { p, W } = gateMix(net.logits[l], w, net.beta);
      const out = new Float64Array(n * w);
      for (let s = 0; s < n; s++) {
        const hi = s * prev, ho = s * w;
        for (let g = 0; g < w; g++) {
          const a = h[hi + ia[g]], b = h[hi + ib[g]];
          out[ho + g] = W[g * 4] + W[g * 4 + 1] * a + W[g * 4 + 2] * b + W[g * 4 + 3] * a * b;
        }
      }
      cache.push({ hin: h, p, W });
      h = out; prev = w;
    }
    const C = net.nClasses, G = prev / C, scores = new Float64Array(n * C);
    for (let s = 0; s < n; s++) for (let c = 0; c < C; c++) {
      let sum = 0;
      for (let j = 0; j < G; j++) sum += h[s * prev + c * G + j];
      scores[s * C + c] = sum / net.tau;
    }
    return { scores, cache };
  }

  // one Adam step on a batch (cross-entropy over the group sums), same maths as GateNet.train_step. Returns loss and batch accuracy.
  function trainStep(net, X, y, n, lr) {
    const { scores, cache } = forward(net, X, n), C = net.nClasses, L = net.widths.length, wl = net.widths[L - 1], G = wl / C;
    let loss = 0, correct = 0;
    let g = new Float64Array(n * wl);
    for (let s = 0; s < n; s++) {
      let mx = -Infinity, best = 0, sum = 0;
      for (let c = 0; c < C; c++) { const v = scores[s * C + c]; if (v > mx) { mx = v; best = c; } }
      const prob = new Float64Array(C);
      for (let c = 0; c < C; c++) { prob[c] = Math.exp(scores[s * C + c] - mx); sum += prob[c]; }
      for (let c = 0; c < C; c++) prob[c] /= sum;
      loss -= Math.log(prob[y[s]] + 1e-9);
      if (best === y[s]) correct++;
      prob[y[s]] -= 1;
      for (let c = 0; c < C; c++) { const d = prob[c] / (n * net.tau); for (let j = 0; j < G; j++) g[s * wl + c * G + j] = d; }
    }
    net.t += 1;
    for (let l = L - 1; l >= 0; l--) {
      const w = net.widths[l], prev = l ? net.widths[l - 1] : net.nIn, ia = net.ia[l], ib = net.ib[l];
      const { hin, p, W } = cache[l], dw = new Float64Array(w * 4), gp = l ? new Float64Array(n * prev) : null;
      for (let s = 0; s < n; s++) {
        const hi = s * prev, go = s * w;
        for (let q = 0; q < w; q++) {
          const gg = g[go + q];
          if (gg === 0) continue;
          const a = hin[hi + ia[q]], b = hin[hi + ib[q]];
          dw[q * 4] += gg; dw[q * 4 + 1] += gg * a; dw[q * 4 + 2] += gg * b; dw[q * 4 + 3] += gg * a * b;
          if (gp) { gp[hi + ia[q]] += gg * (W[q * 4 + 1] + W[q * 4 + 3] * b); gp[hi + ib[q]] += gg * (W[q * 4 + 2] + W[q * 4 + 3] * a); }
        }
      }
      const logit = net.logits[l], m = net.m[l], v = net.v[l], b1 = 1 - Math.pow(0.9, net.t), b2 = 1 - Math.pow(0.999, net.t);
      const dp = new Float64Array(16);
      for (let q = 0; q < w; q++) {
        let pdp = 0;
        for (let k = 0; k < 16; k++) {
          const c = COEFF[k];
          dp[k] = dw[q * 4] * c[0] + dw[q * 4 + 1] * c[1] + dw[q * 4 + 2] * c[2] + dw[q * 4 + 3] * c[3];
          pdp += p[q * 16 + k] * dp[k];
        }
        for (let k = 0; k < 16; k++) {
          const i = q * 16 + k, d = net.beta * p[i] * (dp[k] - pdp);
          m[i] = 0.9 * m[i] + 0.1 * d;
          v[i] = 0.999 * v[i] + 0.001 * d * d;
          logit[i] -= lr * (m[i] / b1) / (Math.sqrt(v[i] / b2) + 1e-8);
        }
      }
      g = gp;
    }
    return { loss: loss / n, correct };
  }

  // ---- hard network: every gate commits to its strongest function ----
  function kinds(net) {
    return net.logits.map((logit, l) => {
      const w = net.widths[l], k = new Uint8Array(w);
      for (let g = 0; g < w; g++) { let best = 0; for (let j = 1; j < 16; j++) if (logit[g * 16 + j] > logit[g * 16 + best]) best = j; k[g] = best; }
      return k;
    });
  }

  // spec = everything a finished chip needs: {seed, nIn, widths, nClasses, names, ia, ib, kinds}
  function specFrom(net, names) {
    return canonical({ seed: net.seed, nIn: net.nIn, widths: net.widths.slice(), nClasses: net.nClasses, names: names.slice(), ia: net.ia, ib: net.ib, kinds: kinds(net) });
  }

  // which gates some vote depends on (top-down); the others get function 0 (FALSE), so equal chips give identical circuits
  function neededMask(spec) {
    const L = spec.widths.length, need = spec.widths.map((w) => new Uint8Array(w));
    need[L - 1].fill(1);
    for (let l = L - 1; l > 0; l--) for (let g = 0; g < spec.widths[l]; g++) if (need[l][g]) {
      const k = spec.kinds[l][g];
      if (USES_A[k]) need[l - 1][spec.ia[l][g]] = 1;
      if (USES_B[k]) need[l - 1][spec.ib[l][g]] = 1;
    }
    return need;
  }
  function canonical(spec) {
    const need = neededMask(spec);
    spec.kinds = spec.kinds.map((k, l) => k.map((v, g) => (need[l][g] ? v : 0)));
    return spec;
  }

  // outputs of every layer for one 0/1 input vector
  function hardLayers(spec, bits) {
    const layers = [];
    let h = bits;
    for (let l = 0; l < spec.widths.length; l++) {
      const w = spec.widths[l], out = new Uint8Array(w), ia = spec.ia[l], ib = spec.ib[l], k = spec.kinds[l];
      for (let g = 0; g < w; g++) out[g] = hardGate(k[g], h[ia[g]], h[ib[g]]);
      layers.push(out); h = out;
    }
    return layers;
  }
  function hardVotes(spec, bits) {
    const last = hardLayers(spec, bits).pop(), G = last.length / spec.nClasses, votes = new Array(spec.nClasses).fill(0);
    for (let i = 0; i < last.length; i++) votes[Math.floor(i / G)] += last[i];
    return votes;
  }
  const argmax = (v) => v.reduce((best, x, i) => (x > v[best] ? i : best), 0);   // first one wins a tie, like numpy
  const hardPredict = (spec, bits) => argmax(hardVotes(spec, bits));

  // ---- NAND circuit: literal port of gatenet/netlist.py ----
  // node 0 = constant 0, node 1 = constant 1, then the inputs, then one node per NAND gate
  class Netlist {
    constructor(nInputs) { this.nInputs = nInputs; this.a = []; this.b = []; this.first = 2 + nInputs; this.seen = new Map(); this.outputs = {}; }
    input(i) { return 2 + i; }
    nand(a, b) {
      if (a > b) [a, b] = [b, a];
      if (a === 0) return 1;                                 // NAND(0, x) = 1
      if (a === 1) a = b;                                    // NAND(1, x) = NOT x = NAND(x, x)
      if (a === b && a >= this.first) {                      // NOT(NOT y) = y
        const i = a - this.first;
        if (this.a[i] === this.b[i]) return this.a[i];
      }
      if (a === 1 && b === 1) return 0;
      const key = a * 1048576 + b;
      if (!this.seen.has(key)) { this.a.push(a); this.b.push(b); this.seen.set(key, this.first + this.a.length - 1); }
      return this.seen.get(key);
    }
    not_(a) { return this.nand(a, a); }
    and_(a, b) { return this.not_(this.nand(a, b)); }
    or_(a, b) { return this.nand(this.not_(a), this.not_(b)); }
    xor(a, b) { const n = this.nand(a, b); return this.nand(this.nand(a, n), this.nand(b, n)); }
    mux(a, b, sel) { return this.nand(this.nand(a, this.not_(sel)), this.nand(b, sel)); }
    gate16(kind, a, b) {
      const n = (x) => this.not_(x);
      switch (kind) {
        case 0: return 0; case 1: return this.and_(a, b); case 2: return this.and_(a, n(b)); case 3: return a;
        case 4: return this.and_(n(a), b); case 5: return b; case 6: return this.xor(a, b); case 7: return this.or_(a, b);
        case 8: return n(this.or_(a, b)); case 9: return n(this.xor(a, b)); case 10: return n(b); case 11: return this.nand(n(a), b);
        case 12: return n(a); case 13: return this.nand(a, n(b)); case 14: return this.nand(a, b); default: return 1;
      }
    }
    fullAdder(a, b, c) { const s1 = this.xor(a, b); return [this.xor(s1, c), this.nand(this.nand(a, b), this.nand(s1, c))]; }
    popcount(bits) {
      const columns = new Map([[0, bits.slice()]]), out = [];
      let weight = 0;
      while (columns.has(weight)) {
        const col = columns.get(weight);
        while (col.length > 1) {
          let s, c;
          if (col.length >= 3) { const x = col.pop(), y = col.pop(), z = col.pop(); [s, c] = this.fullAdder(x, y, z); }
          else { const x = col.pop(), y = col.pop(); s = this.xor(x, y); c = this.and_(x, y); }
          col.unshift(s);
          if (!columns.has(weight + 1)) columns.set(weight + 1, []);
          columns.get(weight + 1).push(c);
        }
        out.push(col.length ? col[0] : 0);
        weight += 1;
      }
      return out;
    }
    greater(x, y) {
      let gt = 0;
      for (let i = 0; i < Math.min(x.length, y.length); i++)
        gt = this.or_(this.and_(x[i], this.not_(y[i])), this.and_(this.not_(this.xor(x[i], y[i])), gt));
      return gt;
    }
    argmax(numbers) {
      let best = numbers[0], lines = [1];
      for (const num of numbers.slice(1)) {
        const g = this.greater(num, best);
        best = best.map((bi, i) => this.mux(bi, num[i], g));
        lines = lines.map((l) => this.and_(l, this.not_(g))).concat([g]);
      }
      return lines;
    }
    prune() {
      const total = this.first + this.a.length, need = new Uint8Array(total);
      for (const ids of Object.values(this.outputs)) for (const n of ids) need[n] = 1;
      for (let i = this.a.length - 1; i >= 0; i--) if (need[this.first + i]) { need[this.a[i]] = 1; need[this.b[i]] = 1; }
      const newId = new Int32Array(total);
      for (let i = 0; i < total; i++) newId[i] = i;
      const keep = [];
      for (let i = 0; i < this.a.length; i++) if (need[this.first + i]) keep.push(i);
      keep.forEach((i, k) => { newId[this.first + i] = this.first + k; });
      this.kept = keep;
      this.a = keep.map((i) => newId[this.a[i]]);
      this.b = keep.map((i) => newId[this.b[i]]);
      const outs = {};
      for (const [name, ids] of Object.entries(this.outputs)) outs[name] = ids.map((n) => newId[n]);
      this.outputs = outs;
      this.seen = new Map(this.a.map((a, i) => [a * 1048576 + this.b[i], this.first + i]));
    }
    levels() {
      const lev = new Int32Array(this.first + this.a.length);
      for (let i = 0; i < this.a.length; i++) lev[this.first + i] = 1 + Math.max(lev[this.a[i]], lev[this.b[i]]);
      return lev;
    }
    evaluate(bits) {
      const v = new Uint8Array(this.first + this.a.length);
      v[1] = 1;
      for (let i = 0; i < this.nInputs; i++) v[2 + i] = bits[i] ? 1 : 0;
      for (let i = 0; i < this.a.length; i++) v[this.first + i] = v[this.a[i]] & v[this.b[i]] ? 0 : 1;
      return v;
    }
  }

  // the whole classifier as NAND: gate layers, one counter per class, "largest count wins" (from_gatenet), plus the index of the winner
  function compileNand(spec, opts = {}) {
    const nl = new Netlist(spec.nIn);
    let nodes = Array.from({ length: spec.nIn }, (_, i) => nl.input(i));
    const layerNodes = [];
    for (let l = 0; l < spec.widths.length; l++) {
      const ia = spec.ia[l], ib = spec.ib[l], k = spec.kinds[l];
      nodes = Array.from(k, (kind, g) => nl.gate16(kind, nodes[ia[g]], nodes[ib[g]]));
      layerNodes.push(nodes);
    }
    const C = spec.nClasses, group = nodes.length / C;
    let counts = [];
    for (let c = 0; c < C; c++) counts.push(nl.popcount(nodes.slice(c * group, (c + 1) * group)));
    const width = Math.max(...counts.map((c) => c.length));
    counts = counts.map((c) => c.concat(new Array(width - c.length).fill(0)));
    const winner = nl.argmax(counts);
    nl.outputs = { winner, last_layer: nodes };
    counts.forEach((bits, c) => { nl.outputs["count" + c] = bits; });
    if (opts.index !== false) {
      const nb = Math.max(1, Math.ceil(Math.log2(C))), index = [];
      for (let j = 0; j < nb; j++) {
        let acc = 0;
        for (let i = 1; i < C; i++) if ((i >> j) & 1) acc = acc === 0 ? winner[i] : nl.or_(acc, winner[i]);
        index.push(acc);
      }
      nl.outputs.index = index;
    }
    nl.prune();
    nl.learnedGates = Math.max(...nl.outputs.last_layer) - nl.first + 1;   // gates before this index are the learned part
    nl.nClasses = C;
    return nl;
  }

  function nandRun(nl, bits) {
    const v = nl.evaluate(bits), counts = [];
    for (let c = 0; c < nl.nClasses; c++) counts.push(nl.outputs["count" + c].reduce((n, id, k) => n + (v[id] << k), 0));
    const winner = nl.outputs.winner.findIndex((id) => v[id] === 1);
    const index = nl.outputs.index ? nl.outputs.index.reduce((n, id, k) => n + (v[id] << k), 0) : winner;
    return { values: v, counts, winner, index };
  }

  // ---- Verilog: one module, inputs x[143:0], only NAND gates ----
  function toVerilog(nl, names, moduleName = "mein_chip") {
    const C = nl.nClasses, bits = nl.outputs.count0.length;
    const ref = (n) => (n < 2 ? `1'b${n}` : n < nl.first ? `x[${n - 2}]` : `n${n}`);
    const clean = (s) => String(s).replace(/[\u0000-\u001f\u007f-\u009f\u2028\u2029]/g, " ").slice(0, 40);
    const lines = [
      "// Nand2Net: selbst trainierter KI-Chip. " + nl.a.length + " NAND-Gatter, sonst nichts.",
      "// x[i] = Kästchen i des 12x12-Rasters (Zeile * 12 + Spalte), 1 = Tinte.",
      ...Array.from({ length: C }, (_, c) => `// Klasse ${c}: ${clean(names[c] ?? "Klasse " + c)}`),
      `module ${moduleName}(`,
      `  input  wire [${nl.nInputs - 1}:0] x,`,
      `  output wire [${C - 1}:0] winner,      // one-hot: genau ein Bit ist 1`,
      `  output wire [${nl.outputs.index.length - 1}:0] index,       // Nummer der Gewinner-Klasse`,
      `  output wire [${C * bits - 1}:0] counts      // Stimmen je Klasse, ${bits} Bit pro Klasse`,
      ");",
    ];
    for (let i = 0; i < nl.a.length; i++) lines.push(`  wire n${nl.first + i};`);
    for (let i = 0; i < nl.a.length; i++) lines.push(`  assign n${nl.first + i} = ~(${ref(nl.a[i])} & ${ref(nl.b[i])});`);
    const cat = (ids) => "{" + ids.slice().reverse().map(ref).join(", ") + "}";
    lines.push(`  assign winner = ${cat(nl.outputs.winner)};`);
    lines.push(`  assign index = ${cat(nl.outputs.index)};`);
    const cnt = [];
    for (let c = 0; c < C; c++) cnt.push(...nl.outputs["count" + c]);
    lines.push(`  assign counts = ${cat(cnt)};`);
    lines.push("endmodule");
    return lines.join("\n") + "\n";
  }

  // ---- share string: version, seed, sizes, names, 4-bit function per needed gate (top-down), base64url ----
  const VERSION = 1, MAX_NAME = 40, MAX_WIDTH = 4096;
  const b64url = (bytes) => {
    let s = "";
    for (let i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
    return btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  };
  const unb64url = (str) => {
    const s = atob(str.replace(/-/g, "+").replace(/_/g, "/") + "===".slice((str.length + 3) % 4));
    const out = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
    return out;
  };
  const utf8 = (s) => new TextEncoder().encode(s);
  function encodeChip(spec) {
    const bytes = [VERSION, ...[0, 8, 16, 24].map((sh) => (spec.seed >>> sh) & 255), spec.nClasses, spec.widths.length];
    for (const w of spec.widths) bytes.push(w & 255, w >> 8);
    for (let c = 0; c < spec.nClasses; c++) {
      let chars = Array.from(String(spec.names[c] ?? "")), name = utf8(chars.join(""));
      while (name.length > MAX_NAME) { chars = chars.slice(0, -1); name = utf8(chars.join("")); }   // cut whole characters only
      bytes.push(name.length, ...name);
    }
    const need = neededMask(spec), nibbles = [];
    for (let l = spec.widths.length - 1; l >= 0; l--) for (let g = 0; g < spec.widths[l]; g++) if (need[l][g]) nibbles.push(spec.kinds[l][g]);
    for (let i = 0; i < nibbles.length; i += 2) bytes.push(nibbles[i] | ((nibbles[i + 1] ?? 0) << 4));
    return b64url(Uint8Array.from(bytes));
  }
  // returns a spec or null (the hash is untrusted input: everything is checked before use)
  function decodeChip(str, nIn = N_IN) {
    try {
      if (typeof str !== "string" || str.length > 20000 || !/^[A-Za-z0-9_-]+$/.test(str)) return null;
      const b = unb64url(str);
      let p = 0;
      const need = (n) => { if (p + n > b.length) throw new Error("short"); };
      need(7);
      if (b[p++] !== VERSION) return null;
      const seed = (b[p] | (b[p + 1] << 8) | (b[p + 2] << 16) | (b[p + 3] << 24)) >>> 0; p += 4;
      const nClasses = b[p++], L = b[p++];
      if (nClasses < 2 || nClasses > 4 || L < 1 || L > 4) return null;
      const widths = [];
      for (let l = 0; l < L; l++) { need(2); const w = b[p] | (b[p + 1] << 8); p += 2; if (w < 1 || w > MAX_WIDTH) return null; widths.push(w); }
      if (widths[L - 1] % nClasses) return null;
      const names = [], dec = new TextDecoder("utf-8", { fatal: false });
      for (let c = 0; c < nClasses; c++) { need(1); const n = b[p++]; if (n > MAX_NAME) return null; need(n); names.push(dec.decode(b.subarray(p, p + n))); p += n; }
      const { ia, ib } = makeWiring(seed, nIn, widths, SIZE);
      const ks = widths.map((w) => new Uint8Array(w)), needed = widths.map((w) => new Uint8Array(w));
      let nib = 0;
      const read = () => { const byte = p + (nib >> 1); if (byte >= b.length) throw new Error("short"); const v = nib & 1 ? b[byte] >> 4 : b[byte] & 15; nib++; return v; };
      needed[L - 1].fill(1);
      for (let l = L - 1; l >= 0; l--) for (let g = 0; g < widths[l]; g++) if (needed[l][g]) {
        const k = (ks[l][g] = read());
        if (l) { if (USES_A[k]) needed[l - 1][ia[l][g]] = 1; if (USES_B[k]) needed[l - 1][ib[l][g]] = 1; }
      }
      if (p + ((nib + 1) >> 1) !== b.length) return null;
      return { seed, nIn, widths, nClasses, names, ia, ib, kinds: ks };
    } catch (e) {
      return null;
    }
  }

  // ---- drawing to 144 bits, exactly like gatenet/dataset.py (copy of normalise from gatenet-logic.js) ----
  function normalise(gray, w, h) {
    let max = 0;
    for (const g of gray) if (g > max) max = g;
    if (max <= 0) return null;
    let x0 = w, x1 = -1, y0 = h, y1 = -1;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (gray[y * w + x] > 0.5 * max) {
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    if (x1 < 0) return null;
    const cw = x1 - x0 + 1, ch = y1 - y0 + 1;
    let cmax = 0;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) cmax = Math.max(cmax, gray[y * w + x]);
    const scale = BOX / Math.max(cw, ch);
    const pyRound = (v) => { const r = Math.round(v); return Math.abs(v % 1) === 0.5 && r % 2 ? r - 1 : r; };
    const nw = Math.max(1, pyRound(cw * scale)), nh = Math.max(1, pyRound(ch * scale));
    const top = Math.floor((SIZE - nh) / 2), left = Math.floor((SIZE - nw) / 2);
    const out = new Uint8Array(SIZE * SIZE);
    for (let ty = 0; ty < nh; ty++) for (let tx = 0; tx < nw; tx++) {
      const sx0 = tx * cw / nw, sx1 = (tx + 1) * cw / nw, sy0 = ty * ch / nh, sy1 = (ty + 1) * ch / nh;
      let sum = 0, area = 0;
      for (let y = Math.floor(sy0); y < Math.ceil(sy1); y++) {
        const wy = Math.min(y + 1, sy1) - Math.max(y, sy0);
        for (let x = Math.floor(sx0); x < Math.ceil(sx1); x++) {
          const wx = Math.min(x + 1, sx1) - Math.max(x, sx0);
          sum += wx * wy * Math.floor(gray[(y0 + y) * w + x0 + x] / cmax * 255);
          area += wx * wy;
        }
      }
      out[(top + ty) * SIZE + left + tx] = Math.round(sum / area) / 255 > 0.35 ? 1 : 0;
    }
    return out;
  }

  // ---- augmentation: shift by up to one pixel, flip a few pixels ----
  function augment(bits, r, noise) {
    const dx = r.int(3) - 1, dy = r.int(3) - 1, out = new Uint8Array(N_IN);
    for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
      const sx = x - dx, sy = y - dy;
      let v = sx >= 0 && sx < SIZE && sy >= 0 && sy < SIZE ? bits[sy * SIZE + sx] : 0;
      if (noise && r() < noise) v ^= 1;
      out[y * SIZE + x] = v;
    }
    return out;
  }

  // ---- training session (learn.py settings), one epoch per call so a page can show progress ----
  // data: [{bits: 144 x 0/1, label}], names: class names
  const DEFAULTS = { width: 320, layers: 3, group: 32, epochs: 80, copies: 40, noise: 0.02, testShare: 0.25, batch: 64, seed: 0 };
  function session(data, names, options = {}) {
    const o = { ...DEFAULTS, ...options }, C = names.length;
    const seed = o.seed >>> 0, r = rng(seed ^ 0x9E3779B9);         // wiring uses rng(seed), everything else this stream
    const train = [], test = [];
    for (let c = 0; c < C; c++) {
      const mine = data.filter((d) => d.label === c), order = r.perm(mine.length);
      const nTest = mine.length >= 4 ? Math.max(1, Math.floor(mine.length * o.testShare)) : 0;
      order.forEach((idx, i) => (i < nTest ? test : train).push(mine[idx]));
    }
    const widths = [...new Array(o.layers - 1).fill(o.width), C * o.group];
    const net = createNet({ nIn: N_IN, widths, nClasses: C, seed, tau: Math.max(1, o.group / 8), init: 3 });
    let epoch = 0;
    const curve = [];
    return {
      net, train, test, epochs: o.epochs,
      get done() { return epoch >= o.epochs; },
      step() {
        net.beta = 1 + 3 * epoch / Math.max(1, o.epochs - 1);
        const lr = epoch < o.epochs * 0.7 ? 0.05 : 0.0125;
        const items = [];
        for (const d of train) for (let k = 0; k < o.copies; k++) items.push([k ? augment(d.bits, r, o.noise) : d.bits, d.label]);
        const perm = r.perm(items.length);
        let loss = 0, correct = 0;
        for (let i = 0; i < perm.length; i += o.batch) {
          const idx = perm.subarray(i, i + o.batch), n = idx.length, X = new Float64Array(n * N_IN), y = new Int32Array(n);
          for (let s = 0; s < n; s++) { const [bits, label] = items[idx[s]]; for (let j = 0; j < N_IN; j++) X[s * N_IN + j] = bits[j]; y[s] = label; }
          const res = trainStep(net, X, y, n, lr);
          loss += res.loss * n; correct += res.correct;
        }
        epoch += 1;
        const row = { epoch, epochs: o.epochs, loss: loss / items.length, acc: correct / items.length };
        curve.push(row.loss);
        return row;
      },
      result() {
        const spec = specFrom(net, names);
        const score = (set) => set.reduce((n, d) => n + (hardPredict(spec, d.bits) === d.label ? 1 : 0), 0);
        return { spec, curve, trainCorrect: score(train), trainTotal: train.length, testCorrect: score(test), testTotal: test.length,
          test: test.map((d) => ({ bits: d.bits, label: d.label, guess: hardPredict(spec, d.bits) })) };
      },
    };
  }

  // checks that the NAND circuit gives the same answer (and votes) as the hard network on every given input
  function sameAnswers(spec, nl, inputs) {
    let same = 0;
    for (const bits of inputs) {
      const v = hardVotes(spec, bits), r = nandRun(nl, bits);
      if (r.winner === argmax(v) && r.index === r.winner && r.counts.every((c, i) => c === v[i])) same++;
    }
    return same;
  }

  const fromHex = (hex) => { const out = new Uint8Array(N_IN); for (let i = 0; i < N_IN; i++) out[i] = (parseInt(hex[i >> 2], 16) >> (3 - (i & 3))) & 1; return out; };
  const toHex = (bits) => { let s = ""; for (let i = 0; i < N_IN; i += 4) s += ((bits[i] << 3) | (bits[i + 1] << 2) | (bits[i + 2] << 1) | bits[i + 3]).toString(16); return s; };

  // built-in example set: jittered strokes drawn at the pad's line width, put through normalise (see EXAMPLE_NOTE)
  const EXAMPLE = { names: ["Herz", "Stern", "Haken"], labels: [0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,2],
    hex: [
    "0003c06fc46640660430c1d8070060000000", "0003807f867c42660260631c1f00c0080000", "0003907f866c64c60c61c3381e00c00c0000", "0001807fc66444460c20c3181f01c0080000", "0001c037826c22420430c1181b00e00c0000",
    "0003bc7fe66660660630c1181f00f0020000", "00013c3fe6e664660630c1981d8070030000", "0000381e836c26420430c1d8070030030000", "0001803f866c44460c2183b00f00e00c0000", "0003f87fc6cc64c60c3181b00e00e0060000",
    "0000600600607f83fe19c1f81f8398008000", "0000c00c00e60fe78c3181ac0fc0ce080000", "0000400e00e60fe7fc3d80f80fc0cc080000", "0000400e00fe3fc7d81f80fc0ce080000000", "0000400600fe39e70470c1841bc1fc080000",
    "0000600600703fe7fc3d81f81f81dc180000", "00006006007e3de70c3cc0fc0fc080000000", "0000c00c00ec1fc7f83f00f80f80dc080000", "0000c00c00c40bc7983101f81f81cc180000", "0000c00c00fe19e70c79818c0fe0c00c0000",
    "00000200600c0180186303201e00c00c0000", "00000000600c418630340180180000000000", "00000200600c0184106303601c00c0000000", "00000000200600c4186303601c00c0000000", "00000000600e00c6186302e0380300000000",
    "00000000200e0184306607c0380000000000", "00000600600c0180184306603e00c0000000", "00000000200600c0186303601c0080000000", "00000000200c0186303601c0080000000000", "00000200600400c0080186303301e00c0000"] };

  return { SIZE, N_IN, COEFF, rng, makeWiring, createNet, forward, trainStep, kinds, specFrom, canonical, neededMask, hardLayers, hardVotes,
    hardPredict, argmax, Netlist, compileNand, nandRun, toVerilog, encodeChip, decodeChip, normalise, augment, session, sameAnswers,
    fromHex, toHex, EXAMPLE, DEFAULTS };
}

if (typeof module !== "undefined" && module.exports) module.exports = makeTrainer();
