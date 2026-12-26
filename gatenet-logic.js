// Runs the exported NAND circuit and prepares a drawn digit exactly like gatenet/dataset.py does.
// tests/test_gatenet_js.py checks both against Python.
const SIZE = 12, BOX = 10;

// values[0] = 0, values[1] = 1, then the inputs, then one value per NAND gate
function runCircuit(net, bits) {
  const first = 2 + net.inputs;
  const values = new Uint8Array(first + net.a.length);
  values[1] = 1;
  for (let i = 0; i < net.inputs; i++) values[2 + i] = bits[i];
  for (let i = 0; i < net.a.length; i++) values[first + i] = values[net.a[i]] & values[net.b[i]] ? 0 : 1;
  const counts = net.counts.map((ids) => ids.reduce((n, id, k) => n + (values[id] << k), 0));
  return { values, counts, winner: net.winner.findIndex((id) => values[id] === 1) };
}

// gray: Float32Array (w*h), ink = high. Returns 144 bits or null if nothing is drawn.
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
    // area average over the source rectangle of this target pixel (box filter)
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

// the 16 two-input gates: value = c0 + c1*a + c2*b + c3*a*b (same table as gatenet/model.py)
const COEFF = [[0,0,0,0],[0,0,0,1],[0,1,0,-1],[0,1,0,0],[0,0,1,-1],[0,0,1,0],[0,1,1,-2],[0,1,1,-1],
  [1,-1,-1,1],[1,-1,-1,2],[1,0,-1,0],[1,0,-1,1],[1,-1,0,0],[1,-1,0,1],[1,0,0,-1],[1,0,0,0]];
const gate16 = (k, a, b) => COEFF[k][0] + COEFF[k][1] * a + COEFF[k][2] * b + COEFF[k][3] * a * b;
// the learned first layer, before it was turned into NAND: one value per learned gate
function layer1(net, bits) {
  const out = new Uint8Array(net.l1.a.length);
  for (let i = 0; i < out.length; i++) out[i] = gate16(net.l1.k[i], bits[net.l1.a[i]], bits[net.l1.b[i]]);
  return out;
}

if (typeof module !== "undefined") module.exports = { runCircuit, normalise, SIZE, layer1, gate16 };
