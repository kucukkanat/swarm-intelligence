// Layer planner: pure functions, no browser APIs (unit-tested in tests/plan.test.mjs).
//
// Every device pledges a memory budget. The coordinator holds the embedding table,
// the final norm and the LM head (and samples tokens); the transformer layers are
// dealt out as contiguous ranges along a chain: coordinator -> peer -> peer -> coordinator.

import { MAX_SEQ } from "./models.js";

export const MB = 2 ** 20, GB = 2 ** 30;
export const BASE_BYTES = 64 * MB;   // scratch buffers, pipelines, JS heap per device
export const SAFETY = 0.92;          // keep 8% of each pledge free

export function kvBytesPerLayer(model, maxSeq = MAX_SEQ) {
  return maxSeq * model.kvDim * 4 * 2;   // f32 K and V caches
}

export function layerCost(model, i, maxSeq = MAX_SEQ) {
  return model.layerBytes(i) + kvBytesPerLayer(model, maxSeq);
}

// embedding on the GPU + its CPU copy for row lookups + logits buffers
export function headBytes(model) {
  return model.embedBytes * 2 + model.vocab * 4 * 2;
}

export function requirements(model, maxSeq = MAX_SEQ) {
  let weights = 0;
  for (let i = 0; i < model.layers; i++) weights += model.layerBytes(i);
  const kv = kvBytesPerLayer(model, maxSeq) * model.layers;
  const head = headBytes(model);
  return { weights, kv, head, base: BASE_BYTES, total: weights + kv + head + BASE_BYTES };
}

const usable = (d) => d.pledgeBytes * SAFETY - BASE_BYTES;

// devices: [{ id, name, pledgeBytes, maxBind, webgpu }]
// policy: "spread" (share layers in proportion to pledges) | "fewest" (fill the biggest devices first)
export function makePlan(model, devices, { policy = "spread", maxSeq = MAX_SEQ } = {}) {
  const req = requirements(model, maxSeq);
  const live = devices.filter((d) => d.webgpu && d.pledgeBytes > 0);
  const pooled = live.reduce((a, d) => a + d.pledgeBytes, 0);
  const fail = (reason) => ({ ok: false, reason, required: req, pooled });
  if (!live.length) return fail("No device with WebGPU has pledged memory yet.");

  const hb = headBytes(model);
  const byPledge = [...live].sort((a, b) => b.pledgeBytes - a.pledgeBytes || (a.id < b.id ? -1 : 1));
  const bigBuf = byPledge.filter((d) => d.maxBind >= model.embedBytes);
  const coord = bigBuf.find((d) => usable(d) >= hb);
  if (bigBuf.length && !coord) return fail(`The coordinator also holds the embedding table and LM head (${(hb / GB).toFixed(2)} GB). Raise the pledge on ${bigBuf[0].name || "the laptop"} to at least ${((hb + BASE_BYTES) / SAFETY / GB).toFixed(2)} GB.`);
  if (!coord) return fail(`The coordinator must hold the ${(model.embedBytes / MB).toFixed(0)} MB embedding table in one GPU buffer. Phones cap buffers at 256 MB, so add a laptop or desktop.`);

  const order = [coord, ...byPledge.filter((d) => d !== coord)];
  const cap = new Map(order.map((d) => [d.id, Math.max(0, usable(d) - (d === coord ? hb : 0))]));
  const L = model.layers;
  const cost = (i) => layerCost(model, i, maxSeq);

  // how many whole layers fit, walking from a start index
  const fitFrom = (id, start, limit = Infinity) => {
    let n = 0, used = 0;
    while (start + n < L && n < limit && used + cost(start + n) <= cap.get(id)) { used += cost(start + n); n++; }
    return n;
  };

  const fewest = () => {
    const out = [];
    let at = 0;
    for (const d of order) { const n = fitFrom(d.id, at); out.push(n); at += n; }
    return out;
  };

  let counts;
  if (policy === "fewest") counts = fewest();
  else {
    // proportional to usable capacity, largest-remainder rounding
    const totalCap = order.reduce((a, d) => a + cap.get(d.id), 0);
    const raw = order.map((d) => (L * cap.get(d.id)) / (totalCap || 1));
    counts = raw.map(Math.floor);
    let left = L - counts.reduce((a, b) => a + b, 0);
    const rem = raw.map((r, k) => [r - Math.floor(r), k]).sort((a, b) => b[0] - a[0]);
    for (let k = 0; left > 0 && k < rem.length; k++, left--) counts[rem[k][1]]++;
    // clamp to what really fits, pushing any overflow further down the chain
    let at = 0, carry = 0;
    for (let k = 0; k < order.length; k++) {
      const n = fitFrom(order[k].id, at, counts[k] + carry);
      carry = counts[k] + carry - n; counts[k] = n; at += n;
    }
    if (carry) counts = fewest();   // rounding left layers homeless: fall back to greedy fill
  }

  const placed = counts.reduce((a, b) => a + b, 0);
  if (placed < L) {
    const short = Array.from({ length: L - placed }, (_, k) => cost(placed + k)).reduce((a, b) => a + b, 0);
    return fail(`Not enough pooled memory: ${L - placed} of ${L} layers still need a home (about ${(short / GB).toFixed(2)} GB more).`);
  }

  const chain = [];
  let lo = 0;
  order.forEach((d, k) => {
    const n = counts[k];
    if (n === 0 && d !== coord) return;
    let bytes = BASE_BYTES + (d === coord ? hb : 0);
    for (let i = lo; i < lo + n; i++) bytes += cost(i);
    chain.push({ id: d.id, lo, hi: lo + n, bytes, coord: d === coord });
    lo += n;
  });
  return { ok: true, coord: coord.id, chain, required: req, pooled, hops: chain.length };
}
