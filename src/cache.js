// Persistent model cache (Cache API). Each tensor's byte range is stored as one entry, so a
// device keeps exactly the slice it ran and a refresh loads it from disk. Writes go through
// a stream tee: the bytes flow to the GPU and to disk at the same time, with no extra
// tensor-sized copy in JS (this matters on iPhone). Cache.put is atomic, so an interrupted
// download never leaves a half-written entry behind.

const CACHE = "swarm-intel-weights-v1";
const ORIGIN = "https://weights.invalid/";
let cachePromise = null;
export const openCache = () => (cachePromise ??= (globalThis.caches ? caches.open(CACHE) : Promise.reject()).catch(() => null));

const rangeKey = (url, lo, hi) => `${ORIGIN}r/${encodeURIComponent(url)}/${lo}-${hi}`;
const jsonKey = (url) => `${ORIGIN}j/${encodeURIComponent(url)}`;

export const traffic = { cache: 0, net: 0 };   // bytes served from disk vs network this load

let persistAsked = false;
async function askPersist() {
  if (persistAsked) return;
  persistAsked = true;
  try { await navigator.storage?.persist?.(); } catch {}
}

// Ranges above CHUNK are stored as several entries: one huge Cache.put (the 300+ MB embedding
// table) can fail with QuotaExceededError even when plenty of quota is left.
const CHUNK = 32 * 2 ** 20;
const nChunks = (n) => Math.ceil(n / CHUNK);
const chunkKey = (url, lo, hi, i) => `${rangeKey(url, lo, hi)}/c${i}`;
const chunkLen = (n, i) => Math.min(CHUNK, n - i * CHUNK);
const putEntry = (c, key, body, len) =>
  c.put(key, new Response(body, { headers: { "x-len": String(len), "content-type": "application/octet-stream" } }))
    .catch((e) => console.warn("model cache: write failed", len, e?.name, e?.message));

async function readChunked(c, url, lo, hi, n) {
  const hits = [];
  for (let i = 0; i < nChunks(n); i++) {
    const h = await c.match(chunkKey(url, lo, hi, i)).catch(() => null);
    if (!h || h.headers.get("x-len") !== String(chunkLen(n, i))) return null;
    hits.push(h);
  }
  let i = 0, reader = null;
  return new Response(new ReadableStream({
    async pull(ctrl) {
      for (;;) {
        if (!reader) { if (i >= hits.length) { ctrl.close(); return; } reader = hits[i++].body.getReader(); }
        const { value, done } = await reader.read();
        if (done) { reader = null; continue; }
        ctrl.enqueue(value); return;
      }
    },
    cancel() { reader?.cancel(); },
  }), { headers: { "content-length": String(n) } });
}

// pass the network body through to the caller while cutting it into CHUNK-sized cache entries
function writeChunked(c, url, lo, hi, n, body) {
  const reader = body.getReader();
  let buf = new Uint8Array(Math.min(CHUNK, n)), fill = 0, idx = 0;
  const flush = () => {
    if (!fill) return;
    putEntry(c, chunkKey(url, lo, hi, idx), buf.slice(0, fill), fill);
    idx++; fill = 0;
    buf = new Uint8Array(Math.min(CHUNK, n - idx * CHUNK) || 1);
  };
  return new ReadableStream({
    async pull(ctrl) {
      const { value, done } = await reader.read();
      if (done) { flush(); ctrl.close(); return; }
      for (let off = 0; off < value.length;) {
        const k = Math.min(value.length - off, buf.length - fill);
        buf.set(value.subarray(off, off + k), fill);
        fill += k; off += k;
        if (fill === buf.length) flush();
      }
      ctrl.enqueue(value);
    },
    cancel() { reader.cancel(); },
  });
}

// fetchNet: () => Promise<Response with status 206>
export async function cachedRange(url, lo, hi, fetchNet, { skipCache = false } = {}) {
  const n = hi - lo + 1;
  const c = await openCache();
  const key = rangeKey(url, lo, hi);
  if (c && !skipCache) {
    const hit = n > CHUNK ? await readChunked(c, url, lo, hi, n)
      : await c.match(key).then((h) => (h && h.headers.get("x-len") === String(n) ? h : null)).catch(() => null);
    if (hit) { traffic.cache += n; return hit; }
  }
  const r = await fetchNet();
  traffic.net += n;
  if (!c || !r.body) return r;
  askPersist();
  let body;
  if (n > CHUNK) body = writeChunked(c, url, lo, hi, n, r.body);
  else { const [toCaller, toDisk] = r.body.tee(); putEntry(c, key, toDisk, n); body = toCaller; }
  return new Response(body, { status: 206, headers: { "content-length": String(n) } });
}

export async function dropRange(url, lo, hi) {
  const c = await openCache();
  if (!c) return;
  const n = hi - lo + 1;
  await c.delete(rangeKey(url, lo, hi)).catch(() => {});
  for (let i = 0; i < nChunks(n); i++) await c.delete(chunkKey(url, lo, hi, i)).catch(() => {});
}

export async function cachedJson(url) {
  const c = await openCache();
  const hit = c && (await c.match(jsonKey(url)).catch(() => null));
  if (hit) return hit.json();
  const r = await fetch(url);
  if (!r.ok) throw new Error(`fetch ${url}: ${r.status}`);
  if (c) await c.put(jsonKey(url), r.clone()).catch(() => {});
  return r.json();
}

// { total, byUrl: Map(url -> bytes), usage, quota, persisted }
export async function cacheReport() {
  const out = { total: 0, byUrl: new Map(), usage: null, quota: null, persisted: null };
  const c = await openCache();
  if (c) {
    for (const req of await c.keys()) {
      const m = /\/r\/([^/]+)\/(\d+)-(\d+)(?:\/c(\d+))?$/.exec(req.url);
      if (!m) continue;
      const url = decodeURIComponent(m[1]), full = +m[3] - +m[2] + 1;
      const n = m[4] === undefined ? full : chunkLen(full, +m[4]);
      out.byUrl.set(url, (out.byUrl.get(url) || 0) + n);
      out.total += n;
    }
  }
  try { const e = await navigator.storage?.estimate?.(); out.usage = e?.usage ?? null; out.quota = e?.quota ?? null; } catch {}
  try { out.persisted = await navigator.storage?.persisted?.(); } catch {}
  return out;
}

export async function clearCache() {
  cachePromise = null;
  if (globalThis.caches) await caches.delete(CACHE);
}
