// Loads one device's slice of a model straight from Hugging Face into WebGPU buffers.
// Adapted from SwarmLLM's room loader (MIT, see engine/LICENSE-swarmllm): HTTP range
// requests per tensor, streamed through a small staging area so an iPhone tab never
// holds a tensor-sized copy in JS memory.

import { DenseEngine, makeTokenizer, gpuSelfTest, kernelMicroTests, autotuneCoop } from "../engine/engine.js";
import { parseGGUFHeader, ggufWeights, gpuUploadEntry, streamEntryToGPU, GGML_EMBED } from "../engine/gguf.js";
import { MAX_SEQ } from "./models.js";
import { cachedRange, cachedJson, dropRange, traffic } from "./cache.js";

export function deviceClass() {
  const ua = navigator.userAgent;
  const touchMac = /Macintosh/.test(ua) && navigator.maxTouchPoints > 1;   // iPadOS reports as Mac
  if (/iPhone/.test(ua)) return "iPhone";
  if (/iPad/.test(ua) || touchMac) return "iPad";
  if (/Android/.test(ua)) return "Android";
  if (/Mac/.test(ua)) return "Mac";
  if (/Windows/.test(ua)) return "Windows";
  if (/Linux/.test(ua)) return "Linux";
  return "Device";
}

export const isMobile = (cls) => cls === "iPhone" || cls === "iPad" || cls === "Android";

// What this browser can offer. Real GPU memory is hidden from web pages, so the
// pledge is the owner's call; we only report the hard per-buffer limits.
export async function probeGPU() {
  const cls = deviceClass();
  const out = { cls, webgpu: false, gpu: "no WebGPU", maxBuf: 0, maxBind: 0, mem: navigator.deviceMemory || null };
  try {
    const a = await navigator.gpu?.requestAdapter();
    if (a) {
      const info = a.info || {};
      out.webgpu = true;
      out.gpu = [info.vendor, info.architecture || info.device].filter(Boolean).join(" ") || "GPU";
      const phoneCap = isMobile(cls) ? 256 * 2 ** 20 : Infinity;
      out.maxBuf = Math.min(a.limits.maxBufferSize, phoneCap);
      out.maxBind = Math.min(a.limits.maxStorageBufferBindingSize, phoneCap);
    }
  } catch {}
  return out;
}

// ---- weight fetching ----
// Hugging Face answers with a 302 to a signed CDN URL. Safari can lose the Range header on
// that redirect, or answer from its HTTP cache with a full 200, so: resolve the redirect once,
// range-request the final URL directly, bypass the HTTP cache, and retry anything but a 206.
const finalUrls = new Map();
async function resolveUrl(url, fresh = false) {
  if (!fresh && finalUrls.has(url)) return finalUrls.get(url);
  const r = await fetch(url, { headers: { Range: "bytes=0-0" }, cache: "no-store" });
  r.body?.cancel().catch(() => {});
  const final = r.url && r.url !== url ? r.url : url;
  finalUrls.set(url, final);
  return final;
}

async function netRange(url, lo, hi) {
  let lastStatus = 0;
  for (let attempt = 0; attempt < 4; attempt++) {
    const target = await resolveUrl(url, attempt > 1).catch(() => url);
    let r = null;
    try { r = await fetch(target, { headers: { Range: `bytes=${lo}-${hi}` }, cache: "no-store" }); }
    catch (e) { lastStatus = String(e.message || e); }
    if (r && r.status === 206) return r;
    if (r) { lastStatus = r.status; r.body?.cancel().catch(() => {}); }   // never read a full-file body
    await new Promise((res) => setTimeout(res, 400 * (attempt + 1)));
  }
  throw new Error(`model host refused range request (${lastStatus}) after 4 tries`);
}

const rangeFetch = (url, lo, hi, opts) => cachedRange(url, lo, hi, () => netRange(url, lo, hi), opts);

async function fetchHeader(url) {
  for (let size = 12 * 2 ** 20; ; size *= 2) {
    const buf = await (await rangeFetch(url, 0, size - 1)).arrayBuffer();
    try { return parseGGUFHeader(buf, { skipTokenizer: true }); }
    catch (e) { if (size >= 128 * 2 ** 20) throw e; }
  }
}

// Load layers [lo, hi) (+ embedding/head when `coord`). onStatus(text), onProgress(0..1).
export async function loadSlice({ model, lo, hi, coord, mobile, onStatus, onProgress, onGpuError, skipTune = false }) {
  onStatus("requesting GPU…");
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error("no WebGPU on this device");
  const cap = (v) => (mobile ? Math.min(v, 256 * 2 ** 20) : v);
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxBufferSize: cap(adapter.limits.maxBufferSize),
      maxStorageBufferBindingSize: cap(adapter.limits.maxStorageBufferBindingSize),
    },
  });
  device.addEventListener?.("uncapturederror", (ev) => onGpuError?.(ev.error?.message || "GPU error"));

  onStatus("testing GPU kernels…");
  const tdev = await (await navigator.gpu.requestAdapter()).requestDevice();
  const st = await gpuSelfTest(tdev);
  if (!st.ok) throw new Error("GPU self-test failed: " + st.detail);
  const mt = await kernelMicroTests(tdev);
  if (!mt.ok) throw new Error("GPU kernel test failed: " + mt.firstFail);
  try { tdev.destroy(); } catch {}

  onStatus("tuning kernels…");
  const tune = skipTune ? { wg: 256, rows: 4 } : await autotuneCoop(device).catch(() => ({ wg: 256, rows: 4 }));

  onStatus("reading model index…");
  traffic.cache = traffic.net = 0;
  const cfg = await cachedJson(model.cfg);
  const tok = coord ? makeTokenizer(await cachedJson(model.tok)) : null;
  const G = await fetchHeader(model.gguf);

  const opts = { lo, hi, hasEmbed: coord, hasHead: coord };
  const streamOpts = { pace: mobile ? 300 : 0, staging: mobile ? 2 * 2 ** 20 : 8 * 2 ** 20 };
  const span = (info) => [model.gguf, info.byteOffset, info.byteOffset + info.byteLength - 1];
  const openRange = (info, opts) => rangeFetch(...span(info), opts);
  // a cached entry that comes back short is dropped and fetched again from the network
  G.streamEntry = async (info) => {
    try { return await streamEntryToGPU(device, info, openRange, streamOpts); }
    catch (e) {
      if (!/short tensor/.test(String(e))) throw e;
      await dropRange(...span(info));
      return streamEntryToGPU(device, info, (i) => openRange(i, { skipCache: true }), streamOpts);
    }
  };
  const bytesOf = async (info) => {
    let b = new Uint8Array(await (await openRange(info)).arrayBuffer());
    if (b.length !== info.byteLength) { await dropRange(...span(info)); b = new Uint8Array(await (await openRange(info, { skipCache: true })).arrayBuffer()); }
    return b;
  };

  let total = 0;
  for (const t of Object.values(G.tensors)) {
    const m = /^blk\.(\d+)\./.exec(t.name);
    if (m ? (+m[1] >= lo && +m[1] < hi) : coord && /^(token_embd|output_norm|output)\.weight$/.test(t.name)) total += t.byteLength;
  }
  onStatus("loading weights…");
  const weights = await ggufWeights(G, bytesOf, opts, (done) => {
    onProgress(total ? done / total : 1);
    onStatus(traffic.net > traffic.cache ? "downloading weights (saving to this device)…" : "loading weights from this device's cache…");
  },
    (e, name) => gpuUploadEntry(device, e, name === GGML_EMBED));

  onStatus("compiling shaders…");
  const engine = await DenseEngine.create({
    device, cfg, weights, layerRange: [lo, hi], hasEmbed: coord, hasHead: coord,
    maxSeq: MAX_SEQ, coopWG: tune.wg, coopRows: tune.rows,
  });
  onProgress(1);
  return { engine, tok, device, traffic: { ...traffic } };
}
