// Swarm Intelligence PoC: devices in a Trystero room pool their pledged memory to run
// one LLM as a layer pipeline. The coordinator embeds, runs its own layers, sends the
// hidden state round the chain of peers, gets it back, runs the LM head and samples.

import { joinRoom } from "https://esm.run/trystero@0.27.0";
import { MODELS, DEFAULT_MODEL, MAX_SEQ, MAX_NEW } from "./models.js";
import { makePlan, requirements, GB, MB } from "./plan.js";
import { probeGPU, loadSlice, isMobile } from "./loader.js";
import { aiSample } from "./sampling.js";
import { argmax } from "../engine/sampling.js";
import * as ui from "./ui.js";
import { cacheReport, clearCache } from "./cache.js";

const APP_ID = "kucukkanat/swarm-intelligence";
const QS = new URLSearchParams(location.search);
const GREEDY = QS.has("greedy");    // deterministic output, for comparing split vs solo
const SKIP_TUNE = QS.has("notune"); // skip kernel autotune (slow on software GPUs in CI)
const MAX_ANSWER = Math.min(MAX_NEW, +QS.get("maxnew") || MAX_NEW);
const $ = (id) => document.getElementById(id);

// ---------- room ----------
function roomName() {
  const m = /room=([\w-]+)/.exec(location.hash);
  if (m) return m[1];
  const r = Math.random().toString(36).slice(2, 8);
  history.replaceState(null, "", "#room=" + r);
  return r;
}
const ROOM = roomName();
const room = joinRoom({ appId: APP_ID, identity: "none" }, "swarm-" + ROOM);
const helloA = room.makeAction("hello");     // device manifest (JSON)
const planA = room.makeAction("plan");       // layer assignment (JSON)
const hiddenA = room.makeAction("h");        // activations (Float32Array) + metadata
const promptA = room.makeAction("prompt");   // chat prompt -> coordinator
const outA = room.makeAction("out");         // coordinator -> everyone: tokens + stats

// ---------- state ----------
const S = {
  selfId: null,
  me: null,                 // my manifest
  peers: new Map(),         // peerId -> { ...manifest, rtt, seen }
  modelKey: DEFAULT_MODEL,
  policy: "spread",
  plan: null,               // active plan (from the 'plan' action)
  slice: null,              // { engine, tok, device } for my part of the active plan
  busy: false,              // coordinator: a generation is running
  waiters: new Map(),       // seq -> resolve
  seq: 1,
  lastStats: null,
  chat: [],
};

const fmtGB = (b) => (b / GB).toFixed(2) + " GB";

async function init() {
  const self = await room.getSelf();
  S.selfId = self.peerId;
  const gpu = await probeGPU();
  const mobile = isMobile(gpu.cls);
  const saved = JSON.parse(localStorage.getItem("swarm-intel-prefs") || "{}");
  S.me = {
    id: S.selfId,
    name: saved.name || `${gpu.cls}-${S.selfId.slice(0, 4)}`,
    cls: gpu.cls, gpu: gpu.gpu, webgpu: gpu.webgpu, maxBind: gpu.maxBind, mobile,
    pledgeGB: saved.pledgeGB ?? (mobile ? 1.0 : 4),
    duty: saved.duty ?? 100,
    state: gpu.webgpu ? "idle" : "no-webgpu", status: gpu.webgpu ? "idle" : "WebGPU unavailable", pct: 0,
    planId: null, range: null, computeMs: null,
  };
  ui.mountSelf(S.me, {
    onPledge: (gb) => updateMe({ pledgeGB: gb }, true),
    onDuty: (d) => updateMe({ duty: d }, true),
    onName: (n) => updateMe({ name: n }, true),
  });
  ui.mountControls({
    models: MODELS, modelKey: S.modelKey, policy: S.policy,
    onModel: (k) => { S.modelKey = k; render(); },
    onPolicy: (p) => { S.policy = p; render(); },
    onStart: startPlan,
    onSend: (text) => submitPrompt(text),
    roomName: ROOM,
  });
  wireRoom();
  refreshStorage();
  setInterval(() => broadcastHello(), 4000);
  setInterval(pingPeers, 3000);
  render();
}

function updateMe(patch, persist = false) {
  Object.assign(S.me, patch);
  if (persist) localStorage.setItem("swarm-intel-prefs", JSON.stringify({ name: S.me.name, pledgeGB: S.me.pledgeGB, duty: S.me.duty }));
  scheduleHello();
  render();
}

let helloTimer = null;
function scheduleHello() { if (!helloTimer) helloTimer = setTimeout(() => { helloTimer = null; broadcastHello(); }, 250); }
function broadcastHello(target) { helloA.send(S.me, target ? { target } : undefined).catch(() => {}); }

function allDevices() { return [S.me, ...S.peers.values()]; }
const nameOf = (id) => (id === S.selfId ? S.me.name : S.peers.get(id)?.name || id.slice(0, 6));

function wireRoom() {
  room.onPeerJoin(({ peerId }) => {
    S.peers.set(peerId, S.peers.get(peerId) || { id: peerId, name: "joining…", pledgeGB: 0, state: "joining", seen: Date.now() });
    broadcastHello(peerId);
    if (S.plan && S.plan.coord === S.selfId) planA.send(S.plan, { target: peerId }).catch(() => {});
    render();
  });
  room.onPeerLeave(({ peerId }) => {
    S.peers.delete(peerId);
    if (S.plan?.chain.some((c) => c.id === peerId)) {
      S.plan.broken = `${nameOf(peerId)} left the room. Press Start to plan again.`;
      for (const [, w] of S.waiters) w.reject(new Error("a device in the pipeline left"));
      S.waiters.clear();
    }
    render();
  });
  helloA.onMessage((m, { peerId }) => {
    const prev = S.peers.get(peerId) || {};
    S.peers.set(peerId, { ...prev, ...m, id: peerId, seen: Date.now() });
    render();
  });
  planA.onMessage((p) => applyPlan(p));
  hiddenA.onMessage((data, { metadata }) => onHidden(data, metadata));
  promptA.onMessage((m, { peerId }) => { if (S.plan?.coord === S.selfId) generate(m.text, nameOf(peerId)); });
  outA.onMessage((m) => onOut(m));
}

async function pingPeers() {
  for (const [id, p] of S.peers) {
    room.ping(id).then((ms) => { p.rtt = ms; }).catch(() => {});
  }
  render();
}

// ---------- planning & loading ----------
function devicesForPlan() {
  return allDevices().map((d) => ({ id: d.id, name: d.name, pledgeBytes: (d.pledgeGB || 0) * GB, maxBind: d.maxBind || 0, webgpu: !!d.webgpu }));
}
const previewPlan = () => makePlan(MODELS[S.modelKey], devicesForPlan(), { policy: S.policy });

function startPlan() {
  const p = previewPlan();
  if (!p.ok) { ui.toast(p.reason); return; }
  const plan = { id: Math.random().toString(36).slice(2, 10), model: S.modelKey, policy: S.policy, coord: p.coord, chain: p.chain.map(({ id, lo, hi, bytes }) => ({ id, lo, hi, bytes })) };
  planA.send(plan).catch(() => {});
  applyPlan(plan);
}

let loadGen = 0;
async function applyPlan(plan) {
  if (S.plan?.id === plan.id) return;
  S.plan = plan;
  S.modelKey = plan.model;
  S.lastStats = null;
  ui.setModel(plan.model);
  const my = plan.chain.find((c) => c.id === S.selfId);
  const gen = ++loadGen;
  if (S.slice) { try { S.slice.device.destroy(); } catch {} S.slice = null; }
  if (!my) { updateMe({ state: "standby", status: "not needed in this plan", planId: plan.id, range: null, pct: 0 }); return; }
  updateMe({ state: "loading", status: "starting…", planId: plan.id, range: [my.lo, my.hi], pct: 0 });
  refreshStorage();
  keepAwake();
  try {
    const slice = await loadSlice({
      model: MODELS[plan.model], lo: my.lo, hi: my.hi, coord: plan.coord === S.selfId, mobile: S.me.mobile, skipTune: SKIP_TUNE,
      onStatus: (s) => gen === loadGen && updateMe({ status: s }),
      onProgress: (f) => { if (gen === loadGen && Math.round(f * 100) !== S.me.pct) updateMe({ pct: Math.round(f * 100) }); },
      onGpuError: (msg) => updateMe({ state: "error", status: "GPU error: " + msg.slice(0, 200) }),
    });
    if (gen !== loadGen) { try { slice.device.destroy(); } catch {} return; }
    S.slice = slice;
    const mb = (b) => (b / MB).toFixed(0) + " MB";
    if (slice.traffic.net > MB) ui.toast(`Loaded: ${mb(slice.traffic.net)} downloaded and saved, ${mb(slice.traffic.cache)} from cache`);
    else ui.toast(`Loaded ${mb(slice.traffic.cache)} from this device's cache. Nothing downloaded.`);
    slice.device.lost?.then((l) => updateMe({ state: "error", status: "GPU device lost: " + (l.message || l.reason) }));
    updateMe({ state: "ready", status: "ready", pct: 100 });
  } catch (e) {
    if (gen === loadGen) updateMe({ state: "error", status: String(e.message || e) });
  }
  setTimeout(refreshStorage, 1500);   // cache writes finish shortly after the GPU upload
}

function pipelineReady() {
  const p = S.plan;
  if (!p || p.broken) return false;
  return p.chain.every((c) => { const d = c.id === S.selfId ? S.me : S.peers.get(c.id); return d && d.planId === p.id && d.state === "ready"; });
}

let wakeLock = null;
async function keepAwake() { try { wakeLock ??= await navigator.wakeLock?.request("screen"); wakeLock?.addEventListener("release", () => { wakeLock = null; }); } catch {} }
document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible" && S.me?.state !== "idle") keepAwake(); });

// ---------- model cache ----------
async function refreshStorage() {
  const rep = await cacheReport().catch(() => null);
  if (!rep) { document.getElementById("storage").innerHTML = '<div class="muted">This browser has no Cache API, so weights are downloaded on every load.</div>'; return; }
  ui.renderStorage(rep, MODELS, {
    busy: S.me.state === "loading",
    onClear: async () => {
      await clearCache().catch((e) => ui.toast("Could not clear: " + e.message));
      ui.toast("Model cache cleared. The next load downloads again.");
      refreshStorage();
    },
  });
}

// ---------- pipeline: workers ----------
let queue = Promise.resolve();   // one GPU job at a time on this device
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const toF32 = (data) => {
  if (data instanceof Float32Array) return data;
  const u8 = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  return new Float32Array(u8.slice().buffer);
};

function onHidden(data, meta) {
  const x = toF32(data);
  if (meta.ret) {                                  // back at the coordinator
    const w = S.waiters.get(meta.seq);
    if (w) { S.waiters.delete(meta.seq); w.resolve({ x, trace: meta.trace }); }
    return;
  }
  queue = queue.then(() => runStage(x, meta)).catch((e) => updateMe({ state: "error", status: "stage failed: " + (e.message || e) }));
}

async function runStage(x, meta) {
  const p = S.plan;
  if (!p || p.id !== meta.plan || !S.slice) return;
  const k = p.chain.findIndex((c) => c.id === S.selfId);
  const t0 = performance.now();
  const out = meta.n === 1 ? await S.slice.engine.runHidden(x, meta.pos) : await S.slice.engine.runHiddenBatch(x, meta.pos);
  const ms = performance.now() - t0;
  await throttle(ms);
  S.me.computeMs = ms;
  const next = p.chain[k + 1]?.id;
  const trace = [...meta.trace, { id: S.selfId, ms, t: Date.now() }];
  await hiddenA.send(out, { target: next || p.coord, metadata: { ...meta, trace, ret: !next } });
}

// owner's compute cap: after a pass that took `ms`, idle so GPU busy time stays under duty%
const throttle = (ms) => (S.me.duty < 100 ? sleep(ms * (100 / S.me.duty - 1)) : Promise.resolve());

// ---------- pipeline: coordinator ----------
function hop(x, pos, n) {
  const p = S.plan;
  if (p.chain.length === 1) return Promise.resolve({ x, trace: [] });
  const seq = S.seq++;
  return new Promise((resolve, reject) => {
    S.waiters.set(seq, { resolve, reject });
    setTimeout(() => { if (S.waiters.delete(seq)) reject(new Error("pipeline timeout: a device stopped answering")); }, 60000);
    hiddenA.send(x, { target: p.chain[1].id, metadata: { plan: p.id, seq, pos, n, trace: [], ret: false } }).catch(reject);
  });
}

async function coordPass(ids, pos, needLogits) {
  const eng = S.slice.engine;
  const t0 = performance.now();
  const h = ids.length === 4 ? await eng.embedRunBatch(ids, pos) : await eng.embedRun(ids[0], pos);
  const myMs = performance.now() - t0;
  await throttle(myMs);
  const { x, trace } = await hop(h, pos, ids.length);
  let logits = null, headMs = 0;
  if (needLogits) { const t1 = performance.now(); logits = await eng.headFromHidden(x); headMs = performance.now() - t1; }
  const total = performance.now() - t0;
  const stages = [{ id: S.selfId, ms: myMs + headMs }, ...trace.map((t) => ({ id: t.id, ms: t.ms }))];
  const compute = stages.reduce((a, s) => a + s.ms, 0);
  return { logits, stats: { total, stages, network: Math.max(0, total - compute) } };
}

function submitPrompt(text) {
  if (!text.trim()) return;
  if (!pipelineReady()) { ui.toast("The pipeline is not ready yet."); return; }
  if (S.plan.coord === S.selfId) generate(text, S.me.name);
  else promptA.send({ text }, { target: S.plan.coord }).catch(() => ui.toast("Could not reach the coordinator."));
}

function emit(m) { outA.send(m).catch(() => {}); onOut(m); }

async function generate(text, who) {
  if (S.busy) { emit({ k: "note", text: `Busy: ${who}'s prompt was ignored. Wait for the current answer to finish.` }); return; }
  if (!pipelineReady()) return;
  S.busy = true;
  const { tok } = S.slice;
  const V = tok.vocab;
  const ids = [V["<|im_start|>"], ...tok.encode("user\n" + text), V["<|im_end|>"], ...tok.encode("\n"), V["<|im_start|>"], ...tok.encode("assistant\n"),
    V["<think>"], ...tok.encode("\n\n"), V["</think>"], ...tok.encode("\n\n")];
  const stop = new Set([V["<|im_end|>"], V["<|endoftext|>"]]);
  emit({ k: "start", who, text });
  try {
    if (ids.some((t) => !Number.isInteger(t))) throw new Error("tokenizer is missing special tokens");
    if (ids.length > MAX_SEQ - 32) throw new Error(`prompt is ${ids.length} tokens; the context is ${MAX_SEQ}`);
    // prefill: 4 prompt tokens per lap round the chain, no LM head
    const tPre = performance.now();
    let pos = 0;
    while (ids.length - 1 - pos >= 4) { await coordPass(ids.slice(pos, pos + 4), pos, false); pos += 4; }
    while (pos < ids.length - 1) { await coordPass([ids[pos]], pos, false); pos++; }
    const prefillMs = performance.now() - tPre;
    // decode (the last prompt token's pass yields the first answer token)
    const tDec = performance.now();
    let { logits, stats } = await coordPass([ids[pos]], pos, true);
    pos++;
    const out = [];
    for (let i = 0; i < MAX_ANSWER && pos < MAX_SEQ; i++) {
      const next = GREEDY ? argmax(logits) : aiSample(logits, 0.7, 40);
      if (stop.has(next)) break;
      out.push(next);
      emit({ k: "tok", text: tok.decode(out), n: out.length, tps: out.length / ((performance.now() - tDec) / 1000), stats });
      ({ logits, stats } = await coordPass([next], pos, true));
      pos++;
    }
    const secs = (performance.now() - tDec) / 1000;
    emit({ k: "end", text: tok.decode(out), n: out.length, tps: out.length / secs, prefill: { tokens: ids.length, ms: prefillMs }, stats });
  } catch (e) {
    emit({ k: "error", text: String(e.message || e) });
  } finally {
    S.busy = false;
  }
}

function onOut(m) {
  if (m.k === "start") S.chat.push({ who: m.who, text: m.text, user: true }, { who: "model", text: "", live: true });
  else if (m.k === "tok" || m.k === "end") {
    const last = S.chat.at(-1);
    if (last && last.live) { last.text = m.text; last.tps = m.tps; last.n = m.n; if (m.k === "end") { last.live = false; last.prefill = m.prefill; } }
    if (m.stats) { S.lastStats = m.stats; ui.pulsePipeline(m.stats); }
  } else if (m.k === "error" || m.k === "note") {
    const last = S.chat.at(-1);
    if (last?.live) last.live = false;
    S.chat.push({ who: "swarm", text: (m.k === "error" ? "⚠ " : "") + m.text, sys: true });
  }
  ui.renderChat(S.chat, pipelineReady() && !S.chat.at(-1)?.live);
}

// ---------- render ----------
let rafPending = false;
function render() {
  if (rafPending) return;
  rafPending = true;
  requestAnimationFrame(() => {
    rafPending = false;
    const model = MODELS[S.modelKey];
    const devices = allDevices();
    const preview = previewPlan();
    const active = S.plan && !S.plan.broken ? S.plan : null;
    ui.renderAll({
      selfId: S.selfId, me: S.me, devices, model, req: requirements(model), preview,
      plan: S.plan, active, ready: pipelineReady(), stats: S.lastStats, nameOf,
    });
    ui.renderChat(S.chat, pipelineReady() && !S.chat.at(-1)?.live);
  });
}

init().catch((e) => ui.toast("Startup failed: " + (e.message || e)));
