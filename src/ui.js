// DOM rendering for the dashboard. No framework: small render functions over innerHTML.

import { GB, MB } from "./plan.js";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const gb = (b) => (b / GB).toFixed(2);

// stable colour per peer
export function colorOf(id) {
  let h = 0;
  for (const c of String(id)) h = (h * 31 + c.charCodeAt(0)) >>> 0;
  return `hsl(${h % 360} 70% 58%)`;
}
const ICON = { iPhone: "📱", iPad: "📱", Android: "📱", Mac: "💻", Windows: "🖥️", Linux: "🖥️", Device: "🔌" };

export function toast(text) {
  const t = $("toast");
  t.textContent = text;
  t.classList.add("show");
  clearTimeout(toast.t);
  toast.t = setTimeout(() => t.classList.remove("show"), 5000);
}

// ---------- this device ----------
export function mountSelf(me, { onPledge, onDuty, onName }) {
  const max = me.mobile ? 1.25 : 16;
  $("self").innerHTML = `
    <div class="self-head"><span class="big-icon">${ICON[me.cls] || "🔌"}</span>
      <div><input id="self-name" value="${esc(me.name)}" maxlength="24" aria-label="Device name">
      <div class="muted">${esc(me.cls)} · ${esc(me.gpu)} · max GPU buffer ${me.maxBind ? (me.maxBind / MB).toFixed(0) + " MB" : "n/a"}</div></div></div>
    <label class="slider">Memory I share <b id="pledge-v">${me.pledgeGB.toFixed(2)} GB</b>
      <input id="pledge" type="range" min="0" max="${max}" step="0.25" value="${Math.min(me.pledgeGB, max)}"></label>
    ${me.mobile ? `<div class="hint">iOS Safari kills a tab at roughly 1.5 GB, so keep this at 1.25 GB or below.</div>` : `<div class="hint">Browsers don't report GPU memory, so set what you are willing to share. Leave room for your other apps.</div>`}
    <label class="slider">Max GPU busy time <b id="duty-v">${me.duty}%</b>
      <input id="duty" type="range" min="10" max="100" step="5" value="${me.duty}"></label>
    <div class="hint">Below 100%, this device waits between passes. That keeps it cool but slows every token down.</div>
    ${me.webgpu ? "" : `<div class="warn">This browser has no WebGPU. It can watch the room but can't compute.</div>`}`;
  $("pledge").oninput = (e) => { const v = +e.target.value; $("pledge-v").textContent = v.toFixed(2) + " GB"; onPledge(v); };
  $("duty").oninput = (e) => { const v = +e.target.value; $("duty-v").textContent = v + "%"; onDuty(v); };
  $("self-name").onchange = (e) => onName(e.target.value.trim() || me.name);
}

// ---------- controls ----------
export function mountControls({ models, modelKey, policy, onModel, onPolicy, onStart, onSend, roomName }) {
  $("model").innerHTML = Object.entries(models).map(([k, m]) => `<option value="${k}" ${k === modelKey ? "selected" : ""}>${esc(m.label)}</option>`).join("");
  $("model").onchange = (e) => onModel(e.target.value);
  $("policy").value = policy;
  $("policy").onchange = (e) => onPolicy(e.target.value);
  $("start").onclick = onStart;
  $("room-name").textContent = roomName;
  $("copy-link").onclick = async () => { try { await navigator.clipboard.writeText(location.href); toast("Room link copied"); } catch { toast(location.href); } };
  $("qr-btn").onclick = showQR;
  const send = () => { const v = $("prompt").value; if (v.trim()) { onSend(v); $("prompt").value = ""; } };
  $("send").onclick = send;
  $("prompt").onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } };
}
export function setModel(k) { $("model").value = k; }

async function showQR() {
  const box = $("qr");
  if (box.classList.toggle("show") === false) return;
  try {
    const { default: qrcode } = await import("https://esm.run/qrcode-generator@1.4.4");
    const qr = qrcode(0, "M");
    qr.addData(location.href);
    qr.make();
    box.innerHTML = qr.createSvgTag({ cellSize: 5, margin: 2, scalable: true }) + `<div class="muted">Scan with the iPhone camera to join this room</div>`;
  } catch { box.innerHTML = `<div class="muted">${esc(location.href)}</div>`; }
}

// ---------- the dashboard ----------
export function renderAll({ selfId, me, devices, model, req, preview, plan, active, ready, stats, nameOf }) {
  const shown = active || (preview.ok ? preview : null);
  const assigned = new Map((shown?.chain || []).map((c) => [c.id, c]));
  const pooled = devices.reduce((a, d) => a + (d.webgpu ? (d.pledgeGB || 0) * GB : 0), 0);

  // --- requirement vs pool ---
  const scale = Math.max(req.total, pooled) * 1.08 || 1;
  const enough = pooled >= req.total;
  $("need").innerHTML = `
    <div class="need-nums">
      <div><div class="k">Model needs</div><div class="v">${gb(req.total)} GB</div></div>
      <div><div class="k">Room has</div><div class="v ${enough ? "ok" : "bad"}">${gb(pooled)} GB</div></div>
      <div><div class="k">Devices</div><div class="v">${devices.filter((d) => d.webgpu).length}</div></div>
    </div>
    <div class="poolbar">
      ${devices.filter((d) => d.webgpu && d.pledgeGB > 0).map((d) => {
        const w = ((d.pledgeGB * GB) / scale) * 100;
        const a = assigned.get(d.id);
        const fill = a ? Math.min(100, (a.bytes / (d.pledgeGB * GB)) * 100) : 0;
        return `<div class="seg" style="width:${w}%;--c:${colorOf(d.id)}" title="${esc(d.name)}: pledged ${d.pledgeGB} GB${a ? `, uses ${gb(a.bytes)} GB` : ""}">
          <div class="seg-fill" style="width:${fill}%"></div><span>${esc(d.name)}</span></div>`;
      }).join("")}
      <div class="need-line" style="left:${(req.total / scale) * 100}%"><span>needed</span></div>
    </div>
    <div class="breakdown">
      <span><i style="background:#7aa2ff"></i>layer weights ${gb(req.weights)} GB</span>
      <span><i style="background:#c49bff"></i>KV cache ${gb(req.kv)} GB</span>
      <span><i style="background:#ffb86b"></i>embedding + LM head ${gb(req.head)} GB</span>
      <span><i style="background:#888"></i>runtime ${gb(req.base)} GB</span>
    </div>
    <div class="alone">${devices.filter((d) => d.webgpu).map((d) => {
      const ok = d.pledgeGB * GB * 0.92 >= req.total;
      return `<span class="${ok ? "ok" : "bad"}">${ok ? "✓" : "✗"} ${esc(d.name)} alone: ${Number(d.pledgeGB).toFixed(2)} / ${gb(req.total)} GB</span>`;
    }).join("")}</div>
    <div class="note">${esc(model.note)}</div>`;

  // --- layer map ---
  const owner = new Array(model.layers).fill(null);
  for (const c of shown?.chain || []) for (let i = c.lo; i < c.hi; i++) owner[i] = c.id;
  const coord = shown?.coord;
  const cell = (id, label, title) => `<div class="cell ${id ? "" : "empty"}" style="${id ? `--c:${colorOf(id)}` : ""}" title="${esc(title)}">${label}</div>`;
  $("layers").innerHTML = `
    <div class="cells ${active ? "" : "preview"}">
      ${cell(coord, "E", "token embedding" + (coord ? " · " + nameOf(coord) : ""))}
      ${owner.map((id, i) => cell(id, i, `layer ${i}` + (id ? " · " + nameOf(id) : ""))).join("")}
      ${cell(coord, "H", "final norm + LM head + sampling" + (coord ? " · " + nameOf(coord) : ""))}
    </div>
    <div class="muted">${active ? "Active plan" : preview.ok ? "Preview of the plan you'd get if you pressed Start now" : esc(preview.reason)}</div>`;

  // --- pipeline ---
  renderPipeline(shown, devices, stats, nameOf, !!active);

  // --- devices ---
  $("devices").innerHTML = devices.map((d) => {
    const a = assigned.get(d.id);
    const isCoord = shown?.coord === d.id;
    const st = d.state || "idle";
    return `<div class="dev ${d.id === selfId ? "me" : ""}" style="--c:${colorOf(d.id)}">
      <div class="dev-top"><span class="dot"></span><b>${esc(d.name)}</b>${d.id === selfId ? '<span class="tag">you</span>' : ""}${isCoord ? '<span class="tag coord">coordinator</span>' : ""}
        <span class="state s-${st}">${esc(st)}</span></div>
      <div class="muted">${ICON[d.cls] || ""} ${esc(d.cls || "")} · ${esc(d.gpu || "")}</div>
      <div class="kv"><span>pledged</span><b>${Number(d.pledgeGB || 0).toFixed(2)} GB</b>
        <span>uses</span><b>${a ? gb(a.bytes) + " GB" : "—"}</b>
        <span>layers</span><b>${a ? (a.hi > a.lo ? `${a.lo}–${a.hi - 1}` : "none") + (isCoord ? " + E/H" : "") : "—"}</b>
        <span>GPU cap</span><b>${d.duty ?? 100}%</b>
        <span>ping</span><b>${d.id === selfId ? "—" : d.rtt != null ? Math.round(d.rtt) + " ms" : "…"}</b>
        <span>last pass</span><b>${d.computeMs != null ? d.computeMs.toFixed(1) + " ms" : "—"}</b></div>
      <div class="usebar"><div style="width:${a ? Math.min(100, (a.bytes / ((d.pledgeGB || 1) * GB)) * 100) : 0}%"></div></div>
      ${st === "loading" ? `<div class="prog"><div style="width:${d.pct || 0}%"></div></div>` : ""}
      <div class="status">${esc(d.status || "")}${st === "loading" ? ` · ${d.pct || 0}%` : ""}</div>
    </div>`;
  }).join("");

  // --- start / status ---
  const p = plan;
  $("start").disabled = !preview.ok;
  $("start").textContent = p && !p.broken ? "Re-plan & reload" : "Start";
  $("run-status").innerHTML = p?.broken ? `<span class="bad">${esc(p.broken)}</span>`
    : ready ? `<span class="ok">Pipeline ready: ${p.chain.length} device${p.chain.length > 1 ? "s" : ""}, ${p.chain.length - 1} network hop${p.chain.length === 2 ? "" : "s"} per token. Ask something below.</span>`
    : p ? "Loading the model slices…" : preview.ok ? "Ready to plan. Press Start to deal out the layers." : "";

  // --- stats ---
  if (stats) {
    const comp = stats.stages.reduce((a, s) => a + s.ms, 0);
    $("stats").innerHTML = `
      <div class="need-nums"><div><div class="k">per token</div><div class="v">${stats.total.toFixed(0)} ms</div></div>
      <div><div class="k">≈ tokens/s</div><div class="v">${(1000 / stats.total).toFixed(1)}</div></div>
      <div><div class="k">network share</div><div class="v">${((stats.network / stats.total) * 100).toFixed(0)}%</div></div></div>
      <div class="timebar">${stats.stages.map((s) => `<div style="width:${(s.ms / stats.total) * 100}%;background:${colorOf(s.id)}" title="${esc(nameOf(s.id))}: ${s.ms.toFixed(1)} ms compute"></div>`).join("")}
        <div class="net" style="width:${(stats.network / stats.total) * 100}%" title="network + serialization ${stats.network.toFixed(1)} ms"></div></div>
      <div class="breakdown">${stats.stages.map((s) => `<span><i style="background:${colorOf(s.id)}"></i>${esc(nameOf(s.id))} ${s.ms.toFixed(1)} ms</span>`).join("")}
        <span><i class="neti"></i>network ${stats.network.toFixed(1)} ms</span></div>`;
  } else $("stats").innerHTML = `<div class="muted">Per-token timings show up here once the model starts generating.</div>`;
}

function renderPipeline(shown, devices, stats, nameOf, active) {
  const el = $("pipeline");
  if (!shown) { el.innerHTML = `<div class="muted">No plan yet.</div>`; return; }
  const chain = shown.chain;
  const n = chain.length;
  const W = 640, H = 150, pad = 70;
  const xs = chain.map((_, k) => (n === 1 ? W / 2 : pad + (k * (W - 2 * pad)) / (n - 1)));
  const y = 62;
  const dev = (id) => devices.find((d) => d.id === id) || {};
  const stageMs = new Map((stats?.stages || []).map((s) => [s.id, s.ms]));
  let svg = `<svg viewBox="0 0 ${W} ${H}" class="${active ? "" : "preview"}">
    <defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="currentColor"/></marker></defs>`;
  for (let k = 0; k < n - 1; k++) {
    const rtt = dev(chain[k + 1].id).rtt ?? dev(chain[k].id).rtt;
    svg += `<line x1="${xs[k] + 34}" y1="${y}" x2="${xs[k + 1] - 36}" y2="${y}" class="edge" marker-end="url(#ar)"/>
      <text x="${(xs[k] + xs[k + 1]) / 2}" y="${y - 10}" class="elabel">${rtt != null ? Math.round(rtt) + " ms RTT" : ""}</text>`;
  }
  if (n > 1) svg += `<path d="M${xs[n - 1]},${y + 34} C${xs[n - 1]},${y + 78} ${xs[0]},${y + 78} ${xs[0]},${y + 36}" class="edge ret" marker-end="url(#ar)"/>
    <text x="${(xs[0] + xs[n - 1]) / 2}" y="${y + 74}" class="elabel">hidden state returns to the coordinator</text>`;
  chain.forEach((c, k) => {
    const d = dev(c.id);
    const ms = stageMs.get(c.id);
    svg += `<g class="node" id="node-${k}" style="--c:${colorOf(c.id)}">
      <circle cx="${xs[k]}" cy="${y}" r="32"/>
      <text x="${xs[k]}" y="${y - 4}" class="nicon">${ICON[d.cls] || "🔌"}</text>
      <text x="${xs[k]}" y="${y + 14}" class="nlay">${c.hi > c.lo ? `L${c.lo}–${c.hi - 1}` : "E/H"}</text>
      <text x="${xs[k]}" y="${y + 48}" class="nname">${esc(nameOf(c.id))}${ms != null ? ` · ${ms.toFixed(0)} ms` : ""}</text></g>`;
  });
  svg += `<circle id="packet" r="6" cx="${xs[0]}" cy="${y}" opacity="0"/></svg>`;
  el.innerHTML = svg;
  el.dataset.xs = JSON.stringify(xs);
}

// animate one token's lap: highlight each stage for a duration proportional to its time
let pulsing = false;
export function pulsePipeline(stats) {
  if (pulsing) return;
  const el = $("pipeline");
  const nodes = [...el.querySelectorAll(".node")];
  if (!nodes.length) return;
  pulsing = true;
  const budget = Math.min(900, Math.max(250, stats.total * 0.8));
  const per = budget / nodes.length;
  nodes.forEach((g, k) => setTimeout(() => { g.classList.add("hot"); setTimeout(() => g.classList.remove("hot"), per); }, k * per));
  setTimeout(() => { pulsing = false; }, budget);
}

// ---------- chat ----------
export function renderChat(chat, canSend) {
  const box = $("chat-log");
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  box.innerHTML = chat.length ? chat.map((m) => `<div class="msg ${m.user ? "user" : m.sys ? "sys" : "bot"}">
      <div class="who">${esc(m.who)}</div><div class="text">${esc(m.text)}${m.live ? '<span class="caret">▍</span>' : ""}</div>
      ${!m.user && !m.sys && m.n ? `<div class="muted">${m.n} tokens · ${m.tps < 1 ? m.tps?.toFixed(2) : m.tps?.toFixed(1)} tok/s${m.prefill ? ` · prompt ${m.prefill.tokens} tok in ${(m.prefill.ms / 1000).toFixed(1)} s` : ""}</div>` : ""}</div>`).join("")
    : `<div class="muted">When every slice is loaded, anyone in the room can ask a question. The coordinator runs the generation and streams the answer to every screen.</div>`;
  if (atBottom) box.scrollTop = box.scrollHeight;
  $("send").disabled = !canSend;
  $("prompt").placeholder = canSend ? "Ask the swarm…" : "Waiting for the pipeline…";
}

// ---------- model cache ----------
export function renderStorage(rep, models, { busy, onClear }) {
  const name = new Map(Object.values(models).map((m) => [m.gguf, m.label]));
  const rows = [...rep.byUrl].sort((a, b) => b[1] - a[1]).map(([url, bytes]) =>
    `<div class="cache-row"><span>${esc(name.get(url) || url.split("/").pop())}</span><b>${gb(bytes)} GB</b></div>`).join("");
  $("storage").innerHTML = `
    ${rows || `<div class="muted">Nothing cached yet. Weights are saved here as they download, so a refresh loads them from disk.</div>`}
    <div class="muted" style="margin-top:8px">${rep.total ? `Cached weights: ${gb(rep.total)} GB. ` : ""}${rep.usage != null ? `Site storage: ${gb(rep.usage)} of ${gb(rep.quota)} GB. ` : ""}${rep.persisted ? "Protected from automatic eviction." : rep.persisted === false ? "The browser may evict this cache when space runs low." : ""}</div>
    <div class="row" style="margin-top:10px"><button id="clear-cache" class="danger" ${busy || !rep.total ? "disabled" : ""}>Clear cache</button></div>
    ${busy ? `<div class="hint" style="margin-top:6px">Wait for the current load to finish before clearing.</div>` : ""}`;
  const btn = $("clear-cache");
  btn.onclick = () => {
    if (!btn.classList.contains("armed")) {
      btn.classList.add("armed"); btn.textContent = `Delete ${gb(rep.total)} GB? Click again`;
      setTimeout(() => { if (btn.isConnected) { btn.classList.remove("armed"); btn.textContent = "Clear cache"; } }, 4000);
      return;
    }
    btn.disabled = true; btn.textContent = "Clearing…";
    onClear();
  };
}
