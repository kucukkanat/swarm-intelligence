# Swarm Intelligence

A proof of concept that runs one LLM across several devices' browser tabs. Every device pledges
some memory and gets a contiguous slice of the transformer layers. The hidden state then
travels device to device over WebRTC.

**Live:** https://kucukkanat.com/swarm-intelligence/

The target is a model that fits in a laptop browser but not in one iOS Safari tab. iOS kills a
tab at about 1.5 GB, and **Qwen3 4B Q4_0 needs about 3.1 GB** (2.0 GB of layers, 0.3 GB of KV
cache, and 0.8 GB for the embedding and LM head). So an iPhone alone can't run it, but an
iPhone plus a laptop can.

## Try it

1. Open the live URL on the laptop. It creates a room (`#room=xxxxxx`).
2. Press **QR** and scan it with the iPhone camera, or send the iPhone the **Copy link** URL.
   Both devices must be in the same room.
3. On each device, set **Memory I share**. iPhone: 1.0–1.25 GB. Laptop: 2–3 GB forces a real
   split; 4 GB or more lets the laptop take most of the layers.
4. Check the **Resources** panel. It shows what the model needs against what the room has
   pooled, which device would hold which layers, and whether any single device could run the
   model alone.
5. Press **Start**. Each device streams only its own layers from Hugging Face, and progress
   bars show on every screen.
6. When the pipeline shows *ready*, ask a question from either device. The pipeline panel
   animates each token's trip round the devices and shows per-device compute time against
   network time.

Use **Qwen3 0.6B (sanity check)** first: it fits on one device, so it's a fast way to check
that WebGPU works on each one. Add `?greedy` to the URL for deterministic output. A split run
then has to match a single-device run token for token.

## Model cache

Each device keeps the tensors it loaded in the browser's Cache API, saved while they stream
to the GPU. A refresh or a new plan with the same layers loads from disk, so nothing is
downloaded again. Tensors above 32 MB (the embedding table) are stored in 32 MB pieces.
The app asks the browser to keep the cache from being evicted automatically. **Model cache on
this device** shows what's stored per model and has a **Clear cache** button, which asks you
to confirm with a second click.

## How it works

```
 coordinator (laptop)                         iPhone
 tokenize → embed → layers 0..k ──hidden──►  layers k+1..N ──┐
 sample ◄─ LM head ◄─ final norm ◄────────────── hidden ──────┘
```

- **Planner** (`src/plan.js`): the device with the largest pledge whose GPU allows one buffer
  as big as the embedding table becomes the coordinator. Phones cap buffers at 256 MB, so the
  coordinator is the laptop. Layers are dealt out in proportion to each pledge ("spread") or
  to the biggest devices first ("fewest devices", which means fewer network hops). 8% of each
  pledge is kept free.
- **Engine** (`engine/`): a WebGPU/WGSL engine for dense Qwen3 that can load a layer range.
  It is vendored from [SwarmLLM](https://github.com/Nehanth/swarmllm) (MIT,
  `engine/LICENSE-swarmllm`, snapshot `a0a09aa`). Tensors stream from Hugging Face with HTTP
  range requests straight into GPU buffers, so a phone never holds a tensor-sized copy in
  memory.
- **Network** (`src/app.js`): [Trystero](https://github.com/dmotz/trystero) 0.27 uses Nostr
  relays only for signaling; the data then goes peer to peer. Activations are sent as f32
  (10 KB per token for the 4B model). The prompt is processed 4 tokens per pass round the
  chain.
- **Resource controls:** each owner sets a memory pledge (a hard limit in planning) and a GPU
  busy-time cap. Below 100%, the device sleeps after every pass so its GPU stays under that
  share of the time.

## Known limits (PoC)

- Batch size 1 and no speculative decoding. Every token pays one full trip round the chain, so
  the split is slower than one big device, and the dashboard shows by how much.
- Sending to a device that has left times out after 60 s. Press **Start** again to re-plan.
- Browsers don't reveal GPU memory, so a pledge set too high can still crash a tab. iOS Safari
  also reloads tabs under memory pressure without warning.
- Keep the iPhone screen on and Safari in the foreground. The app asks for a screen wake lock.

## Develop

No build step: static ES modules.

```sh
bunx serve .            # or: python3 -m http.server 8000
node tests/plan.test.mjs
```

WebGPU needs a secure context, so serve over `localhost` or HTTPS when testing from a phone.
