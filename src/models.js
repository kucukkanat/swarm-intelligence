// Model catalogue. Byte counts were measured from each GGUF header with
// engine/gguf.js (GPU bytes after the engine repacks: Q4_0/Q8_0 stay as is,
// K-quants are requantized to Q8, 1-D tensors become f32).

const HF = "https://huggingface.co";

export const MAX_SEQ = 1024;   // context window per room (prompt + answer)
export const MAX_NEW = 256;    // longest answer

export const MODELS = {
  "qwen3-4b-q4": {
    label: "Qwen3 4B · Q4_0",
    note: "2.2 GB download. Too big for one iPhone tab, so it needs a second device.",
    gguf: `${HF}/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_0.gguf`,
    cfg: `${HF}/Qwen/Qwen3-4B/resolve/main/config.json`,
    tok: `${HF}/Qwen/Qwen3-4B/resolve/main/tokenizer.json`,
    layers: 36, dim: 2560, kvDim: 1024, vocab: 151936,
    // layers 0-3 keep a Q4_1 ffn_down that is requantized to Q8 (a bit larger)
    layerBytes: (i) => (i < 4 ? 69243904 : 56792064),
    embedBytes: 413265920,   // GPU bytes (Q6_K requantized to Q8); the planner adds a CPU copy of the same size
  },
  "qwen3-1.7b-q8": {
    label: "Qwen3 1.7B · Q8_0",
    note: "1.8 GB download. Also over the iPhone tab limit, and faster than the 4B.",
    gguf: `${HF}/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q8_0.gguf`,
    cfg: `${HF}/Qwen/Qwen3-1.7B/resolve/main/config.json`,
    tok: `${HF}/Qwen/Qwen3-1.7B/resolve/main/tokenizer.json`,
    layers: 28, dim: 2048, kvDim: 1024, vocab: 151936,
    layerBytes: () => 53494784,
    embedBytes: 330612736,
  },
  "qwen3-0.6b-q8": {
    label: "Qwen3 0.6B · Q8_0 (sanity check)",
    note: "0.6 GB download. Fits on a single device, so use it to check that each device works.",
    gguf: `${HF}/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf`,
    cfg: `${HF}/Qwen/Qwen3-0.6B/resolve/main/config.json`,
    tok: `${HF}/Qwen/Qwen3-0.6B/resolve/main/tokenizer.json`,
    layers: 28, dim: 1024, kvDim: 1024, vocab: 151936,
    layerBytes: () => 16720896,
    embedBytes: 165306368,
  },
};

export const DEFAULT_MODEL = "qwen3-4b-q4";
