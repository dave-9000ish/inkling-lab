# Inkling 2 Mini (Local ROCm + Vulkan Setup)

Local setup for Thinking Machines Lab's **Inkling 2 Mini** (26.4B MoE / 5.4B effective active looped transformer, multimodal text + vision) using Unsloth's optimized `llama.cpp` builds on an **AMD Radeon RX 6750 XT** (12 GB VRAM, `gfx1031`) + **AMD Ryzen 9 PRO 8945HS** (29 GiB RAM).

## What's Installed

- **ROCm runtime (`llama.cpp-rocm/`):** Unsloth `b12827-mix-034de92` (`1.1.0-dev`, build `12827`) Linux x64 ROCm `gfx103X` build (bundles ROCm/HIP/rocBLAS with native `gfx1031` support — no system ROCm install required)
- **Vulkan runtime (`llama.cpp/`):** Unsloth `b12827-mix-034de92` Linux x64 Vulkan build (automatic fallback when `/dev/kfd` is not accessible)
- **Model:** `models/Inkling-2-Mini-UD-Q3_K_XL.gguf` (`13,631,779,296` bytes / ~13.6 GB, Unsloth Dynamic 3-bit, 96.3% top-1 agreement)
- **Vision projector:** `models/mmproj-F16.gguf` (`639,348,160` bytes / ~639 MB)
- **DSpark speculative drafter:** `models/dspark-Inkling-2-Mini-Q8_0.gguf` (`503,889,952` bytes / ~504 MB)

## Enabling ROCm (`/dev/kfd`)

`start-server.sh` and `chat.sh` automatically use **ROCm** whenever `/dev/kfd` is readable and writable by your user (otherwise they fall back to **Vulkan**).

To enable ROCm permanently (recommended):
```bash
sudo usermod -aG render $USER
```
Then **log out and log back in** for the group change to take effect.

To enable ROCm immediately without logging out (resets on reboot):
```bash
sudo setfacl -m u:$USER:rw /dev/kfd
```

Verify ROCm sees your RX 6750 XT:
```bash
LD_LIBRARY_PATH=./llama.cpp-rocm ./llama.cpp-rocm/llama-server --list-devices
```

You can also force a backend anytime with `INKLING_BACKEND=rocm ./start-server.sh` or `INKLING_BACKEND=vulkan ./start-server.sh`.

## Quick Start

### Web UI & OpenAI-Compatible API Server

```bash
./start-server.sh
```

- **Web Chat UI (with image upload):** http://127.0.0.1:8088
- **OpenAI-compatible API:** `http://127.0.0.1:8088/v1/chat/completions`
- *(Port `8088` is the default because port `8080` was already in use on this machine; pass `--port <PORT>` to override.)*

### Interactive Terminal Chat

```bash
./chat.sh
```

## API Usage Example

```bash
curl -s http://127.0.0.1:8088/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Mini",
    "messages": [{"role": "user", "content": "Explain why Zero-RoPE helps KV cache reuse."}],
    "temperature": 1.0,
    "top_p": 1.0
  }'
```

- **Avoid greedy decoding (`temperature: 0`):** Both Unsloth and [eriskii.net/research/inkling-ikv](https://eriskii.net/research/inkling-ikv) found that `temperature = 0` causes repetitive tool/read loops and lower quality. Keep the defaults (`--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0`).

## Observed Benchmark Results (ROCm vs. Vulkan)

Tested on `AMD Radeon RX 6750 XT` (12 GB VRAM, `gfx1031`) with `--fit off --n-gpu-layers 99 --ctx-size 32768 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0`:

| Backend & Config | Prompt (`pp256`) | Decode (`tg64` / server) | Notes |
|---|---|---|---|
| **ROCm0 `96E-FF1024-Healed-Q3_K` (`-ncmoe 0`, `llama-bench`)** | **651.2 tok/s** | **53.1 tok/s** | 7.62 GiB, 96 experts (`pp2048`: `416.1 tok/s`) |
| **ROCm0 `FF1024-Healed-Q2_K` (`-ncmoe 0`, `llama-bench`)** | **537.0 tok/s** | **56.3 tok/s** | 100% in 12 GB VRAM (`start-inkling-compressed.sh`) |
| **ROCm0 `FF1024-Healed-Q2_K` + DSpark (`-ncmoe 0`, server)** | — | **66.8 – 83.3 tok/s** | `69.2 tok/s` JSON, `83.3 tok/s` code (`11,747 / 12,272 MB` VRAM) |
| **ROCm0 (`-ncmoe 4`, `llama-bench`)** | **359.2 tok/s** | **38.3 tok/s** | `UD-Q3_K_XL` fastest raw bench |
| **ROCm0 (`-ncmoe 6`, `llama-bench`)** | **309.8 tok/s** | **34.7 tok/s** | `UD-Q3_K_XL` |
| **ROCm0 (`-ncmoe 8`, `llama-bench`)** | 237.0 tok/s | 28.7 tok/s | `UD-Q3_K_XL` default for `start-server.sh` / `chat.sh` |
| **ROCm0 + DSpark (`-ncmoe 8`, server)** | — | **22.9 – 36.1 tok/s** | `UD-Q3_K_XL` + `--no-mmproj-offload` |
| **Vulkan0 + DSpark (`-ncmoe 8`, server)** | — | 8.44 tok/s | Fallback when `/dev/kfd` unavailable |
| **Vulkan0 (`-ncmoe 8`, `llama-bench`)** | 47.7 tok/s | 8.04 tok/s | Baseline |

*(Note: `--no-mmproj-offload` is enabled automatically on ROCm because `mmproj-F16.gguf` GPU offloading hits a `ggml_backend_buffer_set_usage` abort on `b12827` ROCm; keeping the vision encoder on CPU leaves vision working with zero impact on text speed.)*

## Tuning Tips

- **Idle memory:** To free VRAM/RAM automatically when idle, pass `--sleep-idle-seconds 300` to `./start-server.sh`.
- **Adjusting GPU/CPU MoE split (`--n-cpu-moe`):** Pass `--n-cpu-moe 12` or `14` if you have heavy GPU apps open, or try `--n-cpu-moe 4`–`6` if your desktop VRAM usage is minimal.
- **Longer context (64k–128k):** Only 8 of Inkling 2 Mini's 48 effective layers are global full-attention (the other 40 are 1,024-token sliding windows), so KV growth is modest. Push context further with 4-bit KV cache:
  ```bash
  ./start-server.sh --ctx-size 65536 --cache-type-k q4_0 --cache-type-v q4_0
  ```
- **Zero-RoPE KV reuse (text-only mode):** `llama-server` disables `--cache-reuse` when `--mmproj` is loaded. For text-only coding/document work with KV-shift prefix reuse + disk-persisted slot caches:
  ```bash
  mkdir -p kv-cache
  ./start-server.sh --no-mmproj --cache-reuse 256 --slot-save-path ./kv-cache
  ```

## Fast Non-Thinking Companion: Qwen3.5-9B (`start-qwen35-9b.sh`)

For lightweight bot/automation tasks (structured JSON extraction, shopping list parsing, Bluesky alt text/OCR) where low latency matters more than deep reasoning, `models/qwen3.5-9b/` holds `Qwen3.5-9B-UD-Q4_K_XL.gguf` (5.97 GB) + `mmproj-F16.gguf` (0.92 GB):

```bash
./start-qwen35-9b.sh
```

- **Port:** `8089` (`http://127.0.0.1:8089`)
- **Observed on `ROCm0` (`--n-gpu-layers 99 --no-mmproj-offload`, `enable_thinking: false`):**
  - **VRAM (`card1`):** `7,344 / 12,272 MB` (~5 GB headroom)
  - **Decode speed:** `53–57 tok/s`
  - **End-to-end latency:** `~1.65s` for structured JSON, `~4.05s` for Bluesky Vision + OCR

## `.ikv` Pre-Processed KV Cartridges (`ikv/`)

A Linux/ROCm prototype of Eris' Zero-RoPE `.ikv` file-cartridge compiler & stitcher is in [ikv/](ikv/README.md), achieving **25.7×–59.6×** faster TTFT on file reads with `< 0.0006` KL divergence (and up to **403k tokens** stitched across 3 full books).

Real-hardware ROCm/HIP benchmarks and RDNA2 fixes for Jake's Rust engine (`erisinky` + `inkling-ikv` PR #1) are documented in [docs/rocm-erisinky-benchmarks.md](docs/rocm-erisinky-benchmarks.md) and [docs/erisinky-rocm-fixes.patch](docs/erisinky-rocm-fixes.patch).

## Jev-Compatible Decision Classifier (`jev/` + `start-clef-flash.sh`)

Local multimodal **System 1** classifier powered by `Clef-Flash-Q4_K_M.gguf` via `/v1/systemone` on port `8091` (`8,879 / 12,272 MB` VRAM). See [jev/README.md](jev/README.md) — **12/12 (100%)** on Signal routing (`757 ms` median) and **6/6 (100%)** on Bluesky feed triage (`614 ms` median).
