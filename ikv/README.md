# `ikv` — Pre-Processed KV Cartridges & Zero-RoPE Stitching for Linux/ROCm

A C++ prototype implementing Eris' **Innovation 1** ([eriskii.net/research/inkling-ikv](https://eriskii.net/research/inkling-ikv)) directly on top of `llama.cpp-rocm/libllama.so` (`b12827-mix-034de92`) for **Inkling 2 Mini** on AMD RX 6750 XT (`ROCm0`, with automatic `Vulkan0` fallback).

## How It Works

Inkling 2 Mini has **no RoPE** on its 8 global full-attention layers, while its other 40 layers are 1,024-token sliding windows (`kv_swa`) plus a 1-cell short-conv state (`mem_recr`). `ikv` parses and manipulates `llama_state_seq_get_data` binary blobs directly:

1. **Offline 8-token BOS-strip (`compile`):** Prepends an 8-token throwaway BOS prefix, prefills the file on `ROCm0`, strips those 8 tokens from `kv_base`, `kv_swa`, and `mem_recr` (avoiding bogus mid-context attention sinks), and saves an `IKV1` cartridge.
2. **Zero-RoPE stitching (`bench` / `query`):** Concatenates one or more `.ikv` cartridges behind a live chat prefix by shifting `pos` offsets in `kv_base` and `kv_swa` and loading via `llama_state_seq_set_data` — **zero prefill recomputation**.
3. **EOF & Hybrid Mid-File Slicing (`--slice A:B`):**
   - **EOF tails (`A:EOF`):** Slices `kv_base`, `kv_swa`, and `mem_recr` directly with zero file prefill.
   - **Mid-file slices (`A:B`):** Stitches `[A .. B-1024)` from `kv_base` and prefills only the trailing 1,024 tokens to rebuild exact SWA + conv states.

## Build & Usage

```bash
cd ikv
make

# 1. Verify exact binary state parsing & lossless round-trip
./ikv probe

# 2. Compile a source file into an .ikv cartridge
./ikv compile /path/to/file.py cache/file.ikv

# 3. Query one or more pre-compiled cartridges
./ikv query cache/file.ikv --prompt "Summarize this file."

# 4. Benchmark raw prefill vs Zero-RoPE .ikv stitch (TTFT + KL divergence)
./ikv bench file1.py file2.hpp --question "How do these two files interact?"
./ikv bench file1.py --slice 350:554 --question "Summarize this tail slice."
```

## Observed Benchmark Results (`ROCm0`, RX 6750 XT)

- **`./ikv probe`:** Byte-for-byte exact reserialization, **`KL = 0.00000000`**, top-1 match `YES`.
- **Single-file (`bluesky_bot.py`, 6,293 file tokens):**
  - Raw prefill TTFT: `33,891 ms` → `.ikv` stitch TTFT: **`1,318 ms` (25.71× speedup)**
  - Next-token KL: **`0.000064`** (top-1 match: `YES`)
- **Multi-file stitch (`bluesky_bot.py` + `ikv_state.hpp`, 13,727 file tokens):**
  - Raw prefill TTFT: `103,800 ms` → `.ikv` stitch TTFT: **`1,742 ms` (59.59× speedup)**
  - Next-token KL: **`0.000564`** (top-1 match: `YES`)
- **EOF tail slice (`bluesky_bot.py` lines `350:554`, 2,351 file tokens):**
  - Raw prefill TTFT: `10,126 ms` → `.ikv` stitch TTFT: **`790 ms` (12.82× speedup)**
  - Next-token KL: **`0.000225`** (top-1 match: `YES`)
