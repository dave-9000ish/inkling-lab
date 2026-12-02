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

# 5. Linear-time chunked compile + Q4_0 KV + full-GPU offload (for large docs/books)
./ikv --model ../models/Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf \
      --ncmoe 0 --kv-type q4_0 --ctx 12288 --chunk-tokens 8192 \
      compile book.txt cache/book_q4.ikv

# 6. Multi-cartridge Zero-RoPE query
./ikv --model ../models/Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf \
      --ncmoe 8 --kv-type q4_0 --ctx 409600 \
      query cache/book1.ikv cache/book2.ikv cache/book3.ikv \
      --no-think --max-tokens 450 --prompt "Synthesize key themes across all three books."
```

## CLI Options

- `--ncmoe N` *(default `8`)*: Number of MoE layers to keep on CPU (`0` = 100% GPU).
- `--kv-type q8_0|q4_0|f16` *(default `q8_0`)*: KV cache quantization (`q4_0` halves global KV size to `~9.4 KiB/tok`).
- `--chunk-tokens N` *(default `0`)*: Split long inputs into `N`-token chunks with 8-token BOS sink stripping and stitch them into one `.ikv` cartridge in linear time (`~211 tok/s` flat vs quadratic slowdown).
- `bench`: `--save-cartridge PATH`, `--skip-raw`, `--slice A:B`, `--question STR`.
- `query`: `--no-think`, `--system STR`, `--max-tokens N`, `--prompt STR`.
- *(Note: `include/llama.h` includes the `moe_cache_threshold` field to match Unsloth `b12827` `libllama.so` ABI so `swa_full = false` takes effect, avoiding 6× SWA KV allocation.)*

## Observed Benchmark Results (`ROCm0`, RX 6750 XT)

### Code Cartridges (`UD-Q3_K_XL`, `q8_0` KV)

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

### Full-Book Scaling & 403k-Token Mega-Stitch (`FF1024-Healed-imatrix-Q2_K`, `q4_0` KV)

- **Scaling ladder (book slices):**
  - `13,615 tok` (single-shot): `96,958.7 ms` raw → **`344.8 ms`** `.ikv` stitch (**281.23× speedup**, `KL = 0.000001`, top-1 `YES`)
  - `13,615 tok` (`--chunk-tokens 8192`): `72,190.7 ms` raw → **`318.9 ms`** `.ikv` stitch (**226.40× speedup**, `KL = 0.000000`, top-1 `YES`)
  - `27,028 tok` (single-shot): `240,470.9 ms` raw → **`463.5 ms`** `.ikv` stitch (**518.76× speedup**, `KL = 0.000011`, top-1 `YES`)
  - `53,652 tok` (single-shot): `889,799.7 ms` compile → **`845.0 ms`** `.ikv` stitch (**~1,039× speedup**)
- **Three full ebooks compiled (`--chunk-tokens 8192 --ncmoe 0`):**
  - *The Nature of Technology* (`109,652 tok`): `516.7 s` (`212.2 tok/s`), `1,014.10 MiB` (`9.47 KiB/tok`)
  - *The Scaling Era* (`139,748 tok`): `665.7 s` (`209.9 tok/s`), `1,279.08 MiB` (`9.37 KiB/tok`)
  - *The Art of Doing Science and Engineering* (`153,656 tok`): `728.1 s` (`211.0 tok/s`), `1,401.53 MiB` (`9.34 KiB/tok`)
- **Cold-load queries & multi-book Zero-RoPE stitches:**
  - Single books (`109.7k`–`153.7k tok`, `--ncmoe 0`): **`3.35 s – 4.63 s`** total TTFT (`10.87 – 11.45 GiB` VRAM)
  - 2-book stitch (`249,465 tok`, `--ncmoe 0`): **`8.29 s`** TTFT (`12,136.4 MiB` peak VRAM — 100% GPU ceiling on 12 GB)
  - 3-book mega-stitch (`403,142 tok`, `--ctx 409600 --ncmoe 8`): **`28.15 s`** TTFT (`7.44 s` load + `5.16 s` stitch + `1.16 s` upload + `13.72 s` query decode, `11,902.5 MiB` peak VRAM)
