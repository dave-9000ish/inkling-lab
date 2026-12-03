# `erisinky` + `inkling-ikv` ROCm/HIP Benchmarks on AMD RX 6750 XT (`gfx1031`)

Real-hardware test report for [`jakemannix/erisinky`](https://github.com/jakemannix/erisinky) (`opt/cuda-kernels`, PR #7) and [`jakemannix/inkling-ikv`](https://github.com/jakemannix/inkling-ikv) (`cuda-port`, PR #1) on a consumer **12 GB AMD Radeon RX 6750 XT (`gfx1031`, RDNA2)** eGPU, plus a comparison against `llama.cpp` ROCm on Jake's compressed models.

- **Hardware:** AMD Radeon RX 6750 XT (12.0 GiB VRAM, `gfx1031`) + AMD Ryzen 9 PRO 8945HS (29 GiB RAM)
- **ROCm/HIP runtime:** User-space `rocm-sdk-core` (`7.13.0a20260421`, `gfx103X-dgpu` wheel: `libamdhip64.so.7` + `libhiprtc.so.7`)
- **Models tested:**
  - `Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf` (`7.74 GiB`, 128 experts, `FF=1024`)
  - `Inkling-2-Mini-96E-FF1024-Healed-imatrix-Q3_K.gguf` (`7.62 GiB`, 96 experts, `FF=1024`)

---

## 1. Key Findings on Real RDNA2 Hardware (Baseline vs. Patched)

Running `opt/cuda-kernels` unmodified on `gfx1031` hit two major RDNA2 issues that don't show up in emulation or on NVIDIA CUDA:

1. **`hipMallocManaged` trapped in host RAM over PCIe (non-XNACK RDNA2):**
   - On `gfx1031`, `hipDeviceAttributeConcurrentManagedAccess == 0`. Without explicit placement hints, `BufKind::Shared` (`hipMallocManaged`) stayed in host RAM over PCIe (`6.7 GB/s`), causing `gpu-selftest` `atomics` to fail (`got 00000000`), `bench-mm` to run at `0.01 TFLOPS`, and `run --slow` decode to crawl at `3.2 tok/s`.
   - **Fix ([erisinky-rocm-fixes.patch](erisinky-rocm-fixes.patch)):** Call `hipMemAdvise(..., hipMemAdviseSetPreferredLocation, ordinal)` + `hipMemAdviseSetCoarseGrain` + `hipMemPrefetchAsync` on `BufKind::Shared` in `cudalike.rs`.
2. **`lazy` (`INK_ONE` + `INK_XALL`) and `hipEvent` disabled on HIP:**
   - Enabling `lazy` (per-kernel `hiprtc` compilation + `INK_XALL` when 100% of experts fit) and `hipEventCreateWithFlags` / `hipEventRecord` / `hipEventSynchronize` (also fixing the `code.push(0)` PTX NUL-terminator guard so ELF HSACO binaries aren't padded) lifted decode from `3.21 tok/s` to **`24.04 tok/s`**.

| Microbenchmark / Check | Unmodified `opt/cuda-kernels` | Patched (`erisinky-rocm-fixes.patch`) | Speedup / Status |
|---|---:|---:|---|
| `inkling gpu-selftest` | 13/14 (`FAIL atomics`) | **14/14 (`all tests passed`)** | Fixed |
| `inkling bench-mm` (1024×2048×2304) | 1,437.07 ms (`0.01 TFLOPS`) | **21.96 ms (`0.44 TFLOPS`)** | **65.4×** |
| `inkling bench-dot` (`bd_base`) | 2,456.03 us (`5 GB/s`) | **69.54 us (`178 GB/s`)** | **35.3×** |
| `inkling bench-dot` (`bd_nomath`) | 176.06 us (`70 GB/s`) | **35.46 us (`349–352 GB/s`)** | **5.0×** |
| `run --slow` decode (`Q2_K`, short) | 3.21 tok/s | **24.04 tok/s** (`bench`) | **7.5×** |

---

## 2. `erisinky` Core Benchmarks (Patched, RX 6750 XT)

| Test | Model | Prompt Speed | Decode Speed | Notes |
|---|---|---:|---:|---|
| `check-tokens --ref ref/haiku.ff1024-healed-q2k` | `FF1024-Healed-Q2_K` | — | — | **39/39 argmax agreement** vs `llama.cpp` (`logit bits hash 999347e8caf9df2f`, `0` faults) |
| `run --slow` (`temp=1.0`, 128 tok, cold JIT) | `FF1024-Healed-Q2_K` | 25.5 tok/s | **18.13 tok/s** | `3072/3072` experts (`100%`), `0` faults |
| `run --slow` (`ref/long_prompt.txt`, 2,394 tok) | `FF1024-Healed-Q2_K` | **32.0 tok/s** | **14.42 tok/s** | `K/V cache 240 MiB` |
| `bench --slow` (`INK_GPU_PROF=1`, 16p/32g) | `FF1024-Healed-Q2_K` | 21.9 tok/s | **24.04 tok/s** | Prefill: `62.8%` `k_moe_sg4`, `26.4%` `k_gemm_sg4` (scalar GEMM loop; no WMMA/MFMA on HIP yet) |
| `run --fast` (DSpark + `--turbo ws3p`, 128 tok) | `FF1024-Healed-Q2_K` | 9.9 tok/s | 7.13 tok/s | `E[L]=1.05`, `acc 66.7%` (same behavior as NVIDIA: `--slow` beats `--fast` outside Metal) |
| `run --slow` (`ref/long_prompt.txt`, 2,394 tok) | `96E-FF1024-Healed-Q3_K` | **31.1 tok/s** | **13.65 tok/s** | `2304/2304` experts (`100%`), `0` faults |
| `bench --slow` (warm, 16p/32g) | `96E-FF1024-Healed-imatrix-Q3_K` | **22.7 tok/s** | **26.02 tok/s** | Fits cleanly in `6.54 GiB` expert pool |

---

## 3. `inkling-ikv` PR #1 (`read --sparse` + `WHT-KV4`) on RX 6750 XT

- **`inkling-ikv check -n 32 -c 8192` (`FF1024-Healed-Q2_K`):**
  - `[PART 0]` 1-file FP16 roundtrip (`836 tok`, `162.4 MiB`): **`mean KL = 0.000000 | worst KL = 0.000000 | max |dlogit| = 0.00e0 | argmax 16/16 | bit-exact 16/16 [PASS]`**
  - `[PART 1 & 2]` 3-file stitch (`5,943 tok`): Ground truth `209,125.8 ms` (`32/32`) vs `K3V2 seam=16` **`7,633.8 ms` (`27.39×`, `32/32` argmax, `mean KL 0.01694`)** and `K3V2 Prefix-Cond seam=0` **`4,798.1 ms` (`43.59×`, `31/32` argmax, `mean KL 0.00514`)**.
- **`pack --kv-bits 4` (`WHT-KV4`):**
  - `README.md` (`2,395 tok`): `73.8 s` (`32 tok/s`) → `63.12 MiB` (`3.78×` smaller)
  - `ikv.cpp` (`10,711 tok`): `410.9 s` (`26 tok/s`) → `131.32 MiB` (`3.80×` smaller)
  - `arthur_16k.txt` (`13,432 tok`): `547.6 s` (`25 tok/s`) → `153.36 MiB` (`3.80×` smaller)
- **`read --sparse` (GPU-direct `WHT-KV4` mount, warm kernel cache):**

| Pool (`-c`) | Cartridges & Tokens | Experts Resident | Mount Time | Total TTFT | Decode |
|---:|---|---:|---:|---:|---:|
| `65536` | 2 cartridges (`15,827 tok`) | `3072/3072` (`100%`) | **176.3 ms** (`89,773 tok/s`) | **1,214.1 ms** | **17.3 tok/s** |
| `65536` | 2 cartridges, CPU decode (`INK_IKV_GPU_DECODE=0`) | `3072/3072` (`100%`) | 603.6 ms (`26,221 tok/s`) | 1,641.0 ms | 17.3 tok/s |
| `131072` | 3 cartridges (`26,538 tok`) | `3072/3072` (`100%`) | **756.1 ms** (`35,100 tok/s`) | **2,016.3 ms** | **16.8 tok/s** |
| `262144` | 3 cartridges (`26,538 tok`) | `3072/3072` (`100%`) | **243.4 ms** (`109,010 tok/s`) | **1,780.4 ms** | **16.9 tok/s** |

### Open Issue Observed on ROCm (`INK_IKV_POOL_HASH=1`)
Running `INK_IKV_POOL_HASH=1` on the 2-cartridge `15,827`-token mount showed **different `packed K/V`, `scales`, and `sliding window` hashes** between GPU-direct (`51b68e61a38ec123`) and CPU decode (`11ba0518928bea26`), while `conv state` matched (`8c63826f1aaef25c`). Answers remained coherent, so this may be either an FP16 rounding difference in `append_ikv4_pages` / `mount_swa_slice_gpu` or uninitialized trailing pool bytes, and is worth checking on AMD.

---

## 4. Model Comparison on `llama.cpp` ROCm (`llama-bench`, RX 6750 XT, `ncmoe=0`)

| Model | GGUF Size | `pp256` | `pp2048` | `tg64` | `tg128` |
|---|---:|---:|---:|---:|---:|
| `Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf` (128E) | 7.74 GiB | 537.0 tok/s | 291.14 tok/s | 56.3 tok/s | — |
| `Inkling-2-Mini-96E-FF1024-Healed-imatrix-Q3_K.gguf` (96E) | 7.62 GiB | **651.20 tok/s** | **416.13 tok/s** | 52.58 tok/s | 53.08 tok/s |
