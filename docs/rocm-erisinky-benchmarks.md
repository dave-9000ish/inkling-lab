# `erisinky` + `inkling-ikv` ROCm/HIP Benchmarks on AMD RX 6750 XT (`gfx1031`)

Real-hardware test report for [`jakemannix/erisinky`](https://github.com/jakemannix/erisinky) (`opt/cuda-kernels`) and [`jakemannix/inkling-ikv`](https://github.com/jakemannix/inkling-ikv) (`cuda-port`, PR #1) on a consumer **12 GB AMD Radeon RX 6750 XT (`gfx1031`, RDNA2)** eGPU, plus a comparison against `llama.cpp` ROCm on Jake's compressed models.

- **Hardware:** AMD Radeon RX 6750 XT (12.0 GiB VRAM, `gfx1031`) + AMD Ryzen 9 PRO 8945HS (29 GiB RAM)
- **ROCm/HIP runtime:** User-space `rocm-sdk-core` (`7.13.0a20260421`, `gfx103X-dgpu` wheel: `libamdhip64.so.7` + `libhiprtc.so.7`)
- **Models tested:**
  - `Inkling-2-Mini-FF1024-Healed-imatrix-Q2_K.gguf` (`7.74 GiB`, 128 experts, `FF=1024`)
  - `Inkling-2-Mini-96E-FF1024-Healed-imatrix-Q3_K.gguf` (`7.62 GiB`, 96 experts, `FF=1024`)

---

## 1. Optimization Progression (Unmodified → PR #8 → Round 2)

| Metric / Benchmark | Unmodified `opt/cuda-kernels` | Round 1 ([PR #8](https://github.com/jakemannix/erisinky/pull/8)) | Round 2 (`rocm/vram-shared-and-gemm`) | `llama.cpp` ROCm (`ncmoe=0`) |
|---|---:|---:|---:|---:|
| `inkling gpu-selftest` | 13/14 (`FAIL atomics`) | **14/14 PASS** | **14/14 PASS** | — |
| `check-tokens` (`FF1024-Q2_K`) | — | 39/39 (`999347e8caf9df2f`) | **39/39 (`747.2 ms`, `999347e8caf9df2f`)** | reference |
| `bench-mm` (1024×2048×2304) | 1,437.07 ms (`0.01 TFLOPS`) | 21.96 ms (`0.44 TFLOPS`) | **2.69 ms (`3.59 TFLOPS`, 0 spills)** | — |
| `bench-launch` (`12.6 / 100.7 / 402.7 MB`) | — | `1,886 / 15,064 / 60,344 us` | **`50.7 / 337.6 / 1,469.4 us`** (~274 GB/s) | — |
| `FF1024-Q2_K` prefill (`2,394 tok`) | — | 32.0 tok/s | **259.2 tok/s** | 291.1 tok/s (`pp2048`) |
| `FF1024-Q2_K` decode (`run --slow` / `bench --slow`) | 3.21 tok/s | 14.42 / 24.04 tok/s | **78.35 / 89.56 tok/s** | 56.3 tok/s (`tg64`) |
| `96E-Q3_K` prefill (`2,394 tok`) | — | 31.1 tok/s | **253.7 tok/s** | 416.1 tok/s (`pp2048`) |
| `96E-Q3_K` decode (`run --slow` / `bench --slow`) | — | 13.65 / 26.02 tok/s | **59.75 / 65.93 tok/s** | 53.1 tok/s (`tg128`) |

### What Changed in Round 1 (PR #8) vs. Round 2 (`erisinky-rocm-fixes.patch`)

**Round 1 (`daeb6dd`, PR #8):**
1. **`hipMemAdvise` + `hipMemPrefetchAsync`** on `BufKind::Shared` (`hipMallocManaged`).
2. **Lazy per-kernel compilation (`INK_ONE` + `INK_XALL`) & `hipEvent` marks** on HIP, plus guarding CUDA-only PTX NUL-termination (`code.push(0)`) so ELF HSACO objects aren't padded.

**Round 2 (`3b4ef2c`, `rocm/vram-shared-and-gemm`):**
1. **True GDDR6 VRAM (`hipMalloc`) + lazy host shadow for `BufKind::Shared`:** On non-XNACK RDNA2 (`hipDeviceAttributeConcurrentManagedAccess == 0`), `/sys/class/drm/card1/device/mem_info_vram_used` showed `hipMallocManaged` + prefetch still placed `0 MiB` in VRAM. Allocating `BufKind::Shared` with `hipMalloc` + a lazy host shadow when `!self.managed` puts all buffers in 384 GB/s GDDR6 (`0` `.contents()` calls during prefill/decode), lifting `bench-launch` ~40–45× and decode from `24.04 → 78–89 tok/s`.
2. **Packed FP16 + `__builtin_amdgcn_fdot2` + zero-spill prefill GEMM & 128-bit vector loads (`src/gpu/rt/ink_rt.h`):**
   - `ink_mm_sg_16x64x32` on HIP previously hit `128` VGPRs with `37` VGPR spills (`1.06 TFLOPS`). Packing `x2[16]` as `_Float16` pairs (`ext_vector_type(2)`), using `__builtin_amdgcn_fdot2` on RDNA2/CDNA (with `fmaf` fallback), and `#pragma unroll 1` eliminated all VGPR spills (`0` spills, `93` VGPRs), jumping `bench-mm` to **`2.69 ms` (`3.59 TFLOPS`, `CPU check ok`)** and `run --slow` prefill from `111.6 → 259.2 tok/s`.
   - Added 128-bit aligned vector loads (`ink_ld4f` / `ink_ld4u`) on `INK_HIP`.
3. **`hipGraph` support (`HipKernelNodeParams` ABI) behind `INK_GRAPH=1` opt-in (`src/gpu/cudalike.rs`):**
   - Wired all 10 `hipGraph*` / `hipStreamBeginCapture` symbols with HIP's `HipKernelNodeParams` field order (`block, extra, func, grid, params, shared`).
   - Verified cleanly on `gfx1031` (`86.20 tok/s` on `bench --slow` with `INK_GRAPH=1` vs `89.56 tok/s` with direct pipelined launches on ROCm 7.13), so `graph_on` defaults to `false` on HIP and can be enabled anytime with `INK_GRAPH=1`.
4. **Bit-exact `INK_IKV_POOL_HASH=1` GPU-vs-CPU mount parity (`ink_mul_add_nofma`):**
   - Resolved the Round 1 hash discrepancy: Clang's default intra-statement FMA contraction fused `wht128_tg(...) * sign + dc` in `k_ikv4_to_wht_compress` and `k_ikv4_swa_to_fp16`, whereas CPU `ikv.rs` rounded the multiply before adding `dc`. Isolating that single expression with `ink_mul_add_nofma` (`#pragma clang fp contract(off)`) yields **100% bit-exact parity across all 7 hashes**.

---

## 2. `inkling-ikv` PR #1 (`read --sparse` + `WHT-KV4`) on RX 6750 XT (Round 2)

- **`inkling-ikv check -n 32 -c 8192` (`FF1024-Healed-Q2_K`):**
  - `[PART 0]` 1-file FP16 roundtrip (`986 tok`, `189.9 MiB`): **`mean KL = 0.000000 | worst KL = 0.000000 | max |dlogit| = 0.00e0 | argmax 16/16 | bit-exact 16/16 [PASS]`**
- **`INK_IKV_POOL_HASH=1` (`readme.ikv`, `2,395 tok`, `-c 65536`) — RESOLVED:**
  - **GPU mount (`default`):** `packed K/V 50baac5258590db3`, `scales 8a282d5bbb9c2630`, `inner 9375bbfac50d6c82`, `inner scales d3485b66d38f2ad5`, `outer bb09b3b3bdeb3b93`, `outer scales 1d6d0d0c381b44b2`, `conv state bba8dbfb90a25d18`.
  - **CPU mount (`INK_IKV_GPU_MOUNT=0`):** Identical across all 7 hashes (`50baac5258590db3`, `8a282d5bbb9c2630`, `9375bbfac50d6c82`, `d3485b66d38f2ad5`, `bb09b3b3bdeb3b93`, `1d6d0d0c381b44b2`, `bba8dbfb90a25d18`).
- **`read --sparse` (GPU-direct `WHT-KV4` mount, warm kernel cache):**

| Pool (`-c`) | Model | Cartridges & Tokens | Mount Time | Total TTFT | Decode |
|---:|---|---|---:|---:|---:|
| `65536` | `FF1024-Q2_K` | `readme.ikv` (`2,395 tok`, GPU mount) | **25.5 ms** (`93,975 tok/s`) | **467.1 ms** | **61.4 tok/s** |
| `65536` | `FF1024-Q2_K` | `readme.ikv` (`2,395 tok`, CPU mount) | 25.8 ms (`92,895 tok/s`) | 468.3 ms | **61.4 tok/s** |
| `65536` | `FF1024-Q2_K` | 3 cartridges (`26,538 tok`, cold OS page cache) | 1,049.9 ms (`25,277 tok/s`) | 1,511.6 ms | **57.5 tok/s** |
| `131072` | `FF1024-Q2_K` | 3 cartridges (`26,538 tok`) | **83.8 ms** (`316,683 tok/s`) | **536.9 ms** | **57.4 tok/s** |
| `262144` | `FF1024-Q2_K` | 3 cartridges (`26,538 tok`) | **81.9 ms** (`323,888 tok/s`) | **534.9 ms** | **57.2 tok/s** |
| `65536` | `96E-Q3_K` | 3 cartridges (`26,538 tok`) | **85.4 ms** (`310,704 tok/s`) | **576.3 ms** | **47.9 tok/s** |
