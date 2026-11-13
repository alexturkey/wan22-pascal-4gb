# CUDA kernels: what changed in ggml-cuda, why, and how it is proven

Scope: the three ggml-cuda changes in this repository (Pascal conv3d, MMQ Q8_0 tile, hand-written attention kernel) plus the
one-line dispatch/occupancy hooks they need. All of it targets one card class: **sm_61, GTX 1050 Ti, 4 GB**, ggml commit
`d803c238f67915fb825a9aa4df27b99356d51597`. Nothing here was run on any other GPU.

Evidence labels: **[measured]** = produced by a command in this project on the target card, **[read]** = read from source or
SASS/PTX output, **[calc]** = arithmetic on measured numbers, **[estimate]** = unverified expectation.

Golden rule of this project: *no speed technique may change the output*. Every change below is accepted only when the output is
**byte-identical** to the stock kernel for the same seed. That is why the attention kernel copies ggml's floating-point
summation order instead of using a faster tree (section 4).

## 1. Summary of the changes

| # | file(s) (under `src/ggml-cuda/`) | change | effect [measured] | output |
|---|---|---|---|---|
| 1 | `conv3d.cu` | SIMT implicit-GEMM conv3d kernel for GPUs without tensor cores; same tile, same k order as the stock kernel | VAE decode 266.5 s -> 205.4 s (-23 %, 17-frame test) | 17/17 frames byte-identical |
| 2 | `mmq-config-pascal-dp4a.cuh` | one table line: Q8_0 MMQ tile size 64 -> 128 on the dp4a (Pascal) path ("I=128") | sampling 366.1 s -> 324.8 s (-11.3 %, 17 frames, 20 steps; 17.87 -> 15.63 s/step) | 17/17 and 49/49 frames byte-identical |
| 3 | `fattn-tile-a3.cuh` (new), `fattn-tile.cuh`, `fattn-common.cuh` | hand-written flash-attention tile kernel for head dim 128, f16 K/V, f32 Q, no mask; dispatch hook + `force_max_blocks_per_sm` parameter | micro: self-attention 121 frames 1739.9 -> 1448.4 ms (-16.8 %); real run: sampling 17 frames 324.8 -> 310.2 s (-4.5 %), 49 frames 1015.9 -> 934.1 s (-8.1 %) | 17/17 and 49/49 frames byte-identical; 121/121 for the full yama4 recipe |

(The fourth patch of the recipe, the VAE resample conv2d -> KD=1 conv3d change, lives in stable-diffusion.cpp and is described in `docs/VAE.md`.)

Whole-recipe result for the 5 s / 121-frame / 50-step video: 183 min (earlier stage: conv3d + resample patches only, stock MMQ and attention) ->
**157.9 min**, 121/121 frames byte-identical to the baseline run (source: `docs/JOURNEY.md`, `tests/reference`).
The split of that gain between change 2 and change 3 at 121 frames was **not measured**; the per-change numbers above are from the 17- and 49-frame runs and from micro benchmarks.

## 2. Where the time goes (why attention)

Micro benchmark: `test-backend-ops perf` with the real Wan 2.2 TI2V-5B shapes (24 heads x 128, model dim 3072, FFN 14336, 30 blocks;
self-attention Q f32, K/V f16, no mask, f32 precision; token count N = 12090 / 5070 / 1950 for 121 / 49 / 17 frames; cross-attention kv = 512;
Q8_0 weight x f32 activation). Measured on the stock kernels after changes 1 and 2:

| op | shape | time | TFLOPS [measured] |
|---|---|---|---|
| FLASH_ATTN_EXT | self N=12090 | 1.73 s | 1.04 |
| FLASH_ATTN_EXT | self N=5070 | 320 ms | 0.987 |
| FLASH_ATTN_EXT | self N=1950 | 48 ms | 0.973 |
| FLASH_ATTN_EXT | cross kv=512, Q=12090 | 113 ms | 0.673 |
| MUL_MAT Q8_0 x f32 | 3072x3072, N=12090 | 54.4 ms | 4.20 |
| MUL_MAT Q8_0 x f32 | 14336x3072, N=12090 | 245 ms | 4.34 |
| MUL_MAT Q8_0 x f32 | 3072x14336, N=12090 | 283 ms | 3.77 |

121-frame step budget [calc from the table]: per block self-attention 1.73 s, linear layers 4x54.4 + 245 + 283 = 746 ms, cross-attention 113 ms;
x 30 blocks x 2 (CFG) = attention 104 s + linear 44.8 s + cross 6.8 s = **~156 s**, against a measured ~170 s step, the rest being element-wise ops and transfers.
So attention is ~65 %, Q8_0 linear ~26 %, other ~9 % of a 121-frame step. An earlier planning guess of "50/50" was wrong; the measurement replaced it.

Both kernels run at roughly 40-55 % of what this card can do in fp32 (attention 1.04 of a practical fp32 ceiling of ~1.86 TFLOPS [measured on a micro kernel]; MMQ dp4a 4.2 of ~10 theoretical).

## 3. Why the stock attention kernel is slow here

- Stock `flash_attn_tile<128,128,32,1,false>` runs 256 threads per block with 128 registers, 0 spills [read, `ptxas -v`]. `parallel_blocks` = 2, 2 blocks/SM [measured by printing in `launch_fattn`].
- ggml's `ggml_cuda_get_max_cpy_bytes()` returns 8 for pre-Volta; sm_61 does support 16-byte shared loads. Widening the tile kernel's loads to 16 bytes ("cp16") was built and tested: output hashes 9/9 identical, **speed 1.00 vs 1.04 TFLOPS (noise): rejected**. Instruction count of shared loads was not the bottleneck.
- Removing the global K/V loads entirely (timing-only build, output meaningless) gave 1.04 -> 1.14 TFLOPS (+10 %): global load, half->float conversion and syncs are at most ~10 % of the kernel; ~90 % is the compute / shared-memory / softmax loop itself.

## 4. The hand-written attention kernel (`fattn-tile-a3.cuh`)

### 4.1 Design

128 threads (32x4), 64 Q columns and 64 kv per tile, static shared memory exactly 32768 B, so **3 blocks per SM** (3 x 32768 = 98304 B, the SM's shared memory) versus 2 blocks x 8 warps = 16 warps for the stock kernel.
Per-thread tile: QK 8 kv x 4 q, PV 8 q x 8 d. Q is re-read in 32-wide chunks, the probability tile `Ss` uses a 16-byte XOR swizzle instead of padding.
Scope guard (`ggml_cuda_fattn_tile_a3_ok`): head dim 128, no mask / sinks / ALiBi / softcap, K,V f16, Q f32, `Q->ne[2] % K->ne[2] == 0`, 16-byte aligned strides and pointers, NVIDIA Pascal-or-newer **without fast fp16**. Anything else silently takes ggml's own kernel. `WAN_A3_ORIG=1` in the environment forces the stock kernel (the same binary then reproduces the stock output; used by the tests).

### 4.2 Gate experiment (done before writing the full kernel)

A bare QK + PV skeleton without softmax, same shapes, same accumulation order, standalone executable [measured, N=12090, 24 heads]:

| version | threads/block | registers | smem | TFLOPS |
|---|---|---|---|---|
| v1 (BQ=32) | 64 | 158 | 41.9 KB | 0.590 |
| v2 (BQ=32) | 128 | 91 | 41.9 KB | 1.078 |
| v3 (BQ=64, Q re-read in chunks) | 128 | 162 | 33.8 KB | 1.217 |
| v4 (v3 + swizzled S buffer) | 128 | 154 | 32768 B | **1.481** |

The project's go/no-go line was 1.3 TFLOPS; v4 passed. All versions produced the same bytes as a CPU reference using the same `fmaf` order (10240/10240 values).
The full kernel (with softmax) lands lower, at 1.24 TFLOPS: removing `expf` for a diagnostic build (not bit-identical, not shipped) gave 1.295, the rest is an extra `__syncthreads` for sharing the rescale factor, three shuffles for the row max, and register pressure (168 registers, 16 B spill) [measured / read].

### 4.3 Micro speed, same binary, stock vs new path [measured]

| shape | stock | new | change |
|---|---|---|---|
| self N=12090 | 1739.9 ms (1.03 TFLOPS) | 1448.4 ms (1.24) | -16.8 % |
| self N=5070 | 323.4 ms | 259.2 ms | -19.8 % |
| self N=1950 | 48.4 ms | 39.9 ms | -17.4 % |
| cross kv=512 | 111.0 ms | 91.5 ms | -17.5 % |

Projected per-step saving at 121 frames: (0.2915 + 0.0194) s x 30 blocks x 2 = ~18.7 s of ~170 s (-11 %) **[calc]**. The real runs gave less (-4.5 % sampling at 17 frames, -8.1 % at 49) because attention is a smaller share of a short sequence and part of the step is not attention; whether 121 frames reaches the calculated -11 % was not isolated.

### 4.4 Why the output stays bit-identical

Floating-point addition is not associative, so "same math" is not "same bytes". The kernel reproduces ggml fattn-tile's fp32 path operation by operation:

- `KQ[kv][q]`: ONE accumulator, `fmaf` over k = 0..127 increasing.
- Per 64-kv tile: `max_new = max(old, max(KQ + FATTN_KQ_MAX_OFFSET))`, `scale = expf(old - new)`, `e = expf(KQ - new)`.
- `KQ_sum` per q is kept as 32 lane partial sums (lane m gets kv = m and kv = 32+m, `sum = sum*scale + (e_m + e_{32+m})`), reduced at the end with ggml's exact `warp_reduce_sum` tree (xor 16, 8, 4, 2, 1).
- `VKQ[q][d]`: ONE accumulator, rescaled by `scale` at the start of each tile, then `fmaf` over kv increasing.
- Same `parallel_blocks` split (kv tiles y, y+pb, ...) and the same stock combine kernel for the partial results.

### 4.5 The FMA trap (found the hard way)

The compiler fuses the per-tile rescale differently in the two template instantiations of the stock kernel [read, SASS]:

- `oob_check = false` (loop body, full tiles): the rescale is fused into the first kv product as `FFMA(O, scale, round(V*e))`.
- `oob_check = true` (the last, tail tile): a separate `FMUL(O, scale)` first, then a plain FMA chain.

The new kernel mimics both (`tail` flag in the PV loop). Before this was found, every test with a single tile per block passed while shapes with two or more tiles per block (kv = 1024, `parallel_blocks` = 12) differed by 1 ulp in about half of the rows. **Consequence: the bit-identity depends on the compiler's fusion decisions.** It was verified with CUDA 12.8.93 (`nvcc` "Built on Fri_Feb_21_20:42:46_PST_2025") and MSVC 19.44.35217.0 host compiler, flags `-DCMAKE_CUDA_ARCHITECTURES=61 -DGGML_NATIVE=OFF`, ggml's default `-use_fast_math`. A different CUDA version or flag set must re-run the tests below before the build is trusted.

### 4.6 `force_max_blocks_per_sm`

ggml sets `parallel_blocks` from `cudaOccupancyMaxActiveBlocksPerMultiprocessor`. Our kernel reaches 3 blocks/SM, which would change `parallel_blocks` from 2 to 3, change the split of the kv range and therefore the summation order. `launch_fattn` got one extra defaulted parameter `force_max_blocks_per_sm`; only the new dispatch passes 2, every other caller is unchanged.

### 4.7 How it is verified (three layers)

1. **Hash micro test**: `tests/cuda/run_a3_hash.cmd` (patch: `tests/cuda/test-backend-ops.wan.patch`). Same binary, stock path (`WAN_A3_ORIG=1`) vs new path, seeded inputs, FNV-1a of the output tensor: 5/5 small shapes (kv = 32, 64, 128, 192, 1024) and 4/4 Wan shapes identical [measured].
2. **Raw byte compare** (private harness, not in this repository): both kernels instantiated in one translation unit, raw `dst` and `meta` buffers compared with `cmp`, up to 74,280,960 values (12090 x 12090 x 24 heads), `parallel_blocks` 1 and 2, partial Q and kv tiles, plus the degenerate inputs "all-zero scores" and "max never increases": 0 differing values [measured].
3. **Real generation**: same seed, frames compared by SHA-256 against a baseline made with the previous engine: 17/17, 49/49, and 121/121 (full recipe) identical [measured]. Layer 3 is mandatory: an earlier experiment (attention with 128 threads) had 9/9 identical hashes in the micro test and still changed 17/17 real frames (section 5).

## 5. Rejected: attention tile with 128 threads ("fattn128")

Idea: change the stock kernel from 256 to 128 threads per block to get more blocks per SM.

- Measured by printing inside `launch_fattn`: `max_blocks_per_sm` and `parallel_blocks` were **2 in both** configurations, so the first hypothesis (a different split changes the result) was wrong.
- `ptxas -v` [read]: 256 threads -> 128 registers, 0 spill; 128 threads -> `__launch_bounds__(128, 2)` lets the compiler use **255 registers** and the bounds-checked variant spills (64 B stack, 112 B spill store / 116 B spill load). 8 resident warps per SM instead of 16.
- Micro speed [measured]: 0.47 TFLOPS vs 1.04 (N=12090), i.e. **2.2x slower**.
- Real run, 17 frames, sampling alone: 366.1 -> 376.1 s (+2.7 %, slower) and **0/17 frames identical**, although the micro test hashes were 9/9 identical. Cause of the grid-level divergence **not found** [open].
- Decision: **RED**, no salvage worth taking. Do not use 128-thread variants of this kernel on sm_61.

## 6. Pascal conv3d (`conv3d.cu`)

The stock conv3d implicit-GEMM kernel uses `mma` (tensor cores), which do not exist on Pascal; there the stock kernel runs its non-`mma` template instantiation. The added kernel keeps the stock kernel's structure for the numerics (64x64 output tile, 128 threads, same grid and split-k boundaries, k increasing with FMA f32 accumulation, split-k partial sums added in order) and changes only data movement: shared memory holds f32 (conversion at load, not in the inner loop), k-major layout gives `LDS.128`, next-tile global loads are prefetched into registers, the k -> input-offset decode happens once per tile. Specialisations for (3,3,3), (1,1,3), (1,1,1) kernels plus a generic one. `GGML_CUDA_CONV3D_OLD=1` selects the stock kernel for A/B runs. Result: VAE decode -23 %, 17/17 frames byte-identical [measured].

## 7. MMQ Q8_0 tile (`mmq-config-pascal-dp4a.cuh`)

One table entry, `CASE(GGML_TYPE_Q8_0, 256, 2, 64, 64, ...)` -> `CASE(GGML_TYPE_Q8_0, 256, 2, 128, 64, ...)` (the third numeric field, 64 -> 128). Integer dp4a accumulation is exact, and the float scale application order is unchanged, so the result stays bit-identical (17/17 and 49/49 frames [measured]). Q8_0 matmul speed on the shapes above: 4.2 TFLOPS.

## 8. Environment switches

| variable | effect |
|---|---|
| `WAN_A3_ORIG=1` | use ggml's own attention kernel (bit-identical output, slower); read on every dispatch via `getenv` |
| `GGML_CUDA_CONV3D_OLD=1` | use the stock conv3d kernel on Pascal |
| `WAN_A3`, `WAN_A3_KUCUK` | test program only (`tests/cuda`), not read by the library |

The earlier diagnostic macro `A3_NOEXP` (replaces `expf` by identity, **not** bit-identical, only used to measure the cost of `exp`) was removed from the shipped source, so nobody can build a silently different kernel by defining it. `A3_VUNR16` (PV loop unroll 16 instead of 8) is still in the source; it only changes unrolling and was not part of any shipped measurement.

## 9. Known limits

- Only sm_61 (GTX 1050 Ti) was ever run. Other Pascal parts: the guard lets them in, speed and bit-identity are **unverified**. Cards with fast fp16 and all non-NVIDIA backends always use ggml's kernel.
- Out-of-scope calls (mask, softcap, ALiBi, sinks, head dim != 128, f16/quantised Q, misaligned strides) are routed to ggml by the guard; this was verified by reading the code, **not by running such cases**.
- Bit-identity was proven for one toolchain (4.5). It is a property of the compiled code, not of the source alone.
