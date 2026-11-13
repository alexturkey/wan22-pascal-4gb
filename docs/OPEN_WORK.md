# Open work (CUDA side): what is NOT done, and what was ruled out

Labels: **[measured]** command output on the target card (GTX 1050 Ti, sm_61), **[calc]** arithmetic on measured numbers,
**[read]** read from source/SASS, **[estimate]** expectation, not verified. Anything labelled [estimate] must not be quoted as a result.

Standing rule: a candidate enters the recipe only after its output is byte-identical to the previous engine for the same seed
(micro hash test, then 17 real frames, then 49, then 121). Quality is never traded for speed.

## 1. Candidates not yet built

| id | idea | why it could work | expected gain | cost / risk |
|---|---|---|---|---|
| Q8 tile layout | Q8_0 MMQ: the row stride of `x_qs` in shared memory is odd (`2*MMQ_TILE_NE_K + 1`), so scale reads are scalar `LDS.32`. Change the layout / register tile. dp4a integer sums are exact, so bit-identity holds if the float scale order is kept [read]. | linear layers are ~26 % of a 121-frame step; they run at 4.2 TFLOPS | 4.2 -> 5-5.5 TFLOPS, i.e. about -7..-10 s per 121-frame step (-4..6 %) [estimate] | 2-3 days; medium risk |
| load overlap | prefetch the next K/V tile into registers while computing the current one in the attention kernel | upper bound measured: removing global K/V loads altogether gave +10 % attention speed (1.04 -> 1.14 TFLOPS) [measured, diagnostic build] | at most -5..-10 s per 121-frame step [calc from the bound]; real value lower | 1 day; low risk, small gain |
| softmax cost in the new kernel | the full kernel (1.24 TFLOPS) is below its own skeleton (1.481): `expf` ~6.5 %, one extra `__syncthreads`, three shuffles for the row max, 168 registers with a 16 B spill [measured / read] | recover part of the 1.24 -> 1.48 gap without touching the accumulation order | a few percent of attention [estimate] | not attempted in the shipped version |
| non-attention share | embedding / cross-attention K,V reuse across the two CFG passes, block-0 sharing, VAE idle gaps | ~9 % of the step is neither attention nor linear [calc] | not quantified | not CUDA kernels; no measurement exists |

None of these is in release v0.1.0. v0.1.0 is exactly the recipe described in `docs/JOURNEY.md`.

## 2. Open questions

- **Why did the 128-thread attention variant change real frames while its micro hashes were identical?** Isolated operator: 9/9 hashes equal. Full generation: 0/17 frames equal. Cause not found; guesses (tensor layout/alignment, a timing-sensitive race at 128 threads) are untested [estimate]. Consequence: a passing micro test never replaces the 17/49/121-frame compare.
- **How much of the measured gain is attention at 121 frames?** Micro numbers predict about -18.7 s per step (-11 %) [calc]; real runs measured -4.5 % (17 frames) and -8.1 % (49 frames) of sampling time. The 121-frame run was done once for the whole recipe, not per change.
- **`parallel_blocks` = 3 for the new kernel** (it reaches 3 blocks/SM): not tried. It would change the kv split and therefore the summation order, so it would break bit-identity; it is intentionally not done. Expected gain unknown [estimate].
- **Other GPUs**: sm_61 only. Other sm_61 cards (GTX 10-series) pass the guard and would take the new kernel; Turing and newer have fast fp16 and keep ggml's kernel. No data for any of them.
- **Toolchain drift**: bit-identity is a property of the compiled code (FMA fusion, see `docs/CUDA_KERNELS.md` 4.5). A different CUDA version or compiler flags needs the full verification again; it has not been tried.
- **Out-of-scope calls** (mask, softcap, ALiBi, sinks, other head dims) fall back to ggml by a code-reviewed guard; never exercised on the card.

## 3. Tried and rejected on the CUDA side

| what | result | verdict |
|---|---|---|
| attention tile with 128 threads (fattn128) | micro 0.47 vs 1.04 TFLOPS (255 registers, 112 B spill); real 17 frames sampling +2.7 % slower and 0/17 frames identical [measured] | **RED** (slower and not bit-identical) |
| attention tile with 16-byte shared/global loads (cp16) | 9/9 hashes identical, 1.00 vs 1.04 TFLOPS [measured] | **RED** (no gain) |
| 128-thread attention + MMQ I=128 together | sampling -8.3 %, but 0/17 frames identical, PSNR worst frame 33.6 dB [measured] | **RED** (quality gate) |
| `A3_NOEXP` (identity instead of `expf`) | 1.295 vs 1.24 TFLOPS; not bit-identical | diagnostic only, removed from the source |

Approximate caching or step skipping (easycache and similar) was also tried at the pipeline level and is documented in `docs/TRIED.md`; it is **not** part of any recipe because it changes the picture.

## 4. Reproduction notes

- Measured numbers come from `test-backend-ops perf` with `WAN_A3=1` (see `tests/cuda`) and from `sd-cli` runs whose summaries are in `docs/JOURNEY.md`; frame SHA-256 lists are in `tests/reference`.
- Microbenchmark scatter is a few percent run to run: differences under ~4 % (for example cp16: -4..+3 %) are noise.
- Build RAM can reach ~10 GB with `-j 2`; do not run a generation while compiling.
