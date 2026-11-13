# Journey: from "does not fit" to a 5-second clip on a 4 GB Pascal card

This is the measured story of how Wan 2.2 (TI2V 5B) was made to produce clean 832x480 video on a GTX 1050 Ti
(4 GB, compute capability 6.1), and how a stack of four small patches made it faster **without changing a single pixel**.

Every number below comes from a recorded run: the run's own timing summary, its full command line, its log and
its output frames. Where a claim needs a run name, the run is described in words (for example "the 17-frame
baseline"). Reference frame hashes for the three key runs are in `tests/reference/`.

Scope of every claim: one prompt (a fox walking in snow), one seed (42), one card (GTX 1050 Ti 4 GB),
Windows, CUDA 12.8 toolchain, MSVC. Nothing here was measured on other GPUs, other operating systems or the
14B model. See `docs/OPEN_WORK.md` for what is not done.

## The rule that shaped everything

> No speed technique may lower quality. A technique enters the recipe only after it is shown, with the same seed,
> frame by frame, to give the same result.

Two gates were used:

1. **Byte identity** (preferred): every output PNG has the same SHA-256 as the unpatched engine's output.
2. **Numerical gate** (only if byte identity fails): PSNR and SSIM against the reference for the whole frame,
   plus a grid of regions so that damage to a small area (fur, a face) cannot hide inside a good average,
   plus a human look. In practice nothing that failed byte identity ever passed this gate (see `docs/TRIED.md`).

## At a glance

| Stage | What changed | 17 frames, 20 steps | 49 frames (2 s), 20 steps | 121 frames (5 s), 50 steps |
|---|---|---|---|---|
| Unpatched upstream engine, tuned flags | nothing | 696.7 s total (sampling 367 s, VAE 266.5 s) | 1955.6 s total | not run unpatched at 50 steps; with the two VAE patches only: 10981 s (183 min) |
| + Pascal conv3d kernel | VAE decode | VAE 266.5 -> 205.4 s | VAE ~770 -> 587 s | - |
| + resample as 1x1x1 conv3d | VAE memory only | VAE 204.0 s, 32 MB less buffer | - | - |
| + Q8_0 matmul tile (MMQ, 128) | sampling | sampling 366.1 -> 324.8 s (-11.3 %) | sampling 1122 -> 1016 s (-9.5 %) | - |
| + hand-written Pascal attention kernel | sampling | sampling 324.8 -> 310.2 s (-4.5 %) | sampling 1016 -> 934 s (-8.1 %); total 1584 s | total 9472 s (157.9 min, -13.7 %) |
| Output vs. earlier engine | | 17/17 frames byte-identical | 49/49 byte-identical | 121/121 byte-identical (to the VAE-patches-only run) |

Notes on reading the table: the 49-frame "total" went 1955.6 s -> 1584 s (about -19 %) across all patches, and the
5-second clip went from 183 min (VAE patches only) to 157.9 min (all four), with sampling at 159 s per step (189 s per step before the attention
and matmul patches). The 5-second clip is run at 50 steps because 20 steps is not enough at that length (see below).

## Chronology

### 1. Does it run at all? (first day)

* **Hardware reality**: 4 GB VRAM, about 11 GB of model files, an old Pascal GPU with no tensor cores, a hard-disk
  drive for bulk storage and a fast NVMe drive.
* Four independent research passes started with no preferred answer: model quantization, ComfyUI route, the
  ggml route (stable-diffusion.cpp) and our own earlier memory-saving tricks. The ggml route won because its prebuilt
  CUDA binary already detected the card ("compute capability 6.1, 4095 MiB") and has layer streaming, lazy loading,
  temporal VAE tiling and disk/CPU parameter placement built in.
* The "8 GB minimum" in model cards was treated as a starting point, not a verdict.

### 2. The first output was garbage, and it was not the engine

* First smoke test with a distilled "Turbo" Q8_0 checkpoint (4 steps, 512x288, 17 frames): 664.6 s, and the video
  was abstract colour noise. Turning flash attention off changed nothing; turning direct convolution off changed nothing
  (and made the VAE 2.6x slower, 140 s -> 360 s).
* Switching to the original 5B Q8_0 weights produced a correct image (fox in a pine forest) with the same engine, same
  card, same VAE. Root cause: that Turbo GGUF file is broken under this exact stable-diffusion.cpp commit.
  The Turbo checkpoint was dropped (and its licence situation was unclear). **Lesson: swap the weights before blaming the engine.**
* The same early runs showed the first sampling step taking 329 s because the model was lazily read from a hard disk
  (about 16 MB/s while a download was also writing to it). With the files on NVMe, sampling went 340.7 -> 34.1 s
  and the first step 329 s -> 22.6 s. **Model files live on the fast drive.**

### 3. Making the picture good (two steps, one unresolved)

* 512x288 with the default flow shift gave over-saturated colour and rainbow banding. Going to 832x480 and flow shift 5
  (the official value for this model) fixed it. Both changed in the same run, so which one mattered was never separated.
* Adding the official Chinese negative prompt (taken verbatim from the model's published config) and a 128x128 VAE tile
  with 25 % overlap gave the first clean 2-second clip: 49 frames, 20 steps, 1955.6 s (32.6 min),
  peak VRAM 2759 MiB, no spill into shared memory.
* A larger VAE tile does not fit this card. Predicted by calculation to fit at 192x144, it ran out of memory in practice,
  the engine silently fell back to 96x64 tiles and the VAE got slower (356 s vs 266.5 s). Estimates were wrong; measurements won.

### 4. Establishing a trustworthy baseline

* Same settings run twice: 696.7 s and 695.7 s, **all 17 frames byte-identical**. The engine is deterministic on this card,
  which makes "same bytes" a usable test for every later change.
* Clock/thermal log: median GPU clock about 1670 MHz, 72-73 C at the top, power-limit throttling on roughly 8 % of samples.
  The card is not thermally limited, which is why kernel work paid off.

### 5. Speed, patch by patch

1. **Pascal conv3d kernel (VAE decode).** The VAE spends most of its time in one 3x3x3 convolution shape. A kernel
   written for sm_61 was bit-identical
   on all 15 layer shapes in a micro-benchmark, 1.2-1.7x faster per layer, and in the real pipeline cut the VAE
   from 266.5 s to 205.4 s (-23 %) on 17 frames. 17/17 frames byte-identical.
2. **Resample as 1x1x1 conv3d.** In a micro-benchmark this was 3.5x faster, but that baseline was a slow SIMT path; the real
   previous path (im2col + cuBLAS SGEMM) was already quick. Real gain: none in time (204.0 s vs 205.4 s), but 32 MB less VAE compute
   buffer (370.4 -> 338.4 MB) on a 4 GB card, still byte-identical. Kept for memory, documented honestly as a memory patch.
3. **Q8_0 matmul tile 128 (MMQ).** Sampling on 17 frames 366.1 -> 324.8 s (17.87 -> 15.63 s per step). Byte-identical on 17 and 49 frames.
4. **Hand-written attention kernel.** After the matmul patch, a profile-by-microbenchmark showed attention was about 65 %
   of every step at 121 frames (about 104 s of a step), running at only about 1.0 TFLOPS. A new tile kernel for Pascal gave
   a further -4.5 % (17 frames) and -8.1 % (49 frames) of sampling time; calls outside its supported shapes fall back to the stock path.
   Environment variable switch to compare with the original is available. Byte-identical on 17, 49 and 121 frames.

### 6. The 5-second clip: length is not free

* 121 frames at 20 steps ran in 88.3 min but showed a "dot mesh" texture and the fox only entered the frame in the last
  half-second. Rerunning the *unpatched* engine at 20 steps gave the exact same 121 frames (byte-identical), proving the
  patches were innocent and the cause was the sampler: 20 steps is enough for 49 frames and not for 121.
* At the official 50 steps the mesh disappears and the fox is in frame from the first second. Cost: 183 min with the two VAE patches,
  157.9 min with all four patches (sampling 9461 -> 7961 s, VAE 1438 s), 121/121 frames identical between the two runs.
  (The two VAE patches had already been shown byte-identical to the unpatched engine at 121 frames/20 steps.)

### 7. Cleaning up for release

* The four patches had existed only in scratch folders and the engine was built from two source trees mixed together.
  Release engine = one clean tree, rebuilt in a neutral location, then re-verified against the reference hashes
  (`tests/reference/`). Compiled DLLs were found to embed the build path, one more reason for a neutral build root.

## Lessons

1. **Prove identity before claiming speed.** A same-seed byte comparison is cheap, and it ended three arguments about
   whether a technique "looked the same".
2. **Establish determinism first.** Run the baseline twice and compare hashes. Only then is a bit-identity test meaningful.
3. **Test at the target length.** A recipe that is perfect at 49 frames/20 steps produced a visible dot mesh at 121 frames/20 steps.
   The thing you ship must be the thing you tested.
4. **Split before you blame.** Two attention/matmul changes together broke identity (0/17 frames equal, worst-region PSNR 25.4 dB).
   Building them separately showed the matmul tile was perfect and the attention tile change was both inexact and slower.
5. **Average metrics hide local damage.** Whole-frame PSNR of 36.5 dB looked fine for an approximate caching method, while one
   region (fur) was at 28.9 dB and visibly softened. Use a region grid and look at crops.
6. **Smooth is not clean.** Softening can read as "less noise" at a glance. Check detail (faces, fur, edges).
7. **Memory estimates lie; measure.** Tile sizes, buffer sizes and RAM headroom all disagreed with the calculation at least once.
8. **Protect free RAM.** A browser opened mid-run (about 1.8 GB) tripped the run's RAM guard during VAE decode and killed a 30-minute job.
   A separate time limit of a monitoring shell (30 min) also killed a run that was started inside it.
   Long runs belong in a detached, hidden process; monitoring is only a viewer.
9. **A micro-benchmark is only as good as its baseline.** The resample kernel was "3.5x faster" against the wrong reference.
10. **Wrong weights mimic a wrong engine.** Try the standard weights before debugging kernels.
11. **Put models on fast storage** and keep only what you use there; lazy reads from a hard disk look like a slow GPU.
12. **Cache and step-skipping methods trade quality for speed in ways that grow with video length.** A threshold that was safe
    at 17 frames was not safe at 49 (details in `docs/TRIED.md`).

## What is not claimed

* No claim for other GPUs, other CUDA versions or compilers, other prompts or seeds. A different compiler or flag set may change bytes;
  re-run `scripts/verify_frames.py` against `tests/reference/` after any rebuild.
* The distilled Turbo checkpoint is "broken output under this engine commit", not "bad model" in general.
* The 14B (A14B) model was not run to completion.
