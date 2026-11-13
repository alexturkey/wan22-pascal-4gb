# Everything we tried

Every method tried while making Wan 2.2 TI2V 5B fast and clean on a GTX 1050 Ti (4 GB), with the measured result and
the decision. Read this before you "optimise" something: it may already have been tried and found wanting.

Labels:

* **IN RECIPE**: byte-identical output (or no effect on output), part of the shipped recipe.
* **REJECTED**: measured, failed, not used.
* :red_circle: **NOT IN RECIPE (approximate)**: a method that changes the output. It can look fine on a quick glance and still damage
  detail. It is documented so that nobody enables it by accident. The project rule is: a speed-up that changes the picture is not a speed-up.
* **INFO**: a measurement or diagnosis, not a technique.

Scope: one prompt, one seed (42), one card, Windows, CUDA 12.8, MSVC. "Frames identical" means every output PNG has the same SHA-256
as the reference run (see `tests/reference/`).

## A. Approximate methods (not in the recipe)

### :red_circle: EasyCache (step-skipping / output caching)  -  NOT IN RECIPE

Idea: when a step's change looks small, reuse the previous step's result instead of running the model. It is built into the engine
as a single threshold switch, and it is tempting because it needs no kernel work.

| Frames | Threshold | Steps skipped | Time effect | Quality vs. no caching | Verdict |
|---|---|---|---|---|---|
| 17 | 0.05 | 4 of 20 | sampling 367 -> 297 s (-19 %), total 697 -> 627 s (-10 %) | whole-frame PSNR 37.3 dB mean, 36.5 worst, SSIM 0.980; **but** worst region 28.9 dB (fur), visible softening on a 2x crop | not accepted |
| 17 | 0.075 | 7 of 20 | total 571 s | PSNR 27.5 mean, 24.4 worst, SSIM 0.922 | rejected |
| 17 | 0.10 | 7 of 20 | sampling 243 s (-34 %), total 573 s (-18 %) | PSNR 28.8 mean, 26.8 worst, SSIM 0.928, fur and face detail soften | rejected |
| 49 | 0.05 | 6 of 20 (combined with a VAE patch) | total 1445 s vs 1956 s | PSNR 28.9 mean, 27.3 worst, SSIM 0.930; fox face clearly blurrier, ghosting from motion | rejected |

Why it is red:

* The threshold is not portable: 0.05 skipped 4 steps at 17 frames and 6 at 49 frames. Longer clips lose more steps, which is exactly
  where detail is most fragile.
* The whole-frame score hides local damage; the worst region fell to 28.9 dB while the frame average looked acceptable.
* A softened image can read as "cleaner" at a glance. It is detail loss.
* A visible, subjective quality drop cannot be undone by the user after the fact.

If you want to retry it: use a lower threshold (0.02-0.03), restrict skipping to the middle steps, cap the number of skipped steps, and
judge face and fur crops, not just PSNR. We did not complete that retry because the exact-output kernels below delivered more speed
without any such risk.

### :red_circle: Attention tile with 128 threads (stock tile, changed launch size)  -  NOT IN RECIPE

Combined with the matmul tile, 17-frame sampling was 8.3 % faster but **0 of 17 frames** were identical (worst PSNR 33.6 dB, worst region 25.4 dB,
SSIM 0.977). Isolated: the matmul tile alone is byte-identical and -11.3 %; the attention change alone was byte-**different** and **2.7 % slower** (366.1 -> 376.1 s).
It changed results and made them slower (register spilling), so there was nothing to rescue. A hand-written attention kernel
(see below) delivered the real gain and stayed byte-identical.

### :red_circle: Using the distilled "Turbo" 5B checkpoint (4 steps)  -  NOT IN RECIPE

Q8_0 Turbo at 4 steps on this engine commit produced abstract colour noise, with flash attention on or off, direct convolution on or off. The ordinary 5B
weights through the same engine, VAE and card were correct, so the fault is in that checkpoint file under this engine commit. Its licence situation was also unclear.
(A smaller Turbo quantisation was downloaded but never evaluated.) This says nothing about Turbo checkpoints in general.

## B. Techniques in the recipe (exact output)

| Technique | Where | Effect | Evidence |
|---|---|---|---|
| Pascal conv3d kernel | VAE decode | VAE 266.5 -> 205.4 s on 17 frames (-23 %); 1.2-1.7x per layer | 15/15 layer shapes bit-identical in a micro-benchmark; 17/17 frames identical |
| Resample as 1x1x1 conv3d | VAE decode | no time change (204.0 s); VAE compute buffer 370.4 -> 338.4 MB | 17/17 frames identical; a micro-benchmark had promised 3.5x against a slow baseline, the real baseline was already fast |
| Q8_0 matmul tile, 128 (MMQ, sm_61) | sampling | 17 frames: 366.1 -> 324.8 s (-11.3 %, 17.87 -> 15.63 s/step); 49 frames: 1122 -> 1016 s (-9.5 %), total 1780 -> 1675 s | 17/17 and 49/49 identical |
| Hand-written Pascal attention kernel | sampling | 17 frames: 324.8 -> 310.2 s (-4.5 %); 49 frames: 1016 -> 934 s (-8.1 %), total 1675 -> 1584 s; 121 frames/50 steps, all four patches vs. the two VAE patches: 10981 -> 9472 s total (-13.7 %) | 17/17, 49/49, 121/121 identical; unsupported shapes fall back to the stock kernel; an environment switch restores the stock path |
| Model files on NVMe | load | first sampling step 329 s -> 22.6 s; sampling 340.7 -> 34.1 s in the smoke test | measured |
| 832x480, flow shift 5 | quality | removes over-saturation and rainbow banding seen at 512x288, shift 3 | visual (two variables changed together) |
| Official Chinese negative prompt | quality | cleaner, natural colours | visual |
| 50 steps for 121 frames | quality | removes the dot-mesh texture seen at 20 steps; fox in frame from the start | visual; 20 steps stays fine for 49 frames |
| VAE tile 128x128, overlap 0.25, temporal tiling | memory | the only tile size that fits 4 GB; peak VRAM 2.3-2.8 GB, no spill into shared memory | measured |

## C. Rejected / diagnostic runs

| What | Result | Decision |
|---|---|---|
| Flash attention off (Turbo smoke test) | same garbage | REJECTED as a cause; flash attention stays on |
| Direct convolution off | same garbage; VAE 140 -> 360 s | REJECTED; direct conv stays on |
| Larger VAE tiles (192x144, 192x192) | ran out of memory; engine fell back to 96x64 tiles, VAE 356 s vs 266.5 s | REJECTED; 128x128 stays. Memory estimate was wrong |
| Run started inside a time-limited monitoring shell | killed at the shell's 30-minute limit during VAE | procedural: long runs run detached and hidden |
| Browser open during a run | ~1.8 GB RAM pressure tripped the RAM guard in VAE decode | procedural: no browser during GPU runs |
| Hard-disk model storage | first step 329 s | REJECTED; use NVMe |
| Close-up prompt to make the fox's face sharper | the face filled the frame and the shot stopped looking like a nature documentary | REJECTED; the normal prompt was restored; a distant subject does limit detail at 832x480 |
| Profiling with a system profiler | needs administrator rights | REJECTED as an approach; per-operation micro-benchmarks used instead |
| Async-copy tile loading in the attention kernel (a first experiment) | 9 of 9 shapes bit-identical, but 1.04 -> 1.00 TFLOPS (no gain) | REJECTED, led to the full hand-written kernel |
| 121 frames at 20 steps | dot-mesh texture, fox late in frame | INFO: same bytes with and without patches; cause is the step count, not the patches |
| Determinism check: same run twice | 17/17 frames identical, 696.7 vs 695.7 s | INFO: the engine is deterministic on this card; this is what makes byte comparison possible |

## D. Never tried (stated so nobody assumes otherwise)

* Vulkan backend: forbidden after a system crash (blue screen) on this machine class; not evaluated further.
* A14B (14B) model: not run to completion; not claimed.
* Tiny-autoencoder decoder (TAE) instead of the real VAE: excluded on quality grounds (not benchmarked here).
* `--mmap` on a hard disk: excluded because it caused scattered reads.
* Running on GPUs other than the GTX 1050 Ti, on Linux, or macOS: not measured.
