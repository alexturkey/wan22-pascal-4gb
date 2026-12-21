[Türkçe](README.tr.md) · **English**

# wan22-pascal-4gb

**Wan 2.2 text-to-video on a 4 GB GTX 1050 Ti.** A reproducible recipe, four bit-identical Pascal patches for
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), and the measurements behind every choice.
A 5-second 832x480 clip (121 frames, 24 fps) comes out of a 4 GB Pascal card with no out-of-memory error and no
quality trade: in our checks (one prompt, one seed, one card; see Limits) the speed-ups change zero pixels.

- **Who it is for:** owners of an old 4 GB Pascal card (compute capability 6.1). Only the GTX 1050 Ti was measured; other GTX 10xx cards were not tried.
  Also for coding agents: [`AGENTS.md`](AGENTS.md) is a step-by-step install they can follow.
- **What you get:** Wan 2.2 TI2V-5B (Q8_0), 832x480, 24 fps, 2 s (49 frames) or 5 s (121 frames), VRAM peak 2.4-2.7 GiB (2475-2759 MiB measured).
- **What it costs:** time. 2 s takes about 26 minutes and 5 s about 158 minutes on this card. We did not buy speed with quality (see below).

[Install guide for AI agents](AGENTS.md) · [Journey](docs/JOURNEY.md) · [Tried and rejected](docs/TRIED.md) · [Build](docs/BUILD.md) · [Models](docs/MODELS.md) · [Prompts](docs/PROMPTS.md) · [CUDA kernels](docs/CUDA_KERNELS.md) · [VAE](docs/VAE.md) · [Open work](docs/OPEN_WORK.md)

## Example

![2 second example: red fox in snow](docs/assets/example_fox_2s.gif)

[Full-quality mp4](docs/assets/example_fox_2s.mp4) · prompt: `A red fox walking through fresh snow in a pine forest at golden hour, cinematic lighting, shallow depth of field`
(seed 42, 49 frames, 20 steps; the exact frames are hash-checked in [`tests/reference`](tests/reference)).

**AI-generated video.** Made with Wan 2.2 TI2V-5B using this recipe. It is shown as a measurement of the recipe, not as a claim about what the output may be used for (see [License](#license)).

## From where to where (measured)

One prompt, seed 42, one card (GTX 1050 Ti 4 GB), Windows, CUDA 12.8 build. Totals include text encoding, sampling and VAE decoding.
Sources: the run summaries behind [`docs/JOURNEY.md`](docs/JOURNEY.md). "not measured" means we did not run it, not that it is zero.

| Engine | 2 s (49 frames, 20 steps) | 5 s (121 frames, 50 steps) |
|---|---|---|
| Stock stable-diffusion.cpp `master-1088-32d516c` | 1955.6 s (32.6 min) | not measured |
| + patches 0001, 0004 (conv3d, resample) | 1780 s (29.7 min) | 10981 s (183 min) |
| + patch 0002 (Q8_0 matmul tile) | 1675 s (27.9 min) | not measured |
| + patch 0003 (hand-written attention kernel) | **1584 s (26.4 min)** | **9472 s (157.9 min)** |

- 2 s: -19% against stock. 5 s: -13.7% against the engine with patches 0001 and 0004. Same pixels in every measured row: the frames are byte-identical (the 5 s stock-engine run itself was not measured; at 121 frames the final engine matched the 0001+0004 engine at 50 steps, and the 0001+0004 engine matched the unpatched engine at 20 steps).
- 17 frames (verification run, 20 steps): 696.7 s stock, 588.4 s with all four patches (-15.5%).
- Why 50 steps for 5 s: at 121 frames, 20 steps produced a dot-grid pattern across the picture (the stock engine does the same, byte for byte).
  The official 50 steps are clean. 20 steps remain fine at 49 frames. For reference, 121 frames at 20 steps took 5735 s stock and 5296 s patched, but that output is not usable.
- Memory: VRAM peak 2475 MiB (121 frames) to 2759 MiB (49 frames) of 4096 MiB; no spill into shared system memory was observed.
  The engine process peaks around 7.1 GiB (7262 MiB measured) of system RAM at 121 frames, so close other heavy programs.
- First sampling step used to take 329 s with the model files on a spinning disk; on NVMe the problem is gone. Keep the models on NVMe.
- Clocks during the long run: median 1657 MHz, up to 75 C, power-cap throttling is the only throttle reason seen.

## Hardware (measured)

I wrote this to share what I learned, not to show off: the card is modest, and that is the point. The numbers below were read off the machine
during the 5-second run (121 frames, 50 steps); nothing here is a guess except the card's published architecture facts, which are marked.

| What | Value |
|---|---|
| GPU | GTX 1050 Ti (laptop), Pascal, compute capability 6.1 (sm_61) |
| GPU architecture (published specs) | 6 SMs, 768 CUDA cores, 4 GB GDDR5 on a 128-bit bus (about 112 GB/s), 1 MB L2, no tensor cores |
| CPU | Intel Core i7-7700HQ (2017 laptop class) |
| GPU memory, peak during the 5 s run | 2475 MiB of 4096 MiB |
| GPU clock during the 5 s run | median 1657 MHz |
| GPU temperature, peak | 75 C (power cap was the only throttle reason seen) |
| System RAM, engine process peak | about 7.1 GiB (7262 MiB measured) at 121 frames |
| Time per sampling step at 121 frames | about 159 s (sampling 7961 s / 50 steps; total 157.9 min) |
| Attention throughput at 121 frames | stock ggml kernel about 1.04 TFLOPS, our hand-written kernel about 1.24 TFLOPS |

Times were measured with the development build of the same four patches. The published release build was rebuilt from this
repository and checked byte-identical at 17 and 49 frames (sampling 313.73 s and 941.59 s); its 121-frame run was not repeated.

Other cards, other drivers and other compilers were not measured.

## How we got there

1. **Fit it first.** Q8_0 diffusion model, Q5_K_M text encoder on the CPU/disk, VAE decoded in 128x128 tiles with temporal tiling. 192-wide tiles run out of VRAM on 4 GB.
2. **Pick settings that look right, not just run.** 832x480 (512x288 came out over-saturated), flow-shift 5, the official Chinese negative prompt, and 50 steps for 121 frames.
3. **Make it faster without changing a single pixel.** Four patches, numbered like the files in [`patches/`](patches):
   - `0001` conv3d kernel for Pascal (VAE decode -23%);
   - `0002` Q8_0 matmul tile size for sm_61 (sampling -9.5% to -11.3%);
   - `0003` hand-written Pascal attention kernel (sampling -4.5% at 17 frames, -8.1% at 49). Anything outside its supported shapes falls back to stock ggml. Its internal name is `a3` (hence the file name `fattn-tile-a3` and the switch `WAN_A3_ORIG=1`, which turns it off for comparison);
   - `0004` resample layer expressed as a conv3d (VAE buffer -32 MB).
4. **The bit-identity rule.** A patch enters the recipe only if the decoded frames hash exactly like the engine without it:
   17/17 and 49/49 frames against the unpatched engine; at 121 frames (50 steps) the final engine against the engine with
   patches 0001 and 0004, which itself matched the unpatched engine at 121 frames (20 steps). The hash lists are in [`tests/reference`](tests/reference); check your own run with
   `python scripts/verify_frames.py <frames_dir> tests/reference/frames_49.sha256`.
5. **Approximate speed-ups were tried and rejected.** Caching/step-skipping (EasyCache) looked fine on a whole-frame metric at 17 frames
   (PSNR 36.5) but the worst region dropped to 28.9 dB, and at 49 frames the fox's face went blurry with ghosting. Distilled Turbo weights
   gave broken, abstract textures with this engine commit. Fewer steps, a different VAE decoder (TAE) and bigger VAE tiles either broke
   quality or did not fit. The reasons and numbers are in [`docs/TRIED.md`](docs/TRIED.md). If you add one of these, you are on your own: this
   recipe promises identical pixels.

## Quick start (Windows)

You need: NVIDIA card with 4 GB or more (tested: GTX 1050 Ti), a driver that supports CUDA 12.8, Python 3.10+, about 12 GB of free disk for models, 8 GB or more of free RAM, an NVMe disk for the models, ffmpeg (optional, for the mp4).

**Fastest way: the ready-made engine from the [Releases page](https://github.com/alexturkey/wan22-pascal-4gb/releases/tag/v0.1.0).** No compiler needed.

1. **Download two zips** from the [v0.1.0 release](https://github.com/alexturkey/wan22-pascal-4gb/releases/tag/v0.1.0):
   - `wan22-pascal-4gb-v0.1.0-win-x64-cuda12.8-sm61.zip`: `sd-cli.exe` and our patched DLLs, plus the license files.
   - `cudart-cuda12.8-win-x64.zip`: NVIDIA's CUDA 12.8 runtime DLLs (cudart, cublas, cublasLt), unmodified, in a separate zip because they are NVIDIA's files and not ours (see [License](#license)).
   - sha256: engine zip `e23d53eeab5fbe8945db50e927fa8dcdefe8664b85b1ef522c4bc71f94e7f112`; cudart zip `a17da465766934bef0654f4e1a75ce7ad973ac18ab68f972dd111ccf74165377`. Check them before unpacking (`certutil -hashfile <file> SHA256`).

   Unpack both into the same folder, for example `<BIN_DIR>`.
2. **Microsoft Visual C++ runtime** (if you do not have it yet): install [`vc_redist.x64.exe`](https://aka.ms/vs/17/release/vc_redist.x64.exe) from Microsoft. We do not ship it.
3. **Models** (about 10.9 GB, pinned commits and sha256 in [`models.lock.json`](models.lock.json), instructions in [`docs/MODELS.md`](docs/MODELS.md)).
4. **Generate**:

```powershell
python scripts\generate.py --models-dir <MODELS_DIR> --sd-cli <BIN_DIR>\sd-cli.exe `
  --prompt "A red fox walking through fresh snow in a pine forest at golden hour" --frames 49
```

**Second way: build it yourself** with [`docs/BUILD.md`](docs/BUILD.md) (`scripts/build_windows.cmd`), then use your own `sd-cli.exe` in step 4. Useful if you want to change the patches, or if the ready-made engine does not run on your system.

`--frames 17` is a ~10 minute check run, `49` is 2 s, `121` is 5 s (the script picks 20, 20 and 50 steps). Frames land in `output\<timestamp>_<N>f\`
as `frame_000.png ...`, plus `video.mp4` when ffmpeg is on PATH. The script does not lock the GPU: run one job at a time, run the 5 s job
detached (a console that closes will kill it), and do not open a browser while it runs (it starves RAM).

Verify: `python scripts\verify_frames.py output\<run> tests\reference\frames_49.sha256` (only for the fox prompt, seed 42, default settings).

## Limits (read before you rely on it)

- Measured on **one prompt, one seed, one card** (GTX 1050 Ti 4 GB), Windows, CUDA 12.8, MSVC build. Other prompts may need other step counts; other GPUs, drivers or compilers can change bytes, so re-run the hash check.
- Only Wan 2.2 TI2V-5B (Q8_0) was measured. The 14B models, Apple Silicon and Linux were not measured and are not claimed.
- Turbo (distilled) weights give broken output with this sd.cpp commit; do not use them.
- 5 s takes about 2.6 hours. Sampling is the cost (about 159 s per step at 121 frames).
- The patches track one upstream commit (`master-1088-32d516c`, see `patches/base.lock`). Newer upstream versions may need a rebase.
- Unfinished ideas are listed honestly in [`docs/OPEN_WORK.md`](docs/OPEN_WORK.md).

## Prior work

We are not the first to put Wan 2.2 on a small card, and we do not claim to be. As far as we could find, these came before and are the closest:

- **Wan 2.2 5B on a 4 GB GPU, with Turbo (distilled) weights:** the model card of [`hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF`](https://huggingface.co/hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF) says it "is very much usable with an old 4GB GPU", and links a [r/StableDiffusion post](https://www.reddit.com/r/StableDiffusion/comments/1pf7986/i_did_all_this_using_4gb_vram_and_16_gb_ram/) ("4GB VRAM and 16 GB RAM", ComfyUI, 4 steps). We could not open the Reddit post ourselves (access was blocked), so we only know it from the model card.
- **Wan 2.2 14B on a GTX 1050 Ti:** [chimolog.co](https://chimolog.co/bto-gpu-wan22-specs/) (2025-08) reports I2V-A14B Q6_K with a speed-up LoRA at 416x416, 81 frames, about 70 minutes in ComfyUI.
- **ggml CUDA conv3d:** [llama.cpp PR #29137](https://github.com/ggml-org/llama.cpp/pull/29137) by leejet (2026-09-24), with earlier work in [#16948](https://github.com/ggml-org/llama.cpp/pull/16948) and [#17255](https://github.com/ggml-org/llama.cpp/pull/17255). We did not compare our Pascal conv3d against #29137 on a 1050 Ti.
- **Pascal flash-attention in ggml:** ggml already has its own tile kernel that works on Pascal; ours is a hand-written alternative for a few shapes, not a first.

What we could not find, as far as we looked: a recipe that runs the full model on a 4 GB Pascal card with the official 50 steps, 121 frames and no Turbo or step reduction, with the time measured, where every speed-up is checked frame by frame (sha256) to leave the output unchanged. That is what this repository adds. If you know of earlier work we missed, please open an issue and we will add it here.

## License

- **Our patches and scripts:** MIT, Copyright (c) 2026 alexturkey ([`LICENSE`](LICENSE)).
- **stable-diffusion.cpp** (leejet) and **ggml**: MIT. Their license texts, and notices for the other third-party code compiled into the engine, are in [`licenses/`](licenses) and [`THIRD_PARTY.md`](THIRD_PARTY.md). The engine build uses leejet's fork of ggml.
- **Model weights (Wan 2.2 TI2V-5B):** Apache-2.0, and **not in this repository**, only pinned download links. The model card also states usage terms. Verbatim from the Wan2.2-TI2V-5B model card:

  > "We claim no rights over the your generated contents, granting you the freedom to use them while ensuring that your usage complies with the provisions of this license. You are fully accountable for your use of the models, which must not involve sharing any content that violates applicable laws, causes harm to individuals or groups, disseminates personal information intended for harm, spreads misinformation, or targets vulnerable populations."

  So the model owner claims no rights over generated videos, on condition that you follow those terms. Whether that clause adds legal force beyond Apache-2.0, and who owns AI output in your country, we do not know; check for yourself.
- **NVIDIA CUDA runtime DLLs** (cudart, cublas, cublasLt) are NVIDIA's property and are **not under MIT**. They are released as a separate zip (`cudart-cuda12.8-win-x64.zip`), unmodified, under the redistribution terms of the NVIDIA CUDA Toolkit EULA (Attachment A). Please read NVIDIA's [EULA](https://docs.nvidia.com/cuda/eula/index.html).
- **Microsoft Visual C++ runtime:** not included. Install `vc_redist.x64` from Microsoft ([link](https://aka.ms/vs/17/release/vc_redist.x64.exe)).
- The negative prompt is the official one from the Wan 2.2 configuration (`shared_config.py`, Apache-2.0).
- ffmpeg is not included; it is optional and you install it yourself.

This project is not affiliated with Alibaba/Wan-AI, leejet or NVIDIA, and is not an official Wan release. Please label generated videos as AI-generated ([ETHICS.md](ETHICS.md)).
