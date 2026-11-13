# Reference runs: exact commands

Three reference runs. Each list (`frames_*.sha256`, `sha256sum` format, one PNG per line) is the SHA-256 of every
decoded frame. The same hashes were produced by earlier (less patched or unpatched) engines and by the final patched engine, so they
show that the patches change speed only, never pixels.

Scope of the claim (measured, not assumed): one prompt, one seed (42), one card (GTX 1050 Ti 4 GB, sm_61),
Windows, CUDA 12.8 build, MSVC. A different compiler, flag set, GPU model or driver may change bytes; re-run the check.

Placeholders used in every command:

| Placeholder | Meaning |
|---|---|
| `<ENGINE_DIR>` | folder holding the patched `sd-cli.exe` and its DLLs |
| `<MODELS_DIR>` | folder with the three model files (see `docs/MODELS.md`) |
| `<PROMPT_FILE>` | the fox prompt, a 112-byte text file (see below) |
| `<NEGATIVE_PROMPT_FILE>` | the official Wan negative prompt, 403 bytes (see below) |
| `<OUT_DIR>` | empty output folder; frames are written as `frame_000.png` ... |

Prompt files (so you can check you have the same bytes):

| File | SHA-256 | Text |
|---|---|---|
| fox prompt (originally `tilki.txt`) | `b7633e1eca6748796ace0fe5460a2162c2fa7d1f50e8d555899867a8bef83123` | `A red fox walking through fresh snow in a pine forest at golden hour, cinematic lighting, shallow depth of field` |
| negative prompt (the text in `docs/PROMPTS.md`, section "Negative prompt") | `ce96e0324e4b54ce4b6e867f669ca520952e1a34cc116543516b1897f0d3c47e` | the official Chinese negative prompt from Alibaba's Wan config, UTF-8 |

Common arguments (all three runs):

```
-M vid_gen --diffusion-model <MODELS_DIR>/Wan2.2-TI2V-5B-Q8_0.gguf --vae <MODELS_DIR>/Wan2.2_VAE.safetensors
--t5xxl <MODELS_DIR>/umt5-xxl-encoder-Q5_K_M.gguf --prompt-file <PROMPT_FILE> --negative-prompt-file <NEGATIVE_PROMPT_FILE>
-W 832 -H 480 --video-frames <N> --fps 24 --steps <S> --cfg-scale 5.0 --flow-shift 5.0
--sampling-method euler --scheduler simple -s 42 --rng cpu -t 4 --backend te=cpu
--params-backend te=disk,diffusion=cpu,vae=cpu --max-vram -1 --batched-cfg off --flash-attn auto
--vae-tiling --vae-tile-size 128x128 --vae-tile-overlap 0.25 --temporal-tiling
--extra-tiling-args temporal_tile_frames=4,temporal_decode_frames=1 -v -o <OUT_DIR>/frame_%03d.png
```

## 1. 17 frames, 20 steps  (`frames_17.sha256`, 17 frames)

```
<ENGINE_DIR>/sd-cli.exe <common arguments> with N=17, S=20
```
Recorded with the engine that had the Q8_0 matmul tile patch (MMQ I=128). Identical to the unpatched engine (17/17 frames
byte-equal). Sampling 366.1 s unpatched vs 324.8 s patched. Use this as the quick smoke test after any rebuild.

## 2. 49 frames (2 s), 20 steps  (`frames_49.sha256`, 49 frames)

```
<ENGINE_DIR>/sd-cli.exe <common arguments> with N=49, S=20
```
Recorded with the same engine as run 1. Identical to the first 2 s run, made before any patch existed (49/49 frames byte-equal).
Sampling 1122 s -> 1016 s.

## 3. 121 frames (5 s), 50 steps  (`frames_121_50steps.sha256`, 121 frames)

```
<ENGINE_DIR>/sd-cli.exe <common arguments> with N=121, S=50
```
Recorded with the final engine (all four patches). Identical to the same run made with only the two VAE patches (121/121 frames
byte-equal; those patches were separately shown identical to the unpatched engine at 121 frames/20 steps).
Total 10981 s -> 9472 s (about 183 min -> 158 min). 20 steps is NOT enough at this length (see `docs/TRIED.md`).

Verify a finished run:

```
python scripts/verify_frames.py <OUT_DIR> tests/reference/frames_17.sha256
```
