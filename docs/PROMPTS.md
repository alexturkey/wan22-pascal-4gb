# Prompts and fixed settings

All numbers below were measured on one machine (GTX 1050 Ti 4 GB, Windows, CUDA 12.8) with **one prompt and one
seed (42)**. Other prompts may need other step counts. Treat the recipe as a tested point, not a law.

## Positive prompt

Plain English, concrete, camera-aware. Two prompts were used.

Short:

```
A red fox walking through fresh snow in a pine forest at golden hour, cinematic lighting, shallow depth of field
```

Detailed (written after the short prompt gave a clip where the fox was in frame only for the last half second):

```
Close-up shot of a red fox standing in fresh snow in a pine forest at golden hour. The fox fills the center of the frame, facing the camera at a slight angle. Its face is in sharp focus: bright amber eyes with clear catchlights, a black wet nose, white muzzle fur and long whiskers, thick orange fur with fine individual hairs, tall pointed ears with black tips. The fox slowly turns its head toward the camera and blinks, breath steaming in the cold air. Warm low sunlight from the side rims its fur with gold. The background is softly blurred pine trunks and snow; nothing blocks the view of the fox. Cinematic, realistic wildlife documentary footage, steady camera.
```

Lesson: say where the subject is in the frame, what moves, and what must not block the view.
Pass a prompt with `--prompt-file`, saved as UTF-8 without BOM.

## Negative prompt: the official Chinese one

We use the negative prompt from the official Wan2.2 configuration, unchanged:
`wan/configs/shared_config.py`, field `sample_neg_prompt`, in <https://github.com/Wan-Video/Wan2.2>
(Apache-2.0, Copyright Alibaba Wan Team). Attribution is also in [`THIRD_PARTY.md`](../THIRD_PARTY.md).

```
色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走
```

Why: the model is tuned with this text. Keep the file UTF-8 **without BOM** (the first character is the Chinese
character for "color", bytes `E8 89 B2`); a BOM or a wrong code page silently changes the prompt.
Pass it with `--negative-prompt-file`.

## Fixed settings and why

| Setting | Value | Reason |
|---|---|---|
| Resolution | 832x480 | Must be a multiple of 32 (VAE stride 16 x patch 2); 480x272 is invalid |
| FPS | 24 | Official TI2V-5B config (`sample_fps = 24`) |
| Frames | 49 (2 s) or 121 (5 s) | 121 is the official `frame_num` of this model |
| Steps | 20 for 49 frames, **50 for 121 frames** | See below |
| CFG | 5.0 | Official `sample_guide_scale` |
| Flow shift | 5.0 | Official `sample_shift`; the sd.cpp default of 3 is wrong for this model |
| Sampler / scheduler | euler / simple | Used for all reference runs |
| Seed | 42, `--rng cpu` | Same seed gave byte-identical frames in our repeated runs |

On 832x480 and the shift change: the first runs used 512x288 and shift 3 and showed oversaturation and colored
bands; moving to 832x480 and shift 5 fixed it. Both changed at once, so we cannot say which one did it alone.

### Why 50 steps for 121 frames

The official config uses `sample_steps = 50`. At 20 steps, 121 frames showed a dot-grid (net-like) artifact; at
50 steps the same prompt and seed were clean. This is not caused by our patches: the unpatched upstream engine
produced byte-identical frames at 20 steps, artifact included, so it comes from the sequence length.
At 49 frames, 20 steps was clean. We did not test 30 or 40 steps for 121 frames; we simply use the official 50.
Measured on the reference machine: about 158 minutes for 5 s (121 frames, 50 steps) with the patched engine.
Limits: one prompt, one seed, one card.

### What is deliberately not in the recipe

No step skipping, no caching shortcuts (for example sd.cpp's easycache), no lower precision, no smaller
resolution. They are approximate: easycache gave PSNR of 24-37 dB against the reference frames, i.e. not the same
frames, with softer fur detail in the worst regions. The rule of this project is that a speed-up must give
byte-identical frames (or be proven equal in quality frame by frame) or it is not accepted; see `docs/TRIED.md`.
