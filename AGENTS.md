# AGENTS.md — install and verify for an AI coding agent (Claude Code, Codex, Cursor...)

You are setting up **Wan 2.2 text-to-video on a Windows 10/11 PC with an NVIDIA Pascal GPU (4 GB VRAM; only the GTX 1050 Ti was measured)**.
Follow the steps in order. Each step has **Command**, **Expected** and **Why**. Do not skip a check; if an
expectation fails, stop and use the troubleshooting table at the end instead of improvising.
User-facing messages may be in the user's language; commands are language-neutral.

## Hard rules (do not do these, with reasons)

| Do not | Why (measured) |
|---|---|
| Lower `--steps`, or use fewer steps "for speed" | 121 frames at 20 steps gives a dot-grid pattern over the picture (stock engine too, byte for byte). 121 frames needs 50 steps. 49 frames is clean at 20. |
| Enable EasyCache / any step-skipping or caching (`--cache-mode easycache` and the other `--cache-mode` values) | Approximate. On 49 frames the fox's face went blurry with ghosting; on 17 frames the worst region fell to 28.9 dB PSNR even though the whole-frame score looked fine. This recipe promises identical pixels. |
| Use Turbo / distilled weights (`Wan2_2-TI2V-5B-Turbo-*`) | Broken abstract textures with this engine commit (also fails on a plain flash-attention-off and conv-direct-off control). Not recommended with this sd.cpp commit. |
| Use a TAE / tiny VAE decoder | Visible quality loss; the full VAE with 128x128 tiles is the recipe. |
| Use VAE tiles larger than 128x128 | 192x144 and 192x192 run out of VRAM on 4 GB (the engine silently drops to 96x64 and decoding gets slower, or aborts). |
| Use the Vulkan backend | Caused a Windows blue screen (0x10E) on the test machine. |
| Use `--mmap` | Scattered reads from disk are very slow. |
| Put the model files on a spinning disk | First sampling step took 329 s there; NVMe removes it. |
| Open a browser or other heavy program during a run | Free RAM dropped below 2.5 GB and a guard killed the run in the VAE stage. The engine process alone peaks near 7.1 GiB (7262 MiB measured). |
| Run two generations at the same time | One 4 GB GPU; the second job would run out of VRAM or slow both. |
| Run the 121-frame job attached to a short-lived console or tool call | It needs about 158 minutes. Start it detached (see step 6) or it will be killed. |
| Change compiler, flags or GPU and then claim bit-identity | The identity was measured on one setup. Re-run step 7 after any change. |
| Change the patch files' line endings | `patches/*.patch` are LF. CRLF breaks `git apply`. |
| Claim results for the 14B models, Linux or Apple Silicon | Not measured. |

## 0. Prerequisites

| Need | Check command | Expected | If missing |
|---|---|---|---|
| NVIDIA GPU, 4 GB or more, Pascal or newer | `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader` | e.g. `NVIDIA GeForce GTX 1050 Ti, 4096 MiB, 5xx.xx` | No NVIDIA GPU: stop. This recipe is CUDA only. |
| Driver supports CUDA 12.8 | `nvidia-smi` and read "CUDA Version" in the header | `12.8` or higher | Update the NVIDIA driver (needs the user). Note: CUDA 13 toolkits dropped Pascal; only build with 12.8. |
| Git | `git --version` | `git version 2.x` | `winget install Git.Git` |
| Python 3.10+ on PATH | `python --version` | `Python 3.1x` | `winget install Python.Python.3.12` |
| Microsoft Visual C++ runtime (x64) | `Test-Path $env:WINDIR\System32\vcruntime140_1.dll` | `True` | Install `vc_redist.x64.exe` (step 3 has the link). |
| curl and tar | `curl.exe --version` | version line | Built into Windows 10 1803+ |
| Free disk | `fsutil volume diskfree <drive>:` | models 11 GB + engine 1 GB + output (121 PNG frames, a few hundred MB) | Free space or pick another drive |
| Free RAM | `powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,1)"` | 8 or more (GB) | Close programs. If still low, stop: the run was measured with about 10 GB free at start and a 3 GB low point. |
| Models on NVMe | `powershell -NoProfile -Command "Get-PhysicalDisk \| Select FriendlyName,MediaType"` | the model drive is `SSD`/NVMe | Warn the user: sampling start-up will be much slower on a spinning disk. |
| ffmpeg (optional) | `ffmpeg -version` | version line | Without it you get PNG frames only. `winget install Gyan.FFmpeg` |
| Build only (path B): Visual Studio 2022 Build Tools with C++ workload and CMake, CUDA Toolkit 12.8 | see `docs/BUILD.md` | – | Only needed if no prebuilt engine is available. |

## 1. Get the repository

Command:
```powershell
git clone https://github.com/alexturkey/wan22-pascal-4gb.git wan22-pascal-4gb
cd wan22-pascal-4gb
```
Expected: folders `patches`, `scripts`, `tests`, `docs`, and `models.lock.json`.
Why: the recipe, hashes and scripts live here. Keep the path short and free of non-ASCII characters.

## 2. Download the models and verify them

Command (`$M` is your models folder, ideally on NVMe; the lock file pins Hugging Face commits, not `main`):
```powershell
# Replace <MODELS_DIR> (and <BIN_DIR> below) with real folders, for example D:\models and D:\bin.
$M = "<MODELS_DIR>"
New-Item -ItemType Directory -Force $M | Out-Null
$lock = Get-Content models.lock.json -Raw | ConvertFrom-Json
foreach ($f in $lock.files) {
  $dst = Join-Path $M $f.name
  curl.exe -L -C - -o $dst $f.url
  $h = (Get-FileHash $dst -Algorithm SHA256).Hash.ToLower()
  if ($h -eq $f.sha256) { "OK       $($f.name)" } else { "MISMATCH $($f.name) $h" }
}
```
Expected: three lines `OK  ...` for `Wan2.2-TI2V-5B-Q8_0.gguf` (5,400,179,040 B), `Wan2.2_VAE.safetensors` (1,409,400,960 B), `umt5-xxl-encoder-Q5_K_M.gguf` (4,145,878,880 B). Total about 10.9 GB; takes 20-60 minutes depending on the line.
Why: a truncated or different file gives silently different or broken video. `-C -` resumes an interrupted download. Details and licenses: `docs/MODELS.md`. Do not download to the model disk while a generation is running.

## 3. Get the engine

**Path A, prebuilt (no compiler), recommended**: use the zips on the Releases page (https://github.com/alexturkey/wan22-pascal-4gb/releases/tag/v0.1.0).
Command:
```powershell
curl.exe -L -o engine.zip https://github.com/alexturkey/wan22-pascal-4gb/releases/download/v0.1.0/wan22-pascal-4gb-v0.1.0-win-x64-cuda12.8-sm61.zip
curl.exe -L -o cudart.zip https://github.com/alexturkey/wan22-pascal-4gb/releases/download/v0.1.0/cudart-cuda12.8-win-x64.zip
(Get-FileHash engine.zip -Algorithm SHA256).Hash.ToLower()
(Get-FileHash cudart.zip -Algorithm SHA256).Hash.ToLower()
Expand-Archive engine.zip -DestinationPath <BIN_DIR>
Expand-Archive cudart.zip -DestinationPath <BIN_DIR> -Force
```
Also install the Microsoft Visual C++ runtime if the machine lacks it: `curl.exe -L -o vc_redist.x64.exe https://aka.ms/vs/17/release/vc_redist.x64.exe` then run it (we do not ship it).
Expected: the engine zip hash is `e23d53eeab5fbe8945db50e927fa8dcdefe8664b85b1ef522c4bc71f94e7f112` and the cudart zip hash is `a17da465766934bef0654f4e1a75ce7ad973ac18ab68f972dd111ccf74165377` (also in `SHA256SUMS.txt` on the release page; if they differ, stop and ask the user); `<BIN_DIR>\sd-cli.exe`, `ggml*.dll` and `cudart64_12.dll` exist.
Why: the DLLs in the engine zip carry our patches; a different build may change bytes. NVIDIA's CUDA runtime DLLs (cudart, cublas, cublasLt) are NVIDIA's property, so they are in their own zip, unmodified, under NVIDIA's EULA (Attachment A), not under our MIT license.

**Path B, build from source**: follow `docs/BUILD.md` (clone upstream at the commit in `patches/base.lock`, `git apply --check` then apply `patches/*.patch`, build with `scripts\build_windows.cmd` in a short neutral path such as `C:\b\w22`).
Expected: a `sd-cli.exe` with `ggml-cuda.dll` next to it, build log without errors.
Why: the four patches are the speed. Without them the recipe still works but takes more time (measured: patched runs took 13.7% to 19% less, depending on length; 5 s: -13.7%, 2 s: -19%).

## 4. Check that the engine sees the GPU

Command: `<BIN_DIR>\sd-cli.exe --help`
Expected: usage text, exit code 0 (no "dll not found" dialog).
Why: a missing CUDA DLL shows up here, in seconds, instead of after a 10 minute run. If it fails, step 3 (cudart zip) is the usual cause.

## 5. First run: the 17-frame check (about 10 minutes)

Command:
```powershell
python scripts\generate.py --models-dir <MODELS_DIR> --sd-cli <BIN_DIR>\sd-cli.exe `
  --prompt "A red fox walking through fresh snow in a pine forest at golden hour, cinematic lighting, shallow depth of field" `
  --frames 17 --out-dir output\check17
```
(The script writes this text, 112 bytes without trailing newline, to `output\check17\prompt.txt`; its sha256 must equal the fox prompt hash in `tests/reference/README.md`, otherwise the later hash check is meaningless. The negative prompt is embedded and also written to `negative_prompt.txt`: 403 bytes.)
Expected: console prints `frames=17 steps=20 seed=42`, about 10 minutes later `sd-cli exit code 0 ... 17 frame files`, then `mp4:` if ffmpeg exists. In `output\check17\log.txt` the CUDA device line shows compute capability 6.1 on a GTX 1050 Ti and sampling runs about 15-16 s per step.
Why: shortest run that exercises every patch. If this fails you save 2.6 hours.

## 6. Real runs

2 s clip (49 frames, 20 steps, about 26 minutes; expect 25-35 min depending on thermals and power limit):
```powershell
python scripts\generate.py --models-dir <MODELS_DIR> --sd-cli <BIN_DIR>\sd-cli.exe --prompt-file my_prompt.txt --frames 49
```
5 s clip (121 frames, 50 steps, about 158 minutes), **detached and hidden**:
```powershell
Start-Process -WindowStyle Hidden -FilePath python -ArgumentList 'scripts\generate.py','--models-dir','<MODELS_DIR>','--sd-cli','<BIN_DIR>\sd-cli.exe','--prompt-file','my_prompt.txt','--frames','121','--out-dir','output\five_sec'
```
Expected: `output\<run>\frame_000.png ...` (49 or 121 files), `video.mp4`, `log.txt`, `command.txt`. Progress is the step counter in `log.txt` (`tail`/`Get-Content -Wait`). 121 frames: about 159 s per step, then 20-25 minutes of VAE decoding. Peak VRAM 2.4-2.7 GiB (2475-2759 MiB measured).
Why: the script passes the exact flag set that was measured and picks the recipe step count. A tool call or shell with a timeout under about 30 minutes will kill an attached 121-frame job. There is no resume: an interrupted run starts over. To stop cleanly, end the `sd-cli.exe` process; do not leave orphans (`Get-Process sd-cli`).
Prompting: see `docs/PROMPTS.md` (state where the subject is in the frame, what moves, what must not block the view). Do not edit the negative prompt; the script embeds the official one.

## 7. Verify bit-identity (optional but recommended after any rebuild)

Command (fox prompt, seed 42, default settings only):
```powershell
python scripts\verify_frames.py output\check17 tests\reference\frames_17.sha256
```
Expected: exit code 0 and a line saying all 17 frames match. Same for `frames_49.sha256` (49-frame run) and `frames_121_50steps.sha256` (121-frame run).
Why: this proves your build changed speed only, not pixels. On a different GPU model, driver or compiler a mismatch is possible and not necessarily a defect; compare the pictures by eye and report it (see `docs/OPEN_WORK.md`).

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `sd-cli.exe` dialog "cudart64_12.dll not found" | CUDA runtime DLLs missing | Step 3: extract the cudart zip next to `sd-cli.exe` |
| Abstract colorful texture, nothing recognizable | Turbo/distilled weights used | Use `Wan2.2-TI2V-5B-Q8_0.gguf` from `models.lock.json` |
| Washed-out, over-saturated frames | Wrong resolution/shift (512x288, shift 3) or wrong negative prompt | Use the script defaults: 832x480, flow-shift 5, embedded negative prompt |
| Dot-grid pattern over a 5 s clip | 20 steps at 121 frames | Use 50 steps (script default for 121) |
| Out of memory in the VAE stage | Tile larger than 128x128 or other GPU programs | Keep 128x128 tiles; close other GPU apps |
| Run died or was stopped near the end, free RAM very low | Browser or other program started during the run | Re-run alone; keep 8 GB free |
| Very slow first step (minutes) | Models on a spinning disk | Move models to NVMe |
| `git apply` fails | CRLF in patch files or wrong base commit | Check `patches/base.lock`; restore LF endings |
| Frames differ from `tests/reference` | Different build/GPU/driver, other prompt, other seed | Use the fox prompt and seed 42 for the check; rebuild per `docs/BUILD.md`; if it still differs, treat the build as unverified |
| `ffmpeg not found` | Optional dependency | Install ffmpeg or use the PNG frames |

## Maintenance

- Any new patch must pass the bit-identity gate (17, 49 and 121 frames equal the references) before it enters the recipe. Speed claims need before/after timings with the same seed.
- A change that cannot be bit-identical needs a side-by-side visual check by a human and goes under "tried" in `docs/TRIED.md` until accepted.
- Add a `CHANGELOG.md` entry for every recipe or patch change. Keep personal paths and account names out of every file in this repository (`scripts/privacy_scan.py`).

## License (for you, and for what you tell the user)

- Our patches and scripts: MIT, Copyright (c) 2026 alexturkey. stable-diffusion.cpp and ggml: MIT (texts in `licenses/`).
- Wan 2.2 TI2V-5B weights: Apache-2.0, not in this repository. The model card says the owner claims no rights over generated content and that you are accountable for use that follows applicable law and does not cause harm, spread misinformation or target vulnerable populations. Quote it as written in `README.md`; do not paraphrase it into legal advice.
- NVIDIA DLLs: separate zip, NVIDIA EULA, not MIT. Never repackage them into the engine zip. MSVC runtime: not shipped.
- Do not tell the user the result is "official Wan", "NVIDIA/Alibaba approved", "all MIT", "free of any restriction", or that they own the copyright of the videos. Say that generated videos should be labelled AI-generated.
