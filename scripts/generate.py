#!/usr/bin/env python3
"""Generate a Wan 2.2 TI2V-5B video on a 4 GB Pascal GPU with the patched stable-diffusion.cpp.

This runs the exact recipe documented in README.md / AGENTS.md. It passes the same flags that
produced the measured results; it does NOT lock the GPU, does NOT write outside --out-dir and
has no personal paths. Quality settings are fixed on purpose (see "Do not" in AGENTS.md).

Examples (Windows):
  python scripts\\generate.py --models-dir <MODELS_DIR> --sd-cli <BIN_DIR>\\sd-cli.exe --prompt-file my_prompt.txt --frames 49
  python scripts\\generate.py --models-dir <MODELS_DIR> --sd-cli <BIN_DIR>\\sd-cli.exe --prompt "A red fox walking through snow" --frames 121

Expected time on a GTX 1050 Ti 4 GB (patched engine, NVMe model disk, measured):
  17 frames / 20 steps (check) ~ 10 min
  49 frames / 20 steps  (2 s)  ~ 26 min
  121 frames / 50 steps (5 s)  ~ 158 min
Run the 121-frame job detached (see AGENTS.md); do not open a browser or other heavy apps while it runs.
"""
import argparse
import ctypes
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Official Wan 2.2 negative prompt (Wan-AI shared_config sample_neg_prompt). Kept verbatim.
NEGATIVE_PROMPT = '色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走'

MODEL_FILES = {
    "diffusion": "Wan2.2-TI2V-5B-Q8_0.gguf",
    "vae": "Wan2.2_VAE.safetensors",
    "t5": "umt5-xxl-encoder-Q5_K_M.gguf",
}
# Recipe: steps per length. 20 steps is clean at 49 frames; 121 frames needs the official 50 (20 gives a dot-grid pattern).
RECIPE_STEPS = {17: 20, 49: 20, 121: 50}   # 17 frames = quick verification run (~10 min), not a showcase length
SEED = 42


def free_ram_mib():
    """Free physical RAM in MiB on Windows, None elsewhere."""
    if os.name != "nt":
        return None

    class MS(ctypes.Structure):
        _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                    ("avail", ctypes.c_ulonglong), ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong),
                    ("c", ctypes.c_ulonglong), ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong)]
    m = MS()
    m.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return int(m.avail // 2**20)


def build_command(a, out_dir, prompt_file, neg_file):
    models = Path(a.models_dir)

    def fwd(p):
        return str(p).replace("\\", "/")
    return [
        str(a.sd_cli), "-M", "vid_gen",
        "--diffusion-model", fwd(models / MODEL_FILES["diffusion"]),
        "--vae", fwd(models / MODEL_FILES["vae"]),
        "--t5xxl", fwd(models / MODEL_FILES["t5"]),
        "--prompt-file", fwd(prompt_file),
        "--negative-prompt-file", fwd(neg_file),
        "-W", "832", "-H", "480",
        "--video-frames", str(a.frames), "--fps", "24",
        "--steps", str(a.steps),
        "--cfg-scale", "5.0", "--flow-shift", "5.0",
        "--sampling-method", "euler", "--scheduler", "simple",
        "-s", str(a.seed), "--rng", "cpu", "-t", "4",
        "--backend", "te=cpu",
        "--params-backend", "te=disk,diffusion=cpu,vae=cpu",
        "--max-vram", "-1", "--batched-cfg", "off", "--flash-attn", "auto",
        "--vae-tiling", "--vae-tile-size", "128x128", "--vae-tile-overlap", "0.25",
        "--temporal-tiling",
        "--extra-tiling-args", "temporal_tile_frames=4,temporal_decode_frames=1",
        "-v", "-o", fwd(out_dir / "frame_%03d.png"),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", required=True, help="folder with the three model files (see docs/MODELS.md)")
    ap.add_argument("--sd-cli", required=True, help="path to the patched sd-cli.exe (next to its ggml*.dll and CUDA dlls)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prompt", help="prompt text")
    g.add_argument("--prompt-file", help="UTF-8 text file with the prompt")
    ap.add_argument("--negative-prompt-file", help="default: the official Wan 2.2 negative prompt built into this script")
    ap.add_argument("--frames", type=int, choices=sorted(RECIPE_STEPS), default=49,
                    help="17 = quick verification only (0.7 s), 49 = 2 s, 121 = 5 s at 24 fps (default 49)")
    ap.add_argument("--steps", type=int, help="default: recipe (49 frames -> 20, 121 frames -> 50)")
    ap.add_argument("--seed", type=int, default=SEED, help="default 42 (the seed of every measurement in this repo)")
    ap.add_argument("--out-dir", help="default: ./output/<timestamp>_<frames>f")
    ap.add_argument("--no-mp4", action="store_true", help="keep only the PNG frames")
    ap.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg executable (optional; used to join frames into an mp4)")
    a = ap.parse_args()

    recipe = RECIPE_STEPS[a.frames]
    if a.steps is None:
        a.steps = recipe
    elif a.steps < recipe:
        print(f"WARNING: --steps {a.steps} is below the recipe ({recipe}) for {a.frames} frames. "
              "Lower step counts were measured to break quality (see docs/TRIED.md). Continuing as asked.")

    # --- checks before the long run ---
    a.sd_cli = Path(a.sd_cli).resolve()
    if not a.sd_cli.is_file():
        print(f"ERROR: sd-cli not found: {a.sd_cli}")
        return 2
    for f in MODEL_FILES.values():
        if not (Path(a.models_dir) / f).is_file():
            print(f"ERROR: missing model file {Path(a.models_dir) / f} (see docs/MODELS.md)")
            return 2
    ram = free_ram_mib()
    if ram is not None and ram < 6000:
        print(f"WARNING: only {ram} MiB RAM free. The run peaks at ~7.1 GiB process memory (7262 MiB measured at 121 frames); close other programs.")

    out = Path(a.out_dir) if a.out_dir else Path("output") / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{a.frames}f"
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    prompt_file = out / "prompt.txt"
    if a.prompt_file:
        shutil.copyfile(a.prompt_file, prompt_file)
    else:
        prompt_file.write_text(a.prompt, encoding="utf-8")
    neg_file = out / "negative_prompt.txt"
    if a.negative_prompt_file:
        shutil.copyfile(a.negative_prompt_file, neg_file)
    else:
        neg_file.write_text(NEGATIVE_PROMPT, encoding="utf-8")

    cmd = build_command(a, out, prompt_file, neg_file)
    (out / "command.txt").write_text(subprocess.list2cmdline(cmd) + "\n", encoding="utf-8")
    env = dict(os.environ)
    env["PATH"] = str(a.sd_cli.parent) + os.pathsep + env.get("PATH", "")   # engine dlls next to the exe
    env.pop("WAN_A3_ORIG", None)   # make sure the patched attention kernel is active

    print(f"frames={a.frames} steps={a.steps} seed={a.seed} -> {out}")
    print("Started. Expected: 17 frames ~10 min, 49 frames ~26 min, 121 frames ~158 min on a GTX 1050 Ti. Log: " + str(out / "log.txt"))
    t0 = time.time()
    with open(out / "log.txt", "w", encoding="utf-8", errors="replace") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            rc = p.wait()
        except KeyboardInterrupt:
            p.terminate()
            print("Interrupted; the run cannot resume, start again.")
            return 130
    secs = round(time.time() - t0)
    frames = sorted(out.glob("frame_*.png"))
    print(f"sd-cli exit code {rc}, {secs} s, {len(frames)} frame files")
    if rc != 0 or len(frames) != a.frames:
        print(f"FAILED: expected {a.frames} frames. Read {out / 'log.txt'} and the troubleshooting table in AGENTS.md.")
        return 1

    if not a.no_mp4:
        ff = shutil.which(a.ffmpeg)
        if ff:
            mp4 = out / "video.mp4"
            r = subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", "24", "-i", str(out / "frame_%03d.png"),
                                "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(mp4)])
            print(f"mp4: {mp4}" if r.returncode == 0 else "ffmpeg failed; the PNG frames are intact.")
        else:
            print("ffmpeg not found; PNG frames are in the output folder (install ffmpeg to get an mp4).")
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
