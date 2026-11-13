# Models

Everything here is pinned in [`models.lock.json`](../models.lock.json) (repo, commit, path, size, sha256).
No weights are stored in this repository; you download them from Hugging Face.

| File | Role | Size | Source (pinned commit) | License |
|---|---|---|---|---|
| `Wan2.2-TI2V-5B-Q8_0.gguf` | diffusion model, Q8_0 | 5,400,179,040 B | `QuantStack/Wan2.2-TI2V-5B-GGUF` @ `57437632ddd0` | Apache-2.0 |
| `Wan2.2_VAE.safetensors` | VAE | 1,409,400,960 B | same repo, `VAE/` folder | Apache-2.0 |
| `umt5-xxl-encoder-Q5_K_M.gguf` | text encoder, Q5_K_M | 4,145,878,880 B | `city96/umt5-xxl-encoder-gguf` @ `b535255bee98` | Apache-2.0 |

Total about 10.9 GB. Put them on a fast disk (NVMe). On a spinning disk the first sampling step took 329 s
because of scattered reads; the same files on NVMe did not show this. Do not download or write to the model
disk while a generation is running.

## Download

Use the pinned URLs from `models.lock.json` (they contain the commit, not `main`), for example:

```
curl -L -C - -o <MODELS_DIR>/Wan2.2-TI2V-5B-Q8_0.gguf https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF/resolve/57437632ddd08bdcbd1508c866aa22e126ed51d2/Wan2.2-TI2V-5B-Q8_0.gguf
```

`huggingface-cli download <repo> <path> --revision <commit> --local-dir <MODELS_DIR>` also works. The VAE lives in
the `VAE/` sub-folder of the repo; save it as a plain `Wan2.2_VAE.safetensors` in `<MODELS_DIR>`. The files are
large, so use a client that can resume (`curl -C -`).

## Verify (required)

Compare size and sha256 with `models.lock.json`. Windows: `certutil -hashfile <file> SHA256`.
Linux or Git Bash: `sha256sum <file>`. Expected values:

```
57bece983817ab2f957546683bb670f13be7d99022d45674840cd999a050ea8f  Wan2.2-TI2V-5B-Q8_0.gguf
e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156  Wan2.2_VAE.safetensors
eaea358bb438c5d211721a4feecc162000e3636e9cb96f51e216f1f44ebd12ce  umt5-xxl-encoder-Q5_K_M.gguf
```

Why it matters: the claim "same seed gives the same bytes" (see `tests/reference`) only holds for these exact
files. A different quantization or a changed upstream file gives different frames, and you will not know why.

## Why these quantizations

- **DiT Q8_0.** On a 4 GB card the weights stay in system RAM and are streamed to the GPU
  (`--params-backend diffusion=cpu`), so VRAM does not decide the choice; quality and RAM do. Q8_0 is the
  highest-quality quantization on that path, and this project does not trade quality for speed. Measured peak
  VRAM was 2475-2759 MiB (2.4-2.7 GiB) for the 832x480 recipe. Keep 8 GB or more of RAM free (sd-cli peaked at 7262 MiB, about 7.1 GiB, at 121 frames).
- **Text encoder Q5_K_M (4.1 GB).** It runs on the CPU (`--backend te=cpu`) and is loaded from disk
  (`te=disk`), so it never competes with the DiT for VRAM.
- **VAE as safetensors.** sd.cpp reads it directly (`--vae`).

## Why not Turbo

Not recommended and not part of the recipe. We tried `hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF` (Q8_0 and Q4_K_M
files were downloaded; the Q8_0 was run): **with the stable-diffusion.cpp commit used here (master-1088-32d516c)
the Turbo output was broken** (abstract texture instead of the scene). Switching flash attention off, or
conv-direct off, gave the same fault, and the base 5B model produced the correct scene on the same engine, so the
engine and VAE are fine. This says nothing about Turbo on other or newer sd.cpp builds; we did not test them.

Its license was not verified in this work, so we make no license statement about it.

## License notes

The model cards list Apache-2.0 (Wan2.2: <https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B>; UMT5-XXL:
<https://huggingface.co/google/umt5-xxl>). The QuantStack card also says the original usage restrictions of the
base model still apply. Read the model owners' terms yourself before use; this repository gives no legal advice.
See also [`THIRD_PARTY.md`](../THIRD_PARTY.md).
