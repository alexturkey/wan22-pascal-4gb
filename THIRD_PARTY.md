# Third-party material

This repository's own patches and scripts are MIT (see `LICENSE`). Patches apply to upstream code that keeps its
own license; the patched files remain under the upstream license.

| Component | Use | License |
|---|---|---|
| [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (pinned commit, see `patches/base.lock`) | Engine we patch and build | MIT |
| [ggml, leejet fork](https://github.com/leejet/ggml) at `d803c238f679` (submodule of stable-diffusion.cpp) | Tensor library and CUDA kernels we patch | MIT |
| [Wan2.2](https://github.com/Wan-Video/Wan2.2) / [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | Video model (weights not included); the Chinese negative prompt in `docs/PROMPTS.md` is copied from `wan/configs/shared_config.py`, Copyright Alibaba Wan Team | Apache-2.0 |
| [QuantStack/Wan2.2-TI2V-5B-GGUF](https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF) | GGUF conversion and VAE file (not included; downloaded by the user) | Apache-2.0 (per model card; base model terms still apply) |
| [google/umt5-xxl](https://huggingface.co/google/umt5-xxl) and [city96/umt5-xxl-encoder-gguf](https://huggingface.co/city96/umt5-xxl-encoder-gguf) | Text encoder (not included; downloaded by the user) | Apache-2.0 |

Model weights are not part of this repository; see `docs/MODELS.md` and `models.lock.json`.

CUDA runtime and NVIDIA DLLs (`cudart`, `cublas`, `cublasLt`) are not in this repository. The v0.1.0 release ships them
unmodified in a separate zip (`cudart-cuda12.8-win-x64.zip`) under the NVIDIA CUDA EULA, Attachment A; you can also take
them from the CUDA Toolkit 12.8. NVIDIA's license terms apply to them, not our MIT license.

Licenses above are taken from the projects' pages and model cards at the time of writing; check the originals.
