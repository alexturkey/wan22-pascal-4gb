# VAE decode on a 4 GB Pascal card

The Wan2.2 VAE decode is a stack of 3D convolutions. On a GTX 1050 Ti (sm_61, no tensor cores, 4 GB) it is the
second-largest phase after sampling (about 13% of a 121-frame run: ~1433 s of ~10980 s). Two patches speed it up
and shrink its memory. **Both are bit-identical to the unpatched engine**: same seed, same frames, byte for byte.

Base: stable-diffusion.cpp `32d516c0197ed5ca31305b8575e14eb1451fad33` (ggml submodule `d803c238f679...`). Both are MIT.

## 1. Patch 0001 (`0001-ggml-cuda-conv3d-simt-implicit-gemm.patch`): Pascal conv3d kernel

What the stock kernel does: an implicit-GEMM `conv3d` (64x64 output tile, 128 threads, split-K) written for tensor
cores; on sm_61 the "no MMA" path converts half to float inside the inner loop.

What the patch changes (a new kernel `conv3d_implicit_gemm_f16_simt<KW,KH,KD>`, used for 3x3x3, 1x1x3, 1x1x1 and a generic fallback):
- Same tile (64x64), same 128 threads, same grid and split-K, **same accumulation order** (k ascending, FMA, f32 accumulate,
  then split-K partial sums in order). This is what makes it bit-identical.
- Shared memory holds f32: the half->float conversion happens once at load time, not in the inner loop.
- k-major layout so shared-memory reads are 128-bit (LDS.128).
- Global loads for the next tile are prefetched into registers; the k -> input-offset table is computed once per tile.
- `GGML_CUDA_CONV3D_OLD=1` selects the stock kernel (A/B test, rollback).
- No `--use_fast_math`: default FMA contraction is part of the bit-identity contract.

Measured (same seed, only the kernel changed, `ggml-cuda.dll` swapped):
- Micro benchmark: 15/15 VAE conv layers bit-identical, 1.2-1.7x per layer.
- 17 frames: VAE 266.5 s -> 205.4 s (**-23%**), total 696.7 s -> 635.6 s, 17/17 frames byte-identical to the unpatched run.
- 121 frames: VAE 1865 s (unpatched) -> 1433 s (**-23%**), 121/121 frames byte-identical (the 1433 s run used 20 sampling steps; a 50-step run took 1438 s; the final recipe run with all patches 1435 s; the sampling step count does not affect VAE time, so the 5 s spread is run-to-run noise).

## 2. Patch 0004 (`0004-sdcpp-wan-vae-resample-kd1.patch`): Resample as KD=1 conv3d (`Conv2dKd1`)

The VAE up/down-sample blocks use a 3x3 `Conv2d` per frame, which ggml runs as im2col (f16) plus a float matmul, i.e. a large
temporary buffer. `Conv2dKd1` runs the same convolution as a KD=1 conv3d with the kernel above:
input `[W,H,C,T]` is reinterpreted as `[W,H,1,T*C]` (no copy), weight `[KW,KH,IC,OC]` as `[KW,KH,1,IC*OC]`; the bias is added
afterwards. If any precondition fails (weight adapter, circular padding, scale, dilation, non-f16/f32 weight, wrong channel count)
it falls back to `Conv2d::forward`. `SD_WAN_RESAMPLE_CONV3D=0` disables it.

Honest result: **no speed gain** (VAE 205.4 s -> 204.0 s, within noise), because the stock im2col + cuBLAS path was already fast.
The gain is memory: the `wan_vae` compute buffer drops **370.4 MB -> 338.4 MB (-32 MB)**, 17/17 frames byte-identical.
On a 4 GB card those 32 MB matter, so the patch stays in the recipe.

## 3. Why these tile settings

```
--vae-tiling --vae-tile-size 128x128 --vae-tile-overlap 0.25
--temporal-tiling --extra-tiling-args "temporal_tile_frames=4,temporal_decode_frames=1"
```
- **128x128 pixel tiles (8x8 latent):** the largest that fits. Measured compute buffers: 8x8 latent -> 475 MB (first chunk) / 503 MB (second);
  12x9 latent (192x144 px) -> 625 MB / ~764 MB. With the VAE weights (1059 MB) resident, only ~1578 MB of device memory is free,
  leaving ~520 MB for compute. 128x128 fits with ~3% margin; 192x144 runs out of memory and the engine silently drops to 96x64 tiles,
  which is slower (VAE 356 s vs 266 s) and gives a different (non-baseline) tiling. Do not enlarge the tile.
- **overlap 0.25:** tile blending width; part of the reference recipe, kept so frames stay comparable with the baseline.
  Changing it changes the output.
- **temporal_tile_frames=4, temporal_decode_frames=1:** decodes the time axis in small chunks so the second-chunk buffer stays small.
- `--params-backend vae=cpu`: the VAE weights are prepared on the CPU and uploaded once; VRAM stays ~2475 MiB during decode.
- Do not replace the decoder with a tiny autoencoder (TAE): quality loss. Do not go back to im2col + cuBLAS for conv3d: VAE 140 s -> 360 s in a test.

## 4. Bit-identity and how to check it

- The engine is deterministic: two identical runs give 17/17 identical frames.
- Kernel level: a micro benchmark compares old and new kernels per layer (15 layers).
- Pipeline level: same seed and prompt, (a) patched, (b) `GGML_CUDA_CONV3D_OLD=1 SD_WAN_RESAMPLE_CONV3D=0`; compare per-frame SHA-256
  (`scripts/verify_frames.py`). Measured: 17/17, 49/49 and 121/121 frames equal to the unpatched engine.
- If something breaks, set `GGML_CUDA_CONV3D_OLD=1` first (kernel suspect), then `SD_WAN_RESAMPLE_CONV3D=0` (resample suspect).
  If the output changes with a switch, the patch is at fault; if not, look elsewhere.

## 5. Limits

Measured on one card (GTX 1050 Ti 4 GB), Windows, CUDA 12.8, one prompt family, one seed. The kernel share of the VAE (~86-90%) is
computed, not profiled. Open work (not applied, estimates only): a register-blocked tile for the 3x3x3 case and a host-gap
reduction (see `OPEN_WORK.md`).
