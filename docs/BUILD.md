# Building the patched engine (Windows, CUDA 12.8, Pascal sm_61)

This builds `sd-cli.exe` plus five DLLs (`stable-diffusion.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-cuda.dll`, and the CPU backend `ggml-cpu.dll`)
from upstream stable-diffusion.cpp with this repository's patch series applied. Labels used below:
**measured** (done on the reference machine), **read** (taken from documentation or source, not tested), **estimate**.

If you only want to run Wan 2.2, the prebuilt engine on the Releases page is simpler. Build only if you need to, or if you want to verify the patches yourself.

## 1. What you build

| Piece | Source | Pin (see `patches/base.lock`) |
|---|---|---|
| stable-diffusion.cpp | `https://github.com/leejet/stable-diffusion.cpp` | `32d516c0197ed5ca31305b8575e14eb1451fad33` (tag `master-1088-32d516c`) |
| ggml (git submodule `ggml` of sd.cpp) | `https://github.com/leejet/ggml.git` | `d803c238f67915fb825a9aa4df27b99356d51597` |

The ggml here is **leejet's fork**, the one sd.cpp points at. `ggml-org/ggml` is different code and the patches will not apply to it.

Patch series (`patches/`):

| Patch | Applies in | What |
|---|---|---|
| `0001-ggml-cuda-conv3d-simt-implicit-gemm.patch` | `ggml/` | bit-identical SIMT conv3d kernel for GPUs without tensor cores |
| `0002-ggml-cuda-mmq-q8_0-tile-128.patch` | `ggml/` | one table line: Q8_0 MMQ tile 64 -> 128 on the sm_61 dp4a path |
| `0003-ggml-cuda-fattn-tile-a3.patch` | `ggml/` | hand-written Pascal flash-attention tile kernel (new file `fattn-tile-a3.cuh`) + hooks |
| `0004-sdcpp-wan-vae-resample-kd1.patch` | repo root | Wan VAE resample convolutions as KD=1 conv3d (less memory) |

Details of each: [CUDA_KERNELS.md](CUDA_KERNELS.md), [VAE.md](VAE.md).

## 2. Prerequisites

| Need | Version proven | How to check | Note |
|---|---|---|---|
| Windows 10/11 x64 | Windows 10 (**measured**) | `winver` | |
| Visual Studio 2022 Build Tools, workload "Desktop development with C++" incl. "C++ CMake tools for Windows" | MSVC 14.44.35207 (`cl` 19.44.35217), Windows SDK 10.0.26100, CMake 3.31.6, Ninja 1.12.1 (**measured**) | `cl` in the "x64 Native Tools" prompt | The script finds VS through `vswhere`. Other VS 2022 minor versions are **untested**. |
| CUDA Toolkit 12.x | 12.8.93 (**measured**) | `nvcc --version` | Do not use CUDA 13: it dropped Pascal (**read**). Set `CUDA_PATH` to the toolkit root. |
| Git for Windows | 2.51 (**measured**) | `git --version` | |
| Free disk | the build tree was about 0.5 GB (**measured**) | | Use a short path such as `C:\b\w22` |
| Free RAM | 6 GB or more is comfortable at `-j 2` (**estimate**) | | CUDA template files are heavy; do not raise `-j` on a small PC |

No GPU is needed to *build*. Running needs an NVIDIA Pascal-class card with a driver that supports CUDA 12.8.

## 3. Steps

Run in a normal Command Prompt (the build script loads the Visual Studio environment itself).

```bat
rem 1. Clone upstream at the pinned commits and apply the patches (needs internet)
patches\apply_patches.cmd C:\b\w22

rem 2. Point CUDA_PATH at your CUDA 12.x toolkit, then build
set "CUDA_PATH=<your CUDA 12.8 directory>"
scripts\build_windows.cmd C:\b\w22 2
```

Expected: step 1 prints `== check ==`, `== apply ==`, `OK: patched tree in C:\b\w22`. Step 2 configures with Ninja, compiles 300+ targets
at below-normal priority with 2 jobs, and ends with `OK: C:\b\w22\dist`. Result in `C:\b\w22\dist\`:
`sd-cli.exe`, `stable-diffusion.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-cpu.dll`, `ggml-cuda.dll`, `SHA256SUMS.txt`.

Why a short folder such as `C:\b\w22`: source paths are embedded in the binaries by `__FILE__` (assertions, CUDA error messages).
A short, neutral root keeps long paths and personal folder names out of the files you may share (**measured** on the earlier build: the embedded paths were project folders, no user name).

`apply_patches.sh` does the same for Git Bash / WSL checkouts (the build itself is Windows-only).

### Compiler and CMake flags (what the script passes)

```
-G Ninja -DCMAKE_BUILD_TYPE=Release
-DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_CUDA_COMPILER=<CUDA_PATH>/bin/nvcc.exe
-DCMAKE_CUDA_FLAGS="-Xcudafe --diag_suppress=177 -Xcudafe --diag_suppress=550"
-DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DSD_BUILD_SHARED_LIBS=ON -DSD_BUILD_SHARED_GGML_LIB=ON
-DSD_WEBP=OFF -DSD_WEBM=OFF -DSD_BUILD_EXAMPLES=ON -DSD_CUDA_CUTLASS_PATH=
targets: sd-cli stable-diffusion ggml ggml-base ggml-cpu ggml-cuda
```

- `CMAKE_CUDA_ARCHITECTURES=61`: the GTX 1050 Ti is compute capability 6.1 (Pascal). The patched kernels target this exact architecture; other architectures get no benefit and are untested (**read** from the kernel design; **not measured** elsewhere). Do not add `native` or other architectures to "make it more compatible": you would be testing a different binary.
- `GGML_NATIVE=OFF`: no host-CPU-specific instructions, so the DLLs run on other PCs. `GGML_BACKEND_DL=ON`: CUDA and CPU backends are separate DLLs loaded at run time (that is why `ggml-cuda.dll` must sit next to `sd-cli.exe`).
- `SD_WEBP/SD_WEBM=OFF`: those submodules are not fetched. Only the `ggml` submodule is initialised. The reference build ran with them off (49- and 121-frame runs worked, **measured**).
- `SD_CUDA_CUTLASS_PATH=` empty: CUTLASS is not used.
- Release type: the speed numbers in the README were taken from Release builds only.

## 4. Why `core.autocrlf=false`

The patches are LF files and contain whole-file context lines. On Windows, Git's default (`core.autocrlf=true`) checks out CRLF files, then `git apply` either fails
("patch does not apply") or, with `--ignore-whitespace`, silently produces CRLF sources. Different line endings do not change the compiled code in most cases,
but they change the source bytes and make "my tree equals the reference tree" impossible to prove. `apply_patches.cmd` therefore clones with `-c core.autocrlf=false` and also sets it inside the repository and the ggml submodule.
`patches/.gitattributes` marks `*.patch` as `-text` for the same reason. If you copy the patches through an editor or archive tool that converts line endings, re-check with `git apply --check`.

In the earlier reference tree, `mmq-config-pascal-dp4a.cuh` was LF while its neighbours were CRLF, which made a plain `diff` show 546 changed lines for a one-line change. The pinned patch is made against LF blobs (**measured**).

## 5. Verify the tree and the build

**Source tree identity (measured).** After `apply_patches.cmd`, the patched files in a clean clone are byte-identical to the files the patches were generated from:
`conv3d.cu` `c2c9868b...`, `mmq-config-pascal-dp4a.cuh` `cdfb638d...`, `fattn-common.cuh` `03f4a3d0...`, `fattn-tile.cuh` `9b94509f...`, `fattn-tile-a3.cuh` `60f39231...`, `wan_vae.hpp` `02b41b2c...` (first 8 hex digits shown; sha256).
`git -C ggml status` should list exactly four modified files and one new file; `git status` should list `src/model/vae/wan_vae.hpp`.

**Build output.** `dist\SHA256SUMS.txt` lists your hashes. They **will not equal** anyone else's: the embedded source paths and the compiler/tool versions differ. Hash equality of DLLs is therefore not the test.

**Bit-identity of frames (this is the test).** Run the kernel check (`tests/cuda/run_a3_hash.cmd`, needs the GPU) and the frame comparison from `AGENTS.md` section 7
(fox prompt, seed 42, 17- and 49-frame references in `tests/reference`). The claim "speed changes, pixels do not" is only valid for a build that passes this.

## 6. Pitfalls

1. **Changing the compiler, CUDA version, or any flag invalidates the bit-identity proof.** The kernels reproduce stock ggml's floating-point summation order exactly; a different `nvcc` version or changed floating-point flags (for example fast-math or FMA contraction settings) could change results (**read**: general floating-point behaviour, not tested here).
   Re-run the hash tests (section 5) after *any* toolchain change, including a VS minor update.
2. **Wrong ggml.** Building against `ggml-org/ggml` or a different submodule commit makes patches fail or, worse, apply with offsets to different code. `apply_patches.cmd` aborts if the submodule is not at the pinned commit.
3. **Mixed trees.** All five DLLs and `sd-cli.exe` must come from one build. The DLLs share internal ABI (`stable-diffusion.dll` was built against this exact `ggml.dll`/`ggml-base.dll`). Do not drop a `ggml-cuda.dll` from another build or from the upstream release next to yours.
4. **Upstream `sd-cli.exe` + our DLLs.** The reference engine historically used upstream's prebuilt `sd-cli.exe` with our four DLLs (**measured**: sd-cli bytes unchanged). The script now builds `sd-cli.exe` too, from the same tree; that combination has the same sources but is a *different binary*, so it must pass the hash tests of section 5 before you trust it.
5. **Debug switches in the patched kernels.** `WAN_A3_ORIG=1` (stock flash-attention path), `GGML_CUDA_CONV3D_OLD=1` (stock conv3d), `SD_WAN_RESAMPLE_CONV3D=0` (stock Conv2d in the VAE) exist to A/B a suspicion. Do not leave them set in a normal run. If a frame mismatch appears, toggle them one at a time to find the culprit.
6. **CUDA 13 / newer GPUs.** CUDA 13 toolkits do not support Pascal. For a different GPU generation you would build a different engine (not covered, not tested).
7. **Memory during the build.** Compiling the flash-attention templates is the heaviest part. Keep `-j 2`; close other heavy programs. If you see `fatal error C1060: compiler is out of heap space`, lower the job count to 1.
8. **Antivirus or locked DLLs.** Rebuilding while an old `sd-cli.exe` is running fails at the copy step. Stop it first.
9. **PATH conflicts.** Another CUDA version first in `PATH` is fine for the script (it prepends `CUDA_PATH\bin`), but a stray `ggml*.dll` or `stable-diffusion.dll` earlier in `PATH` than the `sd-cli.exe` folder can be loaded instead of yours. Run from the `dist` folder.

## 7. Runtime files not in `dist`

The build links the CUDA runtime dynamically. To run, `sd-cli.exe` needs next to it (or on `PATH`) the NVIDIA runtime DLLs from the **same CUDA major version** (12.x):
`cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`. They are redistributable under NVIDIA's CUDA EULA (Attachment A) (**read**), but this repository does not include them;
copy them from `<CUDA_PATH>\bin` or take the upstream stable-diffusion.cpp CUDA 12 runtime zip.

**Microsoft Visual C++ runtime.** The DLLs are built with MSVC and import the Visual C++ runtime (`VCRUNTIME140`, `MSVCP140`, and the OpenMP runtime `VCOMP140` for the CPU backend; see the exact import list in section 8).
On a PC without Visual Studio, install the *Microsoft Visual C++ Redistributable for Visual Studio 2015-2022 (x64)* (`vc_redist.x64.exe` from Microsoft). It is not bundled here (**read**: Microsoft's redistribution terms apply).

## 8. Reference result (clean-root build of this exact series)

**Measured** on the reference PC (Windows 10, MSVC 14.44.35207, CUDA 12.8.93, CMake 3.31.6, Ninja 1.12.1, `-j 2`, below-normal priority, no GPU used):
322 build steps, about 30 minutes wall time, no errors; an immediate second run printed `ninja: no work to do` and produced identical hashes.

| File | Size (bytes) |
|---|---|
| `sd-cli.exe` | 793,088 |
| `stable-diffusion.dll` | 37,813,760 |
| `ggml-cuda.dll` | 34,222,592 |
| `ggml-cpu.dll` | 991,744 |
| `ggml-base.dll` | 719,872 |
| `ggml.dll` | 60,416 |

The release zips' sha256 values are in the README and in `SHA256SUMS.txt` on the release page. They are **not** a promise that your build matches: see section 5.
Imports checked with `dumpbin /dependents` (**measured**): `ggml-cuda.dll` needs `cudart64_12`, `cublas64_12`, `cublasLt64_12`, `nvcuda`; `stable-diffusion.dll` needs `cudart64_12`, `cublas64_12`, `nvcuda`;
`ggml-base.dll` and `ggml-cpu.dll` need `VCOMP140` (OpenMP); all need `MSVCP140`, `VCRUNTIME140`, `VCRUNTIME140_1`; `stable-diffusion.dll` and `sd-cli.exe` also need `MSVCP140_CODECVT_IDS`.
All of these come with the Visual C++ Redistributable (x64) except the NVIDIA ones (section 7).

**Personal-trace scan (measured).** The six binaries were scanned as raw bytes (UTF-8 and UTF-16LE) for a user name, a machine name, a user-profile path, the original work folder and the original project name: 0 hits.
The generic rules flagged 11 spots (an e-mail-like pattern and a chat-app brand word): all are tokenizer vocabulary entries or random bytes inside GPU code, not personal data.
