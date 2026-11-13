#!/usr/bin/env sh
# Clone upstream at the pinned commits and apply the patch series.
# Usage: apply_patches.sh <target-dir>   (must not exist yet). Needs git and internet.
set -eu
[ $# -eq 1 ] || { echo "Usage: $0 <target-dir>" >&2; exit 2; }
T=$1; HERE=$(cd "$(dirname "$0")" && pwd)
[ ! -e "$T" ] || { echo "ERROR: $T exists" >&2; exit 2; }
SD_REPO=$(sed -n 's/^SD_REPO=//p' "$HERE/base.lock"); SD_COMMIT=$(sed -n 's/^SD_COMMIT=//p' "$HERE/base.lock")
GGML_COMMIT=$(sed -n 's/^GGML_COMMIT=//p' "$HERE/base.lock")
git -c core.autocrlf=false clone --no-checkout "$SD_REPO" "$T"
cd "$T"; git config core.autocrlf false; git config core.eol lf
git checkout --detach "$SD_COMMIT"
git -c core.autocrlf=false submodule update --init ggml
[ "$(git -C ggml rev-parse HEAD)" = "$GGML_COMMIT" ] || { echo "ERROR: ggml pin mismatch" >&2; exit 1; }
git -C ggml config core.autocrlf false; git -C ggml config core.eol lf
git -C ggml checkout --detach -f "$GGML_COMMIT"
for p in 0001-ggml-cuda-conv3d-simt-implicit-gemm 0002-ggml-cuda-mmq-q8_0-tile-128 0003-ggml-cuda-fattn-tile-a3; do git -C ggml apply --check "$HERE/$p.patch"; done
git apply --check "$HERE/0004-sdcpp-wan-vae-resample-kd1.patch"
for p in 0001-ggml-cuda-conv3d-simt-implicit-gemm 0002-ggml-cuda-mmq-q8_0-tile-128 0003-ggml-cuda-fattn-tile-a3; do git -C ggml apply "$HERE/$p.patch"; done
git apply "$HERE/0004-sdcpp-wan-vae-resample-kd1.patch"
echo "OK: patched tree in $T"
