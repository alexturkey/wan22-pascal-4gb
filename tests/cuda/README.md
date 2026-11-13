# tests/cuda

Bit-identity check for the hand-written Pascal flash-attention kernel (`fattn-tile-a3.cuh`, see `docs/CUDA_KERNELS.md`).

| file | what |
|---|---|
| `test-backend-ops.wan.patch` | test-only patch for ggml `tests/test-backend-ops.cpp` (ggml `d803c23`). Env-gated: `WAN_A3=1` gives seeded inputs, one `A3_HASH <op> <vars> <fnv1a>` line per output tensor, and a perf list of the real Wan 2.2 TI2V-5B shapes; `WAN_A3_KUCUK=1` (small) swaps in five single-Q-tile shapes (kv = 32, 64, 128, 192, 1024). Unset = stock behaviour. |
| `run_a3_hash.cmd` | runs one `test-backend-ops` binary twice per shape set (`WAN_A3_ORIG=1` = stock kernel, unset = new kernel), diffs the `A3_HASH` lines. |

## Steps

1. Take ggml at `d803c238f67915fb825a9aa4df27b99356d51597`, apply the repository patches, then
   `git apply tests/cuda/test-backend-ops.wan.patch` (use `core.autocrlf=false`).
2. Configure with `-DGGML_BUILD_TESTS=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DGGML_NATIVE=OFF`, build `test-backend-ops`
   (toolchain used for all measurements: CUDA 12.8, MSVC 19.44; see `docs/BUILD.md`).
3. Make sure no other GPU job is running, then:
   ```
   tests\cuda\run_a3_hash.cmd <WORK_DIR>\build\bin\test-backend-ops.exe <CUDA_PATH>
   ```
4. Expected: `SMALL: 5 hashes identical`, `WAN: 4 hashes identical`, `PASS`, exit code 0. Any `FAIL` means the new kernel is not
   bit-identical on your toolchain; do not use the build for video generation (see "FMA trap" in `docs/CUDA_KERNELS.md`).

The hash is computed on the raw output bytes, so "identical" means byte-identical, not "within tolerance".
This micro test is necessary, not sufficient: also compare frames from a real generation against a baseline made
with the stock kernel (`WAN_A3_ORIG=1`) and the same seed.
