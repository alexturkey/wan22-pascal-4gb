@echo off
rem Clone upstream at the pinned commits and apply the patch series.
rem Usage: apply_patches.cmd <target-dir>      (use a short path, for example C:\b\w22; it must not exist yet)
rem Needs: git on PATH, internet access. Reads base.lock next to this script.
rem Why core.autocrlf=false: the patches are LF. A CRLF checkout makes "git apply" fail or, worse, changes bytes.
setlocal enabledelayedexpansion
if "%~1"=="" ( echo Usage: %~nx0 ^<target-dir^> & exit /b 2 )
set "TARGET=%~1"
set "HERE=%~dp0"
if exist "%TARGET%" ( echo ERROR: %TARGET% already exists. Choose a new directory. & exit /b 2 )
for /f "usebackq eol=# tokens=1,* delims==" %%a in ("%HERE%base.lock") do set "%%a=%%b"
if not defined SD_COMMIT ( echo ERROR: base.lock has no SD_COMMIT & exit /b 2 )
if not defined GGML_COMMIT ( echo ERROR: base.lock has no GGML_COMMIT & exit /b 2 )

git -c core.autocrlf=false clone --no-checkout "%SD_REPO%" "%TARGET%" || exit /b 1
pushd "%TARGET%"
git config core.autocrlf false
git config core.eol lf
git checkout --detach %SD_COMMIT% || goto :fail
rem Only the ggml submodule is needed for the CUDA build (webp/webm/cutlass/frontend stay off).
git -c core.autocrlf=false submodule update --init ggml || goto :fail
for /f %%h in ('git -C ggml rev-parse HEAD') do set "GOT=%%h"
if /i not "!GOT!"=="%GGML_COMMIT%" ( echo ERROR: ggml is at !GOT!, expected %GGML_COMMIT% & goto :fail )
git -C ggml config core.autocrlf false
git -C ggml config core.eol lf
git -C ggml checkout --detach -f %GGML_COMMIT% || goto :fail

echo == check ==
git -C ggml apply --check "%HERE%0001-ggml-cuda-conv3d-simt-implicit-gemm.patch" "%HERE%0002-ggml-cuda-mmq-q8_0-tile-128.patch" || goto :fail
git apply --check "%HERE%0004-sdcpp-wan-vae-resample-kd1.patch" || goto :fail
echo == apply ==
rem 0003 touches fattn-common/fattn-tile which 0001/0002 do not, so the three ggml patches apply independently, in order.
git -C ggml apply "%HERE%0001-ggml-cuda-conv3d-simt-implicit-gemm.patch" || goto :fail
git -C ggml apply "%HERE%0002-ggml-cuda-mmq-q8_0-tile-128.patch" || goto :fail
git -C ggml apply "%HERE%0003-ggml-cuda-fattn-tile-a3.patch" || goto :fail
git apply "%HERE%0004-sdcpp-wan-vae-resample-kd1.patch" || goto :fail
popd
echo OK: patched tree in %TARGET%
exit /b 0
:fail
echo FAILED. See messages above.
popd
exit /b 1
