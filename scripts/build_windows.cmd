@echo off
rem Build the patched sd-cli.exe + DLLs (CUDA, Pascal sm_61, Release). Details: docs\BUILD.md
rem
rem Usage:   scripts\build_windows.cmd [<patched-source-dir> [<jobs>]]
rem            <patched-source-dir>  output of patches\apply_patches.cmd (default: C:\b\w22)
rem            <jobs>                parallel compile jobs (default: 2, keeps a 4 GB / 8 GB PC usable)
rem Needs:   * CUDA_PATH = CUDA Toolkit 12.x root (this build was proven with 12.8.93), set in your environment
rem          * Visual Studio 2022 Build Tools (C++ workload). Run from a normal prompt; the script loads the VS environment
rem            itself. To use another location set VCVARS64 to the full path of vcvars64.bat.
rem Output:  <patched-source-dir>\dist\  (sd-cli.exe, stable-diffusion.dll, ggml*.dll) + SHA256SUMS.txt
setlocal enabledelayedexpansion
set "SRC=%~1"
if "%SRC%"=="" set "SRC=C:\b\w22"
set "JOBS=%~2"
if "%JOBS%"=="" set "JOBS=2"
set "BLD=%SRC%\build"
set "DIST=%SRC%\dist"

if not exist "!SRC!\CMakeLists.txt" ( echo ERROR: !SRC! is not a source tree. Run patches\apply_patches.cmd first. & exit /b 2 )
if not exist "!SRC!\ggml\src\ggml-cuda\fattn-tile-a3.cuh" ( echo ERROR: patches are not applied in !SRC!. & exit /b 2 )
if not defined CUDA_PATH ( echo ERROR: set CUDA_PATH to your CUDA Toolkit 12.x directory, for example "set CUDA_PATH=<CUDA_12_8_DIR>". & exit /b 2 )
if not exist "!CUDA_PATH!\bin\nvcc.exe" ( echo ERROR: !CUDA_PATH!\bin\nvcc.exe not found. & exit /b 2 )

rem --- Visual Studio environment (x64 native) ---
if defined VCVARS64 goto :have_vcvars
set "VSW=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSW%" goto :have_vcvars
for /f "usebackq delims=" %%i in (`"!VSW!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VCVARS64=%%i\VC\Auxiliary\Build\vcvars64.bat"
:have_vcvars
if not defined VCVARS64 ( echo ERROR: Visual Studio 2022 C++ tools not found. Install Build Tools or set VCVARS64. & exit /b 2 )
if not exist "!VCVARS64!" ( echo ERROR: !VCVARS64! not found. & exit /b 2 )
call "%VCVARS64%" >nul || exit /b 2
set "PATH=%CUDA_PATH%\bin;%PATH%"
where cmake >nul 2>nul || ( echo ERROR: cmake not found; add the VS "C++ CMake tools" component. & exit /b 2 )
where ninja >nul 2>nul || ( echo ERROR: ninja not found; add the VS "C++ CMake tools" component. & exit /b 2 )

rem --- Configure. Flags are part of the proven recipe; do not change them casually (see docs\BUILD.md, "Pitfalls"). ---
rem SD_WEBP/SD_WEBM OFF: those submodules are not fetched. GGML_NATIVE OFF: no host-CPU-specific code in a shared binary.
rem GGML_BACKEND_DL ON: CUDA and CPU backends are separate DLLs loaded at run time.
set "CUDA_COMPILER=%CUDA_PATH:\=/%/bin/nvcc.exe"
cmake -S "%SRC%" -B "%BLD%" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_CUDA_COMPILER="%CUDA_COMPILER%" ^
  -DCMAKE_CUDA_FLAGS="-Xcudafe --diag_suppress=177 -Xcudafe --diag_suppress=550" ^
  -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DSD_BUILD_SHARED_LIBS=ON -DSD_BUILD_SHARED_GGML_LIB=ON ^
  -DSD_WEBP=OFF -DSD_WEBM=OFF -DSD_BUILD_EXAMPLES=ON -DSD_CUDA_CUTLASS_PATH=
if errorlevel 1 ( echo ERROR: configure failed. & exit /b 1 )

rem --- Build at below-normal priority so the PC stays usable ---
start "" /B /WAIT /BELOWNORMAL cmake --build "%BLD%" --target sd-cli stable-diffusion ggml ggml-base ggml-cpu ggml-cuda -j %JOBS%
if errorlevel 1 ( echo ERROR: build failed. & exit /b 1 )

rem --- Collect ---
if not exist "%DIST%" mkdir "%DIST%"
for %%f in (sd-cli.exe stable-diffusion.dll ggml.dll ggml-base.dll ggml-cpu.dll ggml-cuda.dll) do (
  if not exist "!BLD!\bin\%%f" ( echo ERROR: missing !BLD!\bin\%%f & exit /b 1 )
  copy /Y "!BLD!\bin\%%f" "!DIST!\" >nul
)
if exist "!DIST!\SHA256SUMS.txt" del "!DIST!\SHA256SUMS.txt"
powershell -NoProfile -Command "Get-ChildItem -LiteralPath $env:DIST -Include *.exe,*.dll -Recurse | Sort-Object Name | ForEach-Object { (Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash.ToLower() + ' *' + $_.Name } | Set-Content -Encoding ascii -LiteralPath (Join-Path $env:DIST 'SHA256SUMS.txt')"
echo OK: %DIST%
echo The CUDA runtime DLLs (cudart64_12.dll, cublas64_12.dll, cublasLt64_12.dll) are NOT copied here; see docs\BUILD.md.
exit /b 0
