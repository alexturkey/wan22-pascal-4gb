@echo off
rem Bit-identity check of the hand-written Pascal attention kernel (fattn-tile-a3.cuh) against the stock ggml kernel.
rem Runs the SAME test-backend-ops binary twice per shape set: once with WAN_A3_ORIG=1 (stock kernel) and once without
rem (new kernel), extracts the "A3_HASH" lines (FNV-1a of the output tensor, seeded inputs) and compares them.
rem
rem usage:  run_a3_hash.cmd <TBO_EXE> [<CUDA_PATH>]
rem   <TBO_EXE>   test-backend-ops.exe built from ggml d803c23 + all patches + tests\cuda\test-backend-ops.wan.patch
rem   <CUDA_PATH> optional: CUDA 12.8 root; its bin\ is prepended to PATH (needed for cudart64_12.dll)
rem expected output: "SMALL: 5 hashes identical", "WAN: 4 hashes identical", "PASS", exit code 0.
setlocal EnableDelayedExpansion
if "%~1"=="" (echo usage: %~nx0 ^<TBO_EXE^> [^<CUDA_PATH^> ] & exit /b 2)
set "TBO=%~1"
if not "%~2"=="" set "PATH=%~2\bin;%PATH%"
set "OUT=%TEMP%\a3_hash_%RANDOM%"
mkdir "%OUT%"
set WAN_A3=1
set FAIL=0
for %%S in (SMALL WAN) do (
  for %%K in (ORIG NEW) do (
    set "WAN_A3_ORIG="
    set "WAN_A3_KUCUK="
    if "%%K"=="ORIG" set WAN_A3_ORIG=1
    if "%%S"=="SMALL" set WAN_A3_KUCUK=1
    "%TBO%" perf -b CUDA0 -o FLASH_ATTN_EXT > "%OUT%\%%S_%%K.log" 2>&1
    findstr /B /C:"A3_HASH FLASH_ATTN_EXT" "%OUT%\%%S_%%K.log" > "%OUT%\%%S_%%K.hash"
  )
  fc "%OUT%\%%S_ORIG.hash" "%OUT%\%%S_NEW.hash" > nul
  if errorlevel 1 (echo FAIL: %%S shapes differ, see %OUT% & set FAIL=1) else (
    for /f %%N in ('find /c /v "" ^< "%OUT%\%%S_NEW.hash"') do echo %%S: %%N hashes identical
  )
)
if "%FAIL%"=="0" (echo PASS) else (echo FAIL & exit /b 1)
exit /b 0
