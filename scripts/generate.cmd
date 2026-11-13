@echo off
rem Thin wrapper: generate.cmd --models-dir <dir> --sd-cli <sd-cli.exe> --prompt-file <file> --frames 49
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 "%~dp0generate.py" %*
) else (
  python "%~dp0generate.py" %*
)
exit /b %errorlevel%
