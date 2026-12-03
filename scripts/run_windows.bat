@echo off
REM Usage: scripts\run_windows.bat [demo^|labels^|full^|inspect^|test] [extra args]
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_windows.ps1" %*
pause
