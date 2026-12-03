@echo off
REM Double-click or run: scripts\setup_windows.bat [-Images] [-Bayes] [-All] [-EnvName NAME] [-InstallConda] [-Recreate]
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1" %*
pause
