@echo off
title Aether ablation - run stop.bat to stop
cd /d "%~dp0.."
set SSLKEYLOGFILE=
".venv\Scripts\python.exe" -u "v2_ablation\runner.py" --hours 0
echo.
echo Stopped. Run start.bat again to continue from here.
pause
