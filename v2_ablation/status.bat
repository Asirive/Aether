@echo off
cd /d "%~dp0.."
".venv\Scripts\python.exe" "v2_ablation\report.py" screen
".venv\Scripts\python.exe" "v2_ablation\report.py" main
echo Last log lines:
powershell -NoProfile -Command "Get-Content 'v2_ablation\runs\nightly.log' -Tail 8"
pause
