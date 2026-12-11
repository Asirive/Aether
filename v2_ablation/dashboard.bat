@echo off
cd /d "%~dp0.."
set SSLKEYLOGFILE=
where wt >nul 2>&1
if errorlevel 1 (
    ".venv\Scripts\python.exe" "v2_ablation\tui.py"
) else (
    start "" wt -w new --maximized -d "%CD%" "%CD%\.venv\Scripts\python.exe" "v2_ablation\tui.py"
)
