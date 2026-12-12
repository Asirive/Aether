@echo off
cd /d "%~dp0.."
set SSLKEYLOGFILE=
rem NO_COLOR (set by some launchers) turns every colour off in the dashboard
set NO_COLOR=
where wt >nul 2>&1
if errorlevel 1 (
    ".venv\Scripts\python.exe" "v2_ablation\tui.py"
) else (
    start "" wt -w new --maximized -d "%CD%" "%CD%\.venv\Scripts\python.exe" "v2_ablation\tui.py"
)
