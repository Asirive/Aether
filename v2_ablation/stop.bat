@echo off
if not exist "%~dp0runs" mkdir "%~dp0runs"
type nul > "%~dp0runs\STOP"
echo Stop requested. The training window saves its checkpoint and stops within a minute.
timeout /t 8
