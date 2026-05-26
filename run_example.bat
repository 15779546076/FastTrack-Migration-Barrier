@echo off
REM FastTrack with GPUMD+NEP Runner
REM This script runs the FastTrack example with GPUMD+NEP

set PYTHONPATH=e:\FastTrack-main\FastTrack-main;%PYTHONPATH%
cd /d e:\FastTrack-main\FastTrack-main\example

echo ==========================================
echo FastTrack with GPUMD+NEP
echo ==========================================
echo.
echo Configuration:
echo   - NEP file: e:\FastTrack-main\nep89-1\nep.txt
echo   - GPUMD path: E:\GPUMD-5.0\GPUMD-5.0\src\gpumd.exe
echo   - Structure: LiFePO4.cif
echo   - Migrating atom: Li
echo   - atom_env: 1
echo.
echo ==========================================
echo.

python w.py

echo.
echo ==========================================
echo Done!
echo ==========================================
pause