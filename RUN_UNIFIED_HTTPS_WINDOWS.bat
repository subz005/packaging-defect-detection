@echo off
cd /d "%~dp0"
title Packaging QC - Unified Trusted HTTPS

echo ================================================================
echo Packaging QC Unified Laptop + Mobile HTTPS Launcher
echo ================================================================
echo This launcher creates one trusted HTTPS address for the same Inspection and Advanced QC pages on laptop, Android and iPhone.
echo It fixes camera permission blocking on http://192.168.x.x addresses.
echo Internet is required only to create the temporary secure tunnel.
echo.

if exist "C:\Miniforge\python.exe" (
    "C:\Miniforge\python.exe" -m pip install -r requirements.txt
    "C:\Miniforge\python.exe" -u run_mobile_secure_tunnel.py
) else (
    py -3 -m pip install -r requirements.txt
    py -3 -u run_mobile_secure_tunnel.py
)

pause
