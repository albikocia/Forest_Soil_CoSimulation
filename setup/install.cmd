@echo off
echo forest_gpr setup: installs micromamba, PCRaster, gprMax and SPHY into your user folder.
echo This takes 5-20 minutes depending on your internet connection. Log: %~dp0install_log.txt
echo.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1"
echo.
pause
