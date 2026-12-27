@echo off
rem gprMax runtime benchmark (step 5). Results: work\benchmark\results.csv and work\fig_benchmark.png
cd /d "%~dp0"
set MAMBA_ROOT_PREFIX=%USERPROFILE%\micromamba
"%USERPROFILE%\micromamba\bin\micromamba.exe" run -n forestgpr python 05_benchmark_gprmax.py %*
pause
