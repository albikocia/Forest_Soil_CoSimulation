@echo off
rem Runs the whole pipeline on Windows in the "forestgpr" environment (created by setup\install.cmd).
rem Usage: double-click, or "run_pipeline.cmd quick" for a short gprMax test (5 traces per model).
rem Step 4 runs 4 traces at a time (--jobs 4); the full run is 6 B-scans x 141 traces.
rem The full output of every step goes to work\pipeline_log.txt.
cd /d "%~dp0"
set MM=%USERPROFILE%\micromamba\bin\micromamba.exe
set MAMBA_ROOT_PREFIX=%USERPROFILE%\micromamba
set RUN=%MM% run -n forestgpr python -u
set TRACES=
if /i "%1"=="quick" set TRACES=--max-traces 5
if not exist work mkdir work
set LOG=work\pipeline_log.txt
echo forest_gpr pipeline %DATE% %TIME%> "%LOG%"
call :step 01_prepare_site.py || goto :error
call :step 02_run_sphy.py || goto :error
call :step 03_build_gprmax.py || goto :error
call :step 04_run_gprmax.py --jobs 4 %TRACES% || goto :error
echo [%TIME%] finished>> "%LOG%"
echo.
echo Pipeline finished. Results are in the "work" folder.
pause
exit /b 0

:step
echo [%TIME%] %*   (output: %LOG%)
echo [%TIME%] === %*>> "%LOG%"
%RUN% %* >> "%LOG%" 2>&1
exit /b %ERRORLEVEL%

:error
echo [%TIME%] FAILED>> "%LOG%"
echo.
echo A step failed - see work\pipeline_log.txt
pause
exit /b 1
