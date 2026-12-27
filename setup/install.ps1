# forest_gpr one-time setup. Start it by double-clicking install.cmd in this folder.
# Everything goes into your user folder (no admin rights, nothing added to PATH):
#   1. micromamba (single-file conda package manager)          -> C:\Users\<you>\micromamba
#   2. environment "forestgpr": Python, PCRaster, GDAL, NumPy, SciPy, pandas, matplotlib, h5py
#   3. gprMax 4 (pip wheel)
#   4. SPHY 3.1.1 source code (GitHub, FutureWater)              -> ..\external\SPHY-master
# Log: install_log.txt next to this script.
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$setup = $PSScriptRoot
$proj = Split-Path $setup -Parent
$log = Join-Path $setup "install_log.txt"
Set-Content -Path $log -Value "forest_gpr setup log $(Get-Date -Format o)" -Encoding UTF8
function Log($m) { Write-Host $m; Add-Content -Path $log -Value $m -Encoding UTF8 }
function Step($m) { Log ""; Log "=== $m  [$(Get-Date -Format HH:mm:ss)]" }
function Run([scriptblock]$b) { & $b 2>&1 | ForEach-Object { Log "$_" } }
function Fetch($url, $out) {
    if (-not (Test-Path $out)) {
        try { Invoke-WebRequest -UseBasicParsing $url -OutFile $out } catch { Log "DOWNLOAD FAILED $url : $_" }
    }
    if (Test-Path $out) { Log ("  {0}  {1:N1} MB" -f (Split-Path $out -Leaf), ((Get-Item $out).Length / 1MB)) }
}

$root = Join-Path $env:USERPROFILE "micromamba"
$mm = Join-Path $root "bin\micromamba.exe"
$env:MAMBA_ROOT_PREFIX = $root
$pkgs = "python=3.12 pcraster gdal numpy scipy pandas matplotlib h5py netcdf4 pyproj pyyaml pip".Split(" ")
$py = Join-Path $root "envs\forestgpr\python.exe"

Step "system"
Get-CimInstance Win32_Processor | ForEach-Object { Log "CPU: $($_.Name)  cores=$($_.NumberOfCores) threads=$($_.NumberOfLogicalProcessors)" }
Log ("RAM: {0:N1} GB" -f ((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB))
Get-CimInstance Win32_VideoController | ForEach-Object { Log "GPU: $($_.Name)" }

Step "1/4 micromamba"
New-Item -ItemType Directory -Force -Path (Join-Path $root "bin") | Out-Null
Fetch "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-win-64" $mm
Run { & $mm --version }

if (-not (Test-Path $py)) {
    Step "2/4 create environment forestgpr (several minutes)"
    Run { & $mm create -y -r $root -n forestgpr -c conda-forge --override-channels @pkgs }
}
if (-not (Test-Path $py)) {
    Log "retrying with python 3.11"
    $pkgs[0] = "python=3.11"
    Run { & $mm create -y -r $root -n forestgpr -c conda-forge --override-channels @pkgs }
}
if (-not (Test-Path $py)) { Log "ERROR: environment was not created - see messages above"; exit 1 }
$pyver = (& $py -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')").Trim()
Log "env python: $pyver"

Step "3/4 pip install gprMax"
Run { & $py -m pip install --no-input --disable-pip-version-check gprMax }

Step "4/4 SPHY 3.1.1 source"
$ext = Join-Path $proj "external"
New-Item -ItemType Directory -Force -Path $ext | Out-Null
if (-not (Test-Path (Join-Path $ext "SPHY-master\sphy.py"))) {
    $zip = Join-Path $env:TEMP "SPHY-master.zip"
    Fetch "https://github.com/FutureWater/SPHY/archive/refs/heads/master.zip" $zip
    Expand-Archive -Path $zip -DestinationPath $ext -Force
}
Log ("SPHY present: " + (Test-Path (Join-Path $ext "SPHY-master\sphy.py")))

Step "verify Windows environment"
Run { & $mm run -r $root -n forestgpr python -c "import sys, numpy, pcraster, h5py, netCDF4, pyproj; from osgeo import gdal; import gprMax; print('python', sys.version.split()[0], '| numpy', numpy.__version__, '| gdal', gdal.__version__, '| h5py', h5py.__version__, '| pcraster OK | gprMax OK')" }

# Leftovers of the first attempt (a Linux package mirror for Claude's sandbox) are no longer needed:
# Claude now runs SPHY and gprMax in its own cloud environment.
Remove-Item -Recurse -Force (Join-Path $proj "_linux_mirror") -ErrorAction SilentlyContinue
Step "finished. You can close this window."
