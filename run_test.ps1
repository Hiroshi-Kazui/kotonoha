# Kotonoha local speech-recognition test launcher.
# Usage:  powershell -ExecutionPolicy Bypass -File C:\develop\kotonoha\run_test.ps1
# (ASCII only on purpose: avoids encoding problems in Windows PowerShell 5.1)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here
$log = Join-Path $here "setup.log"
"=== run_test.ps1 $(Get-Date -Format s) ===" | Out-File -FilePath $log -Encoding utf8

function Write-Log($msg) {
    Write-Host $msg
    $msg | Out-File -FilePath $log -Encoding utf8 -Append
}

# 1. Find Python 3.10 - 3.14
$py = $null
$candidates = @(
    @("py", "-3.12"), @("py", "-3.13"), @("py", "-3.11"), @("py", "-3.14"), @("py", "-3.10"),
    @("python")
)
foreach ($c in $candidates) {
    $exe = $c[0]
    $pre = @()
    if ($c.Count -gt 1) { $pre = $c[1..($c.Count - 1)] }
    try {
        $v = & $exe @pre -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -eq 0 -and $v -match '^3\.(10|11|12|13|14)$') {
            $py = $c
            Write-Log "Python found: $($c -join ' ') (version $v)"
            break
        }
    } catch { }
}
if (-not $py) {
    Write-Log "ERROR: Python 3.10-3.14 was not found. Install Python 3.12 from https://www.python.org/downloads/ and run again."
    exit 1
}

# 2. Create virtual environment
$venvPy = Join-Path $here ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Log "Creating virtual environment (.venv) ..."
    $exe = $py[0]
    $pre = @()
    if ($py.Count -gt 1) { $pre = $py[1..($py.Count - 1)] }
    & $exe @pre -m venv (Join-Path $here ".venv")
    if ($LASTEXITCODE -ne 0) { Write-Log "ERROR: failed to create venv."; exit 1 }
}

# 3. Install libraries
Write-Log "Installing libraries (first run takes a few minutes) ..."
$ErrorActionPreference = "Continue"
& $venvPy -m pip install --upgrade pip 2>&1 | Out-File -FilePath $log -Encoding utf8 -Append
& $venvPy -m pip install -r (Join-Path $here "requirements.txt") 2>&1 | Out-File -FilePath $log -Encoding utf8 -Append
if ($LASTEXITCODE -ne 0) {
    Write-Log "ERROR: pip install failed. See setup.log."
    exit 1
}
Write-Log "Libraries installed."

# 4. Run the benchmark
$env:PYTHONUTF8 = "1"
& $venvPy (Join-Path $here "bench.py") @args
$code = $LASTEXITCODE
Write-Log "bench.py finished with exit code $code"
Write-Host ""
Write-Host "Done. Result file: $here\result.txt"
exit $code
