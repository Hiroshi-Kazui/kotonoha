# Creates a "Kotonoha" shortcut on the desktop that starts app.py without a console window.
# Usage:  powershell -ExecutionPolicy Bypass -File C:\develop\kotonoha\create_shortcut.ps1
# (ASCII only on purpose: avoids encoding problems in Windows PowerShell 5.1)

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$pyw = Join-Path $here ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $pyw)) {
    Write-Host "ERROR: $pyw not found. Run run_test.ps1 first to create the virtual environment."
    exit 1
}
$desktop = [Environment]::GetFolderPath("Desktop")
$lnk = Join-Path $desktop "Kotonoha.lnk"
$shell = New-Object -ComObject WScript.Shell
$s = $shell.CreateShortcut($lnk)
$s.TargetPath = $pyw
$s.Arguments = '"' + (Join-Path $here "app.py") + '"'
$s.WorkingDirectory = $here
$s.Description = "Kotonoha"
$s.Save()
Write-Host "Shortcut created: $lnk"
