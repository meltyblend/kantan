$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$VenvKantan = Join-Path $RepoRoot ".venv\Scripts\kantan.exe"

if (-not (Test-Path $VenvKantan)) {
    Write-Host "Virtual environment or kantan.exe not found; setting up .venv..."
    if (-not (Test-Path $VenvPython)) {
        python -m venv (Join-Path $RepoRoot ".venv")
    }
    & $VenvPython -m pip install -e $RepoRoot
}

$BinDir = Join-Path $env:USERPROFILE ".local\bin"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

$ShimPath = Join-Path $BinDir "kantan.cmd"
$ShimContent = "@echo off`r`nsetlocal`r`nset PYTHONUTF8=1`r`n`"$VenvKantan`" %*`r`n"
[System.IO.File]::WriteAllText($ShimPath, $ShimContent, [System.Text.Encoding]::ASCII)

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
$PathEntries = @()
if ($UserPath) {
    $PathEntries = $UserPath -split ";" | Where-Object { $_ -ne "" }
}

$NormalizedBin = $BinDir.TrimEnd("\").ToLowerInvariant()
$AlreadyInPath = $false
foreach ($Entry in $PathEntries) {
    if ($Entry.TrimEnd("\").ToLowerInvariant() -eq $NormalizedBin) {
        $AlreadyInPath = $true
        break
    }
}

if (-not $AlreadyInPath) {
    $NewUserPath = (($PathEntries + $BinDir) -join ";")
    [Environment]::SetEnvironmentVariable("Path", $NewUserPath, "User")
    Write-Host "Installed $ShimPath and added $BinDir to your User PATH."
    Write-Host "Open a new terminal window and type 'kantan' to start."
} else {
    Write-Host "Installed $ShimPath ($BinDir is already on your PATH)."
    Write-Host "Type 'kantan' in your terminal to start."
}
