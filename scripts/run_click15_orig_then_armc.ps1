<#
.SYNOPSIS
    Sequential Click 15 online experiment runner:
    1) Orig-Only (expansion.mode = off)
    2) Arm C     (expansion.mode = mech_practice, block-level + route-first short-circuit)
    3) Automatic side-by-side Online Pass@1 / Pass@5 / expansion summary report.

.EXAMPLE
    .\scripts\run_click15_orig_then_armc.ps1
    .\scripts\run_click15_orig_then_armc.ps1 -SkipOrig -OrigRunDir .\runs\...
    .\scripts\run_click15_orig_then_armc.ps1 -ResumeOrig .\runs\...
#>
param(
    [string]$PythonExe = "D:/RSI/.venv-py314/Scripts/python.exe",
    [string]$RunsDir = (Join-Path (Split-Path -Parent $PSScriptRoot) 'runs'),
    [switch]$SkipOrig,
    [string]$OrigRunDir = "",
    [string]$ResumeOrig = "",
    [string]$ResumeArmC = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $RepoRoot

if (-not (Test-Path $PythonExe)) {
    throw "Python executable not found: $PythonExe"
}

function Invoke-LoggedPython {
    param(
        [string[]]$PyArgs,
        [string]$LogFile
    )
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $PythonExe @PyArgs 2>&1 | Tee-Object -FilePath $LogFile | Out-Host
        return $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevPref
    }
}

# Pre-flight: verify Docker Desktop daemon is reachable
$prevPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$dockerVer = & docker info --format "{{.ServerVersion}}" 2>&1
$dockerRc = $LASTEXITCODE
$ErrorActionPreference = $prevPref
if ($dockerRc -ne 0) {
    throw "Docker Desktop is not running or unreachable. Start Docker Desktop first.`n$dockerVer"
}
Write-Host "[Pre-flight] Docker Desktop ready: $dockerVer" -ForegroundColor Green

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$logDir = Join-Path $RunsDir "_batch_logs\$stamp-click15-orig-vs-armc"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$origOut = if ($ResumeOrig) { $ResumeOrig } elseif ($OrigRunDir) { $OrigRunDir } else { Join-Path $RunsDir "${stamp}__click15-orig-only" }
$armcOut = if ($ResumeArmC) { $ResumeArmC } else { Join-Path $RunsDir "${stamp}__click15-arm-c-mech-practice" }

# ---------------- Step 1: Orig-Only (mode: off) ----------------
if (-not $SkipOrig) {
    $origLog = Join-Path $logDir "01-orig-only.log"
    Write-Host "`n============================================================" -ForegroundColor Cyan
    Write-Host "[Step 1/2] Starting Click 15 Orig-Only (mode=off)" -ForegroundColor Cyan
    Write-Host "  Output : $origOut"
    Write-Host "  Log    : $origLog"
    Write-Host "============================================================`n" -ForegroundColor Cyan

    $origArgs = if ($ResumeOrig) {
        @("-u", "-m", "rsi.cli", "run", "--resume", $ResumeOrig)
    } else {
        @("-u", "-m", "rsi.cli", "run", "--benchmark-config", "configs/benchmark/click15-exp-off-orig-only.yaml", "--output", $origOut)
    }
    $rc1 = Invoke-LoggedPython -PyArgs $origArgs -LogFile $origLog
    if ($rc1 -ne 0) {
        Write-Host "`n[ERROR] Orig-Only exited with code $rc1." -ForegroundColor Red
        Write-Host "To resume after fixing/removing any uncommitted task folder, run:" -ForegroundColor Yellow
        Write-Host "  .\scripts\run_click15_orig_then_armc.ps1 -ResumeOrig `"$origOut`"" -ForegroundColor Yellow
        exit $rc1
    }
    Write-Host "`n[Step 1/2] Orig-Only COMPLETED cleanly!" -ForegroundColor Green
} else {
    Write-Host "[Step 1/2] Skipped Orig-Only (-SkipOrig). Using OrigRunDir: $origOut" -ForegroundColor Yellow
}

# ---------------- Step 2: Arm C (mode: mech_practice) ----------------
$armcLog = Join-Path $logDir "02-arm-c-mech-practice.log"
Write-Host "`n============================================================" -ForegroundColor Cyan
Write-Host "[Step 2/2] Starting Click 15 Arm C (mode=mech_practice)" -ForegroundColor Cyan
Write-Host "  Output : $armcOut"
Write-Host "  Log    : $armcLog"
Write-Host "============================================================`n" -ForegroundColor Cyan

$armcArgs = if ($ResumeArmC) {
    @("-u", "-m", "rsi.cli", "run", "--resume", $ResumeArmC)
} else {
    @("-u", "-m", "rsi.cli", "run", "--benchmark-config", "configs/benchmark/click15-exp-c-mech-practice.yaml", "--output", $armcOut)
}
$rc2 = Invoke-LoggedPython -PyArgs $armcArgs -LogFile $armcLog
if ($rc2 -ne 0) {
    Write-Host "`n[ERROR] Arm C exited with code $rc2." -ForegroundColor Red
    Write-Host "Orig-Only is already complete at: $origOut" -ForegroundColor Yellow
    Write-Host "To resume ONLY Arm C, run:" -ForegroundColor Yellow
    Write-Host "  .\scripts\run_click15_orig_then_armc.ps1 -SkipOrig -OrigRunDir `"$origOut`" -ResumeArmC `"$armcOut`"" -ForegroundColor Yellow
    exit $rc2
}
Write-Host "`n[Step 2/2] Arm C COMPLETED cleanly!" -ForegroundColor Green

# ---------------- Step 3: Auto-generate Comparison Report ----------------
$reportPath = Join-Path $logDir "comparison-report.md"
Write-Host "`n============================================================" -ForegroundColor Cyan
Write-Host "[Summary] Generating Orig-Only vs Arm C Online Comparison Report" -ForegroundColor Cyan
Write-Host "============================================================`n" -ForegroundColor Cyan

$dirs = @()
if (Test-Path $origOut) { $dirs += $origOut }
if (Test-Path $armcOut) { $dirs += $armcOut }
if ($dirs.Count -gt 0) {
    & $PythonExe scripts/summarize_expansion_runs.py @dirs --out $reportPath
}
Write-Host "`nAll done! Report saved to: $reportPath" -ForegroundColor Green
