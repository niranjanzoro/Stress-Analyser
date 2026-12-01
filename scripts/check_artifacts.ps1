<#
.SYNOPSIS
    Pre-commit / CI artifact safety check for student-stress-burnout-predictor.
.DESCRIPTION
    Fails if staged files include secrets, .env files, SQLite databases,
    personal/raw survey data, or unexpected large files (>5 MB).
#>
$ErrorActionPreference = 'Stop'

$staged = git diff --cached --name-only
if (-not $staged) {
    Write-Host "No staged files to check." -ForegroundColor Green
    exit 0
}

$failed = $false

foreach ($file in $staged) {
    if (-not (Test-Path $file)) { continue }

    # 1. Forbidden file types / paths
    if ($file -match '(^|/)\.env(\.|$)' -and $file -notmatch '\.env\.example$') {
        Write-Host "FAIL: .env file staged: $file" -ForegroundColor Red
        $failed = $true
    }
    if ($file -match '\.(db|sqlite|sqlite3)$') {
        Write-Host "FAIL: Database file staged: $file" -ForegroundColor Red
        $failed = $true
    }
    if ($file -match 'burnout_survey.*\.csv$' -or $file -match '^models_backup/' -or $file -match '^exports/' -or $file -match '^logs/') {
        Write-Host "FAIL: Excluded path staged: $file" -ForegroundColor Red
        $failed = $true
    }

    # 2. Large file check (> 5 MB)
    $item = Get-Item $file
    if ($item.Length -gt 5242880) {
        Write-Host "FAIL: Large file (>5MB) staged: $file ($([math]::Round($item.Length / 1MB, 2)) MB)" -ForegroundColor Red
        $failed = $true
    }

    # 3. Secret pattern scan (skip binary files and this script itself)
    if ($file -notmatch '\.(joblib|pkl|png|jpg|jpeg|gif|ico|woff|woff2|ttf|eot)$' -and $file -ne 'scripts/check_artifacts.ps1') {
        $matches = Select-String -Path $file -Pattern '(?i)(API_KEY|SECRET_KEY|ACCESS_TOKEN|PRIVATE_KEY|PASSWORD)\s*[:=]\s*[''"]?[A-Za-z0-9_\-]{8,}|BEGIN (RSA|EC|OPENSSH) PRIVATE KEY' -ErrorAction SilentlyContinue
        foreach ($m in $matches) {
            if ($file -match '\.env\.example$' -and $m.Line -match '=\s*$') { continue }
            Write-Host "FAIL: Potential secret in ${file}:$($m.LineNumber): $($m.Line.Trim())" -ForegroundColor Red
            $failed = $true
        }
    }
}

if ($failed) {
    Write-Host "`nArtifact safety check FAILED." -ForegroundColor Red
    exit 1
}

Write-Host "Artifact safety check PASSED ($($staged.Count) staged file(s) checked)." -ForegroundColor Green
exit 0
