<#
.SYNOPSIS
Create a public release ZIP archive using a strict allowlist of safe project files.
Excludes private survey data, SQLite databases, .env secrets, backups, caches, and logs.
#>
param(
    [string]$OutputZip = "dist\student-stress-burnout-predictor-public.zip"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$OutPath = if ([System.IO.Path]::IsPathRooted($OutputZip)) { $OutputZip } else { Join-Path $RepoRoot $OutputZip }
$OutDir = Split-Path -Parent $OutPath
if (-not (Test-Path $OutDir)) { New-Item -ItemType Directory -Force -Path $OutDir | Out-Null }
if (Test-Path $OutPath) { Remove-Item -Force $OutPath }

$StageDir = Join-Path ([System.IO.Path]::GetTempPath()) ("ssbp-public-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

try {
    # Strict allowlist of public files/directories
    $AllowFiles = @(
        "README.md",
        "PRIVACY.md",
        "REPORT.md",
        "BASELINE.md",
        "PROGRESS.md",
        "requirements.txt",
        ".env.example",
        "main.py",
        "data\DATASET_CARD.json",
        "models\stress\ACTIVE.json",
        "models\stress\metadata.json",
        "models\stress\pipeline.joblib",
        "models\stress\thresholds.joblib",
        "models\stress\feature_names.joblib",
        "models\burnout\ACTIVE.json",
        "models\burnout\metadata.json",
        "models\burnout\pipeline.joblib",
        "models\burnout\thresholds.joblib",
        "models\burnout\feature_names.joblib"
    )

    foreach ($rel in $AllowFiles) {
        $src = Join-Path $RepoRoot $rel
        if (Test-Path $src) {
            $dst = Join-Path $StageDir $rel
            $dstParent = Split-Path -Parent $dst
            if (-not (Test-Path $dstParent)) { New-Item -ItemType Directory -Force -Path $dstParent | Out-Null }
            Copy-Item -Path $src -Destination $dst -Force
        }
    }

    $AllowDirs = @("app", "backend", "docs", "frontend", "reports", "scripts", "src", "tests")
    $ExcludePatterns = @(
        "__pycache__", ".pytest_cache", "*.pyc", "*.pyo", "*.log", "*.db", "*.sqlite*", ".env",
        "artifact_checksums.txt", "active_artifacts_before_*.txt", "*waterfall*student0*"
    )

    foreach ($dir in $AllowDirs) {
        $srcDir = Join-Path $RepoRoot $dir
        if (Test-Path $srcDir) {
            $files = Get-ChildItem -Path $srcDir -Recurse -File
            foreach ($f in $files) {
                $relPath = $f.FullName.Substring($RepoRoot.Length + 1)
                $skip = $false
                foreach ($pat in $ExcludePatterns) {
                    if ($relPath -like "*$pat*" -or $f.Name -like $pat) {
                        $skip = $true
                        break
                    }
                }
                if (-not $skip) {
                    $dst = Join-Path $StageDir $relPath
                    $dstParent = Split-Path -Parent $dst
                    if (-not (Test-Path $dstParent)) { New-Item -ItemType Directory -Force -Path $dstParent | Out-Null }
                    Copy-Item -Path $f.FullName -Destination $dst -Force
                }
            }
        }
    }

    Compress-Archive -Path (Join-Path $StageDir "*") -DestinationPath $OutPath -Force
    Write-Output "Created public archive: $OutPath"
}
finally {
    if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
}
