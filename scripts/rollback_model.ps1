param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("stress", "burnout")]
    [string]$Target,
    [Parameter(Mandatory = $true)]
    [string]$Version
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    python -m src.rollback $Target $Version
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
