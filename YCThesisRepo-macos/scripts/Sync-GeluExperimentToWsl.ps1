param(
    [Parameter(Mandatory = $true)]
    [string]$ExperimentId,

    [string]$ExperimentsRoot = "experiments",
    [string]$WslProjectPath = "\\wsl.localhost\Ubuntu-Backup\home\bryan\zk_nonlinear\zk_gelu",
    [switch]$Overwrite
)

$ErrorActionPreference = "Stop"

$sourceDir = Join-Path $ExperimentsRoot $ExperimentId
if (-not (Test-Path -LiteralPath $sourceDir -PathType Container)) {
    throw "Experiment directory not found: $sourceDir"
}

$destinationExperiments = Join-Path $WslProjectPath "experiments"
$destinationDir = Join-Path $destinationExperiments $ExperimentId

if ((Test-Path -LiteralPath $destinationDir) -and -not $Overwrite) {
    throw "Destination already exists: $destinationDir. Re-run with -Overwrite if you want to replace files."
}

New-Item -ItemType Directory -Force -Path $destinationDir | Out-Null

$requiredFiles = @(
    "config.wsl.json",
    "lut.json",
    "witness.json",
    "approximation_metadata.json"
)

foreach ($file in $requiredFiles) {
    $sourceFile = Join-Path $sourceDir $file
    if (-not (Test-Path -LiteralPath $sourceFile -PathType Leaf)) {
        throw "Required file is missing: $sourceFile"
    }
}

foreach ($file in $requiredFiles) {
    Copy-Item -LiteralPath (Join-Path $sourceDir $file) -Destination (Join-Path $destinationDir $file) -Force
}

$proofDir = Join-Path $destinationDir "proof"
New-Item -ItemType Directory -Force -Path $proofDir | Out-Null

Write-Host "Synced experiment: $ExperimentId"
Write-Host "From: $sourceDir"
Write-Host "To:   $destinationDir"
Write-Host ""
Write-Host "Suggested WSL Rust commands:"
Write-Host "cd ~/zk_nonlinear/zk_gelu"
Write-Host "python3 scripts/update_constants_from_config.py experiments/$ExperimentId/config.wsl.json"
Write-Host "cargo run --release --bin production_prover -- experiments/$ExperimentId/config.wsl.json experiments/$ExperimentId/proof"
Write-Host "cargo run --release --bin production_verify -- experiments/$ExperimentId/config.wsl.json experiments/$ExperimentId/proof"
