param(
    [string[]]$ExperimentIds = @(
        "gelu_step_0_25_scale_2_14_coeff_2_24_n_all",
        "gelu_step_0_0625_scale_2_16_coeff_2_24_n_all"
    ),
    [string]$DatasetName = "wikitext-2-raw-v1",
    [string]$DatasetSplit = "test",
    [string]$DatasetFile = "data/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw",
    [int]$MaxSamples = 100,
    [string]$Model = "gpt2",
    [string]$Tokenizer = "",
    [string]$Device = "cpu",
    [int]$MaxLength = 64,
    [string]$ExperimentsRoot = "experiments",
    [switch]$LocalFilesOnly
)

$ErrorActionPreference = "Stop"

foreach ($experimentId in $ExperimentIds) {
    $experimentDir = Join-Path $ExperimentsRoot $experimentId
    $configPath = Join-Path $experimentDir "config.windows.json"
    $outputPath = Join-Path $experimentDir "gpt2_wikitext_eval.json"

    if (-not (Test-Path -LiteralPath $configPath -PathType Leaf)) {
        throw "Missing config: $configPath"
    }
    if (-not (Test-Path -LiteralPath $DatasetFile -PathType Leaf)) {
        Write-Host "Local WikiText file not found: $DatasetFile"
        Write-Host "Downloading WikiText-2 raw dataset first..."
        & python formal/support/download_wikitext2.py
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to download WikiText-2 with exit code $LASTEXITCODE"
        }
    }

    Write-Host ""
    Write-Host "========================================"
    Write-Host "GPT-2 WikiText GELU eval: $experimentId"
    Write-Host "========================================"

    $argsList = @(
        "formal/evaluate_gpt2_zk_gelu.py",
        "--config", $configPath,
        "--model", $Model,
        "--device", $Device,
        "--max-length", $MaxLength,
        "--dataset-file", $DatasetFile,
        "--max-samples", $MaxSamples,
        "--output", $outputPath
    )

    if (-not [string]::IsNullOrWhiteSpace($Tokenizer)) {
        $argsList += @("--tokenizer", $Tokenizer)
    }

    if ($LocalFilesOnly) {
        $argsList += "--local-files-only"
    }

    Write-Host "Command: python $($argsList -join ' ')"
    & python @argsList
    if ($LASTEXITCODE -ne 0) {
        throw "Python evaluation failed for $experimentId with exit code $LASTEXITCODE"
    }
    if (-not (Test-Path -LiteralPath $outputPath -PathType Leaf)) {
        throw "Expected output was not created: $outputPath"
    }
    Write-Host "Output: $outputPath"
}

Write-Host ""
Write-Host "WikiText evaluation finished."
