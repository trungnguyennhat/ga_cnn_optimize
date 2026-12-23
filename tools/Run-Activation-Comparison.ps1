[CmdletBinding()]
param(
    [ValidateSet('All', 'SPEA2', 'MOEAD')]
    [string]$Algorithm = 'All',

    [ValidateSet('13', '14')]
    [int[]]$GeneCount = @(13, 14),

    [ValidateRange(1, [int]::MaxValue)]
    [int]$BatchSize = 16,

    [ValidateRange(1, 524880)]
    [int]$Budget = 60,

    [ValidateRange(1, [int]::MaxValue)]
    [int]$Epochs = 20,

    [int]$Seed = 42,
    [string]$Device = 'cuda',
    [string]$Python = 'D:\anaconda\python.exe',
    [string]$OutputRoot = 'D:\ga_cnn_results\activation_algorithms'
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonCommand = (Get-Command $Python -CommandType Application).Source
$outputPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputRoot)
$profilePath = Join-Path $outputPath "budget${Budget}_epochs${Epochs}_batch${BatchSize}_$($Device.Replace(':', '-'))"
$methods = if ($Algorithm -eq 'All') { 'SPEA2', 'MOEAD' } else { $Algorithm }

Push-Location -LiteralPath $projectRoot
try {
    foreach ($method in $methods) {
        $module = if ($method -eq 'SPEA2') {
            'src.spea2_search.run_search'
        } else {
            'src.moead_search.run_search'
        }
        $methodOptions = if ($method -eq 'SPEA2') {
            '--archive-size', '10'
        } else {
            '--neighborhood-size', '4'
        }

        foreach ($genes in $GeneCount) {
            $runPath = Join-Path $profilePath "$($method.ToLowerInvariant())_${genes}gene"
            $searchArgs = @(
                '-m', $module,
                '--seed', "$Seed",
                '--budget', "$Budget",
                '--epochs', "$Epochs",
                '--population-size', '10',
                '--batch-size', "$BatchSize",
                '--device', $Device,
                '--output-dir', $runPath
            ) + $methodOptions
            if ($genes -eq 14) {
                $searchArgs += '--activation-aware'
            }
            Write-Host "Running $method ($genes genes)"
            & $pythonCommand @searchArgs
            if ($LASTEXITCODE -ne 0) {
                throw "$method ($genes genes) failed with exit code $LASTEXITCODE. Rerun the same command to reuse completed evaluations."
            }
            $summary = Join-Path $runPath "seed_$Seed/summary.json"
            if (-not (Test-Path -LiteralPath $summary -PathType Leaf)) {
                throw "Missing result file: $summary"
            }
            Write-Host "Result: $summary"
        }
    }
} finally {
    Pop-Location
}
