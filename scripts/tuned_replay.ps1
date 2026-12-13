[CmdletBinding()]
param(
    [ValidateSet('paired', 'deep', 'trace', 'all')]
    [string]$Stage = 'all',
    [string]$Nsight = 'nsys'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$work = Join-Path $root '.runtime/prefill'
$python = Join-Path $root '.venv/Scripts/python.exe'
$selected = '256-0-0-2048-1'

function Invoke-TunedReplay([string]$Tag, [string]$Case, [int]$Depth=32, [int]$Tokens=4096) {
    $engine = if ($Case -eq 'seppia') { 'seppia' } else { 'qwen4_fast' }
    $result = Join-Path $work "${Tag}-${Depth}-${Case}_${engine}-dflash2-7/results.json"
    if (Test-Path -LiteralPath $result) { Write-Output "Already recorded $Tag $Depth $Case"; return }
    & $python -X utf8 scripts/prefill_bench.py --tag $Tag --repeats 1 --depth $Depth --tokens $Tokens $Case
    if ($LASTEXITCODE) { throw "Replay failed for $Tag $Depth $Case" }
}

Push-Location $root
try {
    if ($Stage -in 'all','paired') {
        foreach ($case in 'reference', $selected, 'seppia', '256-0-4') {
            Invoke-TunedReplay 'paired' $case
        }
        foreach ($case in 'seppia', $selected, 'reference') {
            Invoke-TunedReplay 'final' $case
        }
    }
    if ($Stage -in 'all','deep') {
        Invoke-TunedReplay 'deep' $selected 512 128
    }
    if ($Stage -in 'all','trace') {
        foreach ($trace in 'qindex','qselected','qfusion') {
            if (Test-Path -LiteralPath "$work/$trace.sqlite") { continue }
            $case = @{qindex='256-0'; qselected=$selected; qfusion='256-0-4'}[$trace]
            & $Nsight profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node `
                --capture-range=nvtx '--nvtx-capture=capture32@*' --capture-range-end=stop `
                --export=sqlite --output=".runtime/prefill/$trace" $python -X utf8 `
                scripts/prefill_bench.py --trace --tag trace $case
            if ($LASTEXITCODE -or !(Test-Path -LiteralPath "$work/$trace.sqlite")) {
                throw "Nsight capture failed for $case"
            }
        }
    }
} finally {
    Pop-Location
}
