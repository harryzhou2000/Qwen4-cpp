[CmdletBinding()]
param(
    [Parameter(Mandatory, Position=0)]
    [ValidateSet('llama', 'seppia', 'qwen4_fast')]
    [string]$Engine,
    [ValidateSet('0', '1', 'both')]
    [string]$Gpu,
    [ValidateRange(512, 1048576)]
    [int]$Context = 4096,
    [ValidateRange(1, 65535)]
    [int]$Port,
    [switch]$Speculative
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$runtime = Join-Path $root '.runtime'
$models = Join-Path $root 'models'
$model = Join-Path $models 'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
if (!$Gpu) { $Gpu = if ($Engine -eq 'qwen4_fast') { '1' } else { '0' } }
if (!$Port) { $Port = @{seppia=8003; qwen4_fast=8004; llama=8005}[$Engine] }
if ($Gpu -eq 'both' -and $Engine -ne 'llama') { throw 'The two-card profile requires llama.' }

$previousOrder = $env:CUDA_DEVICE_ORDER
$previousDevices = $env:CUDA_VISIBLE_DEVICES
try {
    $env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
    $env:CUDA_VISIBLE_DEVICES = if ($Gpu -eq 'both') { '0,1' } else { $Gpu }
    switch ($Engine) {
        'llama' {
            $program = Join-Path $runtime 'llama/llama-server.exe'
            $options = @('-m', $model, '-c', $Context, '-np', '1', '--lazy-mode', 'on',
                '--host', '127.0.0.1', '--port', $Port, '--reasoning', 'off', '-lv', '4')
            if ($Gpu -eq 'both') {
                $options += '--device', 'CUDA0,CUDA1', '--split-mode', 'layer', '--tensor-split', '3,1'
            } else {
                $options += '--device', 'CUDA0'
            }
            if ($Speculative) { $options += '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2' }
        }
        'seppia' {
            $program = Join-Path $runtime 'seppia/bin/seppia.exe'
            $drafter = if ($Speculative) { 'mtp' } else { 'none' }
            $options = @('serve', $model, '--embed-host', '--quant', 'kv=fp8', '--ctx', $Context,
                '--drafter', $drafter, '--vram-budget', 'auto', '--host', '127.0.0.1', '--port', $Port)
        }
        'qwen4_fast' {
            $program = Join-Path $root '.venv/Scripts/python.exe'
            $mode = if ($Speculative) { 'hybrid' } else { 'nospec' }
            $options = @('-X', 'utf8', (Join-Path $runtime 'qwen4_fast/tools/serve.py'), '--models-dir', $models,
                '--track', 'iq3_xxs', '--max-seq', $Context, '--kv', 'int8', '--mode', $mode,
                '--reasoning-effort', 'off', '--host', '127.0.0.1', '--port', $Port)
        }
    }
    & $program @options
    $result = $LASTEXITCODE
} finally {
    $env:CUDA_DEVICE_ORDER = $previousOrder
    $env:CUDA_VISIBLE_DEVICES = $previousDevices
}
exit $result
