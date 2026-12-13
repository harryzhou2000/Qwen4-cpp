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
    [switch]$Speculative,
    [ValidateSet('none', 'mtp', 'dflash2', 'hybrid')]
    [string]$Method,
    [ValidateSet('iq3_xxs', 'ud_iq4_xs')]
    [string]$Track = 'iq3_xxs',
    [ValidateSet('auto', 'stock', 'cached', 'tuned', 'wide', 'fp8', 'ldsm', 'mixed')]
    [string]$QwenBuild = 'auto',
    [switch]$Q8Draft,
    [ValidateSet('release', 'curve', 'tail', 'tailcurve', 'tailfork', 'tree', 'treecost', 'path', 'budget', 'repair', 'batch', 'bridge', 'lattice', 'packed', 'compact', 'handoff', 'ready', 'index', 'strided', 'delta', 'carry', 'treeconv', 'fulltree')]
    [string]$SeppiaBuild = 'release',
    [switch]$Bf16Gdn,
    [ValidateSet('iq4','iq3')]
    [string]$UnslothQuant
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$runtime = Join-Path $root '.runtime'
$hybridBuilds = @('budget', 'repair', 'batch', 'bridge', 'lattice', 'packed')
$branchBuilds = @('compact', 'handoff', 'ready', 'index', 'strided', 'delta', 'carry', 'treeconv', 'fulltree')
$models = Join-Path $root 'models'
$model = Join-Path $models 'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
if ($Q8Draft -and $QwenBuild -ne 'mixed') {
    throw 'The experimental Q8 draft profile requires -QwenBuild mixed.'
}
if ($Bf16Gdn -and $QwenBuild -notin 'wide', 'fp8', 'mixed') {
    throw 'The experimental BF16 GDN input projection requires -QwenBuild wide or fp8.'
}
if ($QwenBuild -in 'tuned', 'wide', 'fp8', 'ldsm', 'mixed') {
    if ($Engine -ne 'qwen4_fast' -or ($Gpu -and $Gpu -ne '0') -or
        ($Method -and $Method -notin 'dflash2', 'hybrid') -or $UnslothQuant -eq 'iq3' -or
        ($PSBoundParameters.ContainsKey('Track') -and $Track -ne 'ud_iq4_xs')) {
        throw 'Experimental qwen4_fast profiles require IQ4 with DFlash2 or hybrid on GPU 0.'
    }
    $Gpu = '0'
    $Track = 'ud_iq4_xs'
    if (!$Method) { $Method = 'dflash2' }
}
if ($SeppiaBuild -ne 'release') {
    if ($Engine -ne 'seppia' -or ($Gpu -and $Gpu -ne '0') -or
        ($Method -and $Method -ne 'dflash2') -or $UnslothQuant -eq 'iq3' -or
        ($PSBoundParameters.ContainsKey('Track') -and $Track -ne 'ud_iq4_xs')) {
        throw 'Experimental Seppia profiles require IQ4 with DFlash2 on GPU 0.'
    }
    $Method = 'dflash2'
}
if ($UnslothQuant -eq 'iq3') {
    $model = Join-Path $models 'UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf'
}
if ($UnslothQuant) { $Track = if ($UnslothQuant -eq 'iq4') { 'ud_iq4_xs' } else { 'iq3_xxs' } }
if (!$Gpu) { $Gpu = if ($Engine -eq 'qwen4_fast') { '1' } else { '0' } }
if (!$Port) { $Port = @{seppia=8003; qwen4_fast=8004; llama=8005}[$Engine] }
if ($Gpu -eq 'both' -and $Engine -ne 'llama') { throw 'The two-card profile requires llama.' }
if (!$Method) {
    $Method = if (!$Speculative) { 'none' } elseif ($Engine -eq 'qwen4_fast') { 'hybrid' } else { 'mtp' }
}
if ($Method -eq 'mtp' -and $Engine -eq 'qwen4_fast') { throw 'This native pack omits the MTP head.' }
if ($Method -eq 'hybrid' -and $Engine -ne 'qwen4_fast') { throw 'This hybrid profile requires qwen4_fast.' }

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
            if ($Method -eq 'mtp') { $options += '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2' }
            if ($Method -eq 'dflash2') {
                $options += '--spec-type', 'draft-dflash2', '--spec-draft-model', (Join-Path $models 'dflash2-gguf/dflash2.gguf'), '--spec-draft-n-max', '7'
            }
        }
        'seppia' {
            $program = Join-Path $runtime 'seppia/bin/seppia.exe'
            $options = @('serve', $model, '--embed-host', '--quant', 'dense=bf16,kv=fp8,draft=int8', '--ctx', $Context,
                '--drafter', $Method, '--vram-budget', 'auto', '--host', '127.0.0.1', '--port', $Port)
            if ($Method -eq 'dflash2') { $options += '--drafter-path', (Join-Path $models 'dflash2') }
            if ($SeppiaBuild -ne 'release') {
                $program = Join-Path $runtime "seppia-ab/$SeppiaBuild.exe"
                if (!(Test-Path -LiteralPath $program)) {
                    $builder = switch ($SeppiaBuild) {
                        'curve' { 'build_seppia_decode.py' }
                        { $_ -in $hybridBuilds } { 'build_hybrid.py' }
                        { $_ -in $branchBuilds } { 'build_branch.py' }
                        { $_ -in 'tree', 'treecost', 'path' } { 'build_seppia_tree.py' }
                        default { 'build_qsa_tail.py' }
                    }
                    throw "Build the worker with python scripts/$builder $SeppiaBuild first."
                }
                $options += '--draft-tokens', '7'
                if ($SeppiaBuild -in 'tree', 'treecost', 'path' -or $SeppiaBuild -in $hybridBuilds -or $SeppiaBuild -in $branchBuilds) {
                    Write-Warning 'Experimental tree verification requires greedy requests with temperature 0, no penalties and no grammar.'
                }
            }
            if ($Method -eq 'mtp' -and $PSBoundParameters.ContainsKey('Method')) {
                $options += '--draft-tokens', '2'
            }
        }
        'qwen4_fast' {
            $program = Join-Path $root '.venv/Scripts/python.exe'
            $server = Join-Path $runtime 'qwen4_fast/tools/serve.py'
            $cachedWorker = Join-Path $runtime 'qwen4_cache/qwen4_fast_iq.exe'
            if ($QwenBuild -eq 'cached' -or ($QwenBuild -eq 'auto' -and $Gpu -eq '0' -and (Test-Path $cachedWorker))) {
                if ($Gpu -ne '0') { throw 'The local prefix-cache build targets the SM89 RTX 4080.' }
                if (!(Test-Path $cachedWorker)) { throw 'Run scripts/build-qwen4-cache.ps1 first.' }
                $server = Join-Path $runtime 'qwen4_cache/tools/serve.py'
            }
            $mode = if ($Method -eq 'none') { 'nospec' } else { $Method }
            $options = @('-X', 'utf8', $server, '--models-dir', $models,
                '--track', $Track, '--max-seq', $Context, '--kv', 'int8', '--mode', $mode,
                '--reasoning-effort', 'off', '--host', '127.0.0.1', '--port', $Port)
            if ($QwenBuild -in 'tuned', 'wide', 'fp8', 'ldsm', 'mixed') {
                $binary = Join-Path $runtime "qwen4_cache/qwen4_fast_iq_${QwenBuild}.exe"
                if ($QwenBuild -eq 'ldsm') {
                    $binary = Join-Path $runtime 'prefill/attention/attention1.exe'
                    if (!(Test-Path $binary)) { throw 'Run scripts/build_attention.py --mode 1 first.' }
                }
                if ($QwenBuild -eq 'mixed') {
                    $binary = Join-Path $runtime 'prefill/attention/mixed.exe'
                    if (!(Test-Path $binary)) { throw 'Run scripts/build_attention.py --mode 1 --fp8 first.' }
                }
                $expertMode = if ($QwenBuild -eq 'tuned') { '0' } else { '5' }
                $projectionMode = if ($Bf16Gdn -or $QwenBuild -eq 'mixed') { '3' } else { '0' }
                if (!(Test-Path $binary)) { throw "Build $QwenBuild with scripts/build_prefill.py first." }
                $options[2] = Join-Path $PSScriptRoot 'serve_tuned.py'
                $native = Join-Path $models 'ud_iq4_xs/qwen4_ud_iq4xs.q4iq'
                $ple = Join-Path $models 'iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf'
                $draft = Join-Path $models 'iq3_xxs/dflash2_q4.q4iq'
                if ($Q8Draft) {
                    $draft = Join-Path $runtime 'prefill/attention/dflash2_q8.q4iq'
                    if (!(Test-Path $draft)) { throw 'Run scripts/pack_draft_q8.py first.' }
                }
                $command = @($binary, '--model', $native, '--ple-gguf', $ple, '--dflash', $draft,
                    '--max-seq', "$Context", '--kv', 'int8', '--serve-stdin', '--allow-sampling',
                    '--pf-rows', '2048', '--pf-queries', '256', '--pf-moe', $expertMode,
                    '--decode-opt', '0', '--pf-kv', '1', '--pf-bf16', $projectionMode) | ForEach-Object {
                    '"' + $_.Replace('\', '/') + '"'
                }
                $options += '--engine-cmd', ($command -join ' ')
            } elseif ($UnslothQuant -eq 'iq3') {
                $native = Join-Path $models 'UD-IQ3_XXS/canonical.q4iq'
                if (!(Test-Path $native)) { throw "Missing repacked Unsloth IQ3 at $native" }
                $binary = Join-Path (Split-Path (Split-Path $server)) 'qwen4_fast_iq.exe'
                $ple = Join-Path $models 'iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf'
                $draft = Join-Path $models 'iq3_xxs/dflash2_q4.q4iq'
                $command = @($binary, '--model', $native, '--ple-gguf', $ple, '--dflash', $draft,
                    '--max-seq', "$Context", '--kv', 'int8', '--serve-stdin') | ForEach-Object {
                    '"' + $_.Replace('\', '/') + '"'
                }
                $options += '--engine-cmd', ($command -join ' ')
            }
        }
    }
    & $program @options
    $result = $LASTEXITCODE
} finally {
    $env:CUDA_DEVICE_ORDER = $previousOrder
    $env:CUDA_VISIBLE_DEVICES = $previousDevices
}
exit $result
