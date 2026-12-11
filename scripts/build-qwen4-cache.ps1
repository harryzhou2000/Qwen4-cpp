[CmdletBinding()]
param([string]$CudaPath = $env:CUDA_PATH)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$runtime = Join-Path $root '.runtime'
$revision = '9f4f8e7915a6c1ba014269e7958241ff3fecb8ea'
$archive = Join-Path $runtime "qwen4-cache-$revision.zip"
$sourceDir = Join-Path $runtime "cache-build/qwen4_fast-$revision"
if (!$CudaPath) { $CudaPath = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5' }
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs -or !(Test-Path "$CudaPath/bin/nvcc.exe")) { throw 'Install MSVC x64 build tools and set -CudaPath to a CUDA toolkit.' }
if (!(Test-Path $sourceDir)) {
    if (!(Test-Path $archive)) {
        curl.exe -fLsS --retry 2 "https://codeload.github.com/boxabirds/qwen4_fast/zip/$revision" -o "$archive.part"
        if ($LASTEXITCODE) { throw 'Downloading pinned qwen4_fast cache source failed.' }
        Move-Item -LiteralPath "$archive.part" -Destination $archive
    }
    Expand-Archive -LiteralPath $archive -DestinationPath (Join-Path $runtime 'cache-build')
}
$patch = Join-Path $PSScriptRoot 'qwen4-cache-usage.patch'
$oldVcvars = $env:Q4_CACHE_VCVARS
$oldCuda = $env:Q4_CACHE_CUDA
Push-Location $sourceDir
try {
    git init -q
    git apply --quiet --reverse --check $patch
    if ($LASTEXITCODE) {
        git apply $patch
        if ($LASTEXITCODE) { throw 'Cache accounting patch failed.' }
    }
    $env:Q4_CACHE_VCVARS = Join-Path $vs 'VC/Auxiliary/Build/vcvars64.bat'
    $env:Q4_CACHE_CUDA = $CudaPath
    @"
@echo off
call "%Q4_CACHE_VCVARS%"
if errorlevel 1 exit /b 1
set "PATH=%Q4_CACHE_CUDA%\bin;%Q4_CACHE_CUDA%\bin\x64;%PATH%"
nvcc -O3 -std=c++17 --use_fast_math -Icsrc -gencode arch=compute_89,code=sm_89 csrc\engine_iq.cu -lcublas -o qwen4_fast_iq.exe
"@ | Set-Content build-cache.cmd -Encoding ascii
    cmd /c build-cache.cmd
    if ($LASTEXITCODE) { throw 'Compiling the SM89 IQ worker failed.' }
    $dest = Join-Path $runtime 'qwen4_cache'
    New-Item -ItemType Directory -Force "$dest/tools" | Out-Null
    Copy-Item -LiteralPath 'tools/serve.py' -Destination "$dest/tools/"
    $dlls = Get-ChildItem "$CudaPath/bin" -Recurse -File -Include 'cublas64_*.dll','cublasLt64_*.dll','cudart64_*.dll'
    foreach ($dll in $dlls) { Copy-Item -LiteralPath $dll.FullName -Destination $dest -Force }
    Copy-Item -LiteralPath 'qwen4_fast_iq.exe' -Destination $dest -Force
} finally {
    $env:Q4_CACHE_VCVARS = $oldVcvars
    $env:Q4_CACHE_CUDA = $oldCuda
    Pop-Location
}
