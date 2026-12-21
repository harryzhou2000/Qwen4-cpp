# Keep the Qwen4 llama.cpp installation and its CUDA runtime intact.
$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path $PSScriptRoot -Parent) '.runtime/glimmer'
$packages = Join-Path $root 'packages'
$bin = Join-Path $root 'llama'
$tag = 'b13580'
$archives = @{
    "llama-$tag-bin-win-cuda-13.5-x64.zip" = 'b5abfa1ddd5087f58cfbcc8df3980b91ed4e805bf3ab0f05419a85674bfdbac0'
    'cudart-llama-bin-win-cuda-13.5-x64.zip' = 'c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba'
}
New-Item -ItemType Directory -Path $packages -Force | Out-Null
foreach ($name in $archives.Keys) {
    $path = Join-Path $packages $name
    if (!(Test-Path -LiteralPath $path)) {
        gh release download $tag --repo ggml-org/llama.cpp --pattern $name --dir $packages
        if ($LASTEXITCODE) { throw "Could not download $name" }
    }
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $archives[$name]) {
        throw "Unexpected SHA-256 for $path"
    }
    Expand-Archive -LiteralPath $path -DestinationPath $bin -Force
}
& (Join-Path $bin 'llama-server.exe') --version
if ($LASTEXITCODE) { throw 'llama-server startup failed' }
