# Run after downloading canonical Unsloth UD-IQ4_XS and the RadixArk DFlash2 files.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$dest = Join-Path $root '.runtime/coding'
$python = Join-Path $root '.venv/Scripts/python.exe'
$term = Join-Path $dest 'Strata-84b1e8307f54/terminal'
$bin = Join-Path $dest 'strata'
$shard = (Get-Item "$root/models/UD-IQ4_XS/*00001*.gguf").FullName
$draft = Join-Path $root 'models/dflash2'
New-Item -ItemType Directory -Force $bin | Out-Null
function Assert-CodingStep {
    if ($LASTEXITCODE -ne 0) { throw "Preparation failed with exit code $LASTEXITCODE" }
}
if (!(Test-Path "$dest/strata.tar.gz")) {
    gh release download v0.2.29 --repo Niko1221/Strata --pattern strata-q4-lite-0.1.77-windows-x86_64-cuda-cuda13.tar.gz --output "$dest/strata.tar.gz"
    Assert-CodingStep
}
if ((Get-FileHash "$dest/strata.tar.gz").Hash -ne '01fadbf3d2e33d00c9a1be936c80a99563525a59e82b1d6fd6141341fc52b808') { throw 'Unexpected Strata package' }
if (!(Test-Path "$bin/strata.exe")) {
    tar -xf "$dest/strata.tar.gz" -C $bin
    Assert-CodingStep
}
if (!(Test-Path "$term/tools/iq_pack.py")) {
    curl.exe -fLsS --retry 2 https://codeload.github.com/Niko1221/Strata/zip/84b1e8307f54 -o "$dest/source.zip"
    Assert-CodingStep
    tar -xf "$dest/source.zip" -C $dest --include '*/terminal/*'
    Assert-CodingStep
}
if (!(Test-Path "$dest/trunk40.gguf")) {
    & $python -X utf8 "$term/tools/qwen4_split_gguf.py" --gguf $shard --out "$dest/trunk40.gguf"
    Assert-CodingStep
}
if (!(Test-Path "$dest/pack/native_experts.txt")) {
    & $python -X utf8 "$term/tools/iq_pack.py" --gguf "$dest/trunk40.gguf" --out "$dest/pack" --compat-bf16
    Assert-CodingStep
}
if (!(Test-Path "$dest/mtp/experts.txt")) {
    & $python -X utf8 "$term/tools/qwen4_mtp_rt.py" --gguf $shard --out "$dest/mtp" --experts native
    Assert-CodingStep
}
if (!(Test-Path "$dest/df.pack")) {
    & $python -X utf8 "$term/tools/dflash2_pack.py" "$draft/model.safetensors" "$draft/config.json" "$dest/df.pack" --q4_0
    Assert-CodingStep
}
