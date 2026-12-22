# Why resident inference still needs Windows commit

The 32 GiB 4080 has enough device memory for NC3. Windows also tracks committed backing for allocations. An application can hit that limit while Task Manager still shows plenty of available physical RAM. Microsoft describes how [WDDM backs graphics allocations](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/sharing-backing-store-with-kmd) and how to interpret [the system commit limit](https://learn.microsoft.com/en-us/troubleshoot/windows-client/performance/introduction-to-the-page-file).

Seppia already maps the source weights read-only. In this revision, `src/core/safetensors.cpp` owns the mapping, `src/core/os/mapped.cpp` uses `CreateFileMappingW` and `MapViewOfFile`, and `src/models/nemotronh/load.cpp` uploads the resident tensors. The Windows probe below separates the cost of those operations.

## What we measured

Each of nine fresh processes read one byte per page from the same 1 GiB file slice. After measuring the mapping, each process allocated and populated a separate 1 GiB CUDA buffer. The table shows process private commit deltas in MiB on driver 610.88, in WDDM mode on the RTX 4080. The CUDA measurements are relative to the already mapped, warmed process. [Recorded samples](wddm.csv) include the change in device memory and global Windows counters. Other applications also use the latter counters.

| Operation | Run 1 | Run 2 | Run 3 | Change in used VRAM |
|---|---:|---:|---:|---:|
| Read-only map and read, range across the three methods | 2.00 | 2.00–2.01 | 2.00 | 0 |
| GPU address reservation only | 0 | 0 | 0 | 0 |
| Ordinary allocation plus upload | 1,026.01 | 1,026.01 | 1,026.01 | 1,024 |
| Physical GPU allocation, mapping and upload | 1,026.01 | 1,026.00 | 1,026.01 | 1,024 |
| Async pool allocation plus upload | 1,040.68 | 1,040.66 | 1,040.67 | 1,024 |

The private charge was already present before the upload. Reserving virtual addresses was cheap, but `cuMemCreate` committed about 1 GiB when it requested physical device memory. The file-backed mapping kept private commit small even while it pulled file pages into the Windows cache. A host-mapped zero-copy layer would still have to read host memory over PCIe, which would change a resident comparison.

This measures the particular Windows driver, device, CUDA calls and allocation size. It does not imply a universal ratio on other platforms. The benchmark normally stops at 2.5 GiB of remaining commit. The retries for resident comparisons used a smaller 1.25 GiB threshold. This is a local safety margin while other processes are active. It is separate from model memory and from the software placement budgets.

## Reproduce

Use an x64 Visual Studio developer PowerShell with the CUDA SDK, in the benchmark repository. Set `$model` and `$work` as in the [campaign instructions](reproduce.md). Each process needs a free CUDA device and several GiB of Windows commit. No settings or weight files are modified.

```powershell
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "0"
cl /nologo /O2 /EHsc /std:c++17 /W4 /utf-8 "/I$env:CUDA_PATH\include" scripts/nc3_wddm.cpp "$env:CUDA_PATH\lib\x64\cuda.lib" psapi.lib "/Fo$work/wddm.obj" "/Fe$work/wddm.exe"
if ($LASTEXITCODE) { throw "Build failed" }
$samples = foreach ($i in 1..3) {
    foreach ($method in "basic","vmm","async") {
        $rows = & "$work/wddm.exe" "$model/model-00001-of-00003.safetensors" $method
        if ($LASTEXITCODE) { throw "Probe failed for $method" }
        $rows | ConvertFrom-Csv | Select-Object @{n='run';e={$i}},@{n='test';e={$method}},*
    }
}
$samples | Export-Csv "$work/wddm.csv" -NoTypeInformation -Encoding ascii
```

The program reads process `PrivateUsage`, global `CommitTotal`, available physical pages and CUDA device free bytes. System and physical memory deltas can go negative as other processes release memory. Driver pools can retain pages after a free, which is why each method starts in a clean process.
