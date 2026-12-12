# Optional late-run board telemetry. Pass the PID of the active llama-server.
param(
    [Parameter(Mandatory)][int]$ServerId,
    [string]$Log = '.runtime/coding/long.log',
    [string]$Output = '.runtime/followup/pcie.csv'
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) { throw "Already captured $Output" }
'time,phase,gen,width,gpu_pct,power_w,rx_mbs,tx_mbs,cpu_seconds' | Set-Content -LiteralPath $Output
while ($proc = Get-Process -Id $ServerId -ErrorAction SilentlyContinue) {
    if ($proc.ProcessName -ne 'llama-server') { throw 'Expected llama-server' }
    $phase = if (Select-String -LiteralPath $Log -Pattern 'primed llama-mtp-3' -Quiet) { 'followup' } else { 'prime' }
    $stamp = Get-Date -Format o
    $a = nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current,utilization.gpu,power.draw --format=csv,noheader,nounits -i 0
    $b = (nvidia-smi dmon -s t -i 0 -c 1 | Select-Object -Last 1).Trim() -split '\s+'
    if ($b.Length -eq 3) {
        "$stamp,$phase,$a,$($b[1]),$($b[2]),$($proc.CPU)" | Add-Content -LiteralPath $Output
    }
    Start-Sleep -Milliseconds 750
}
