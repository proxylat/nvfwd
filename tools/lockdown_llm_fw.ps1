param(
    [Parameter(Mandatory=$true)][string]$LlamaExe,
    [Parameter(Mandatory=$true)][string]$VmIp,
    [int]$Port = 18089
)

$ErrorActionPreference = "Stop"
$exe = (Resolve-Path $LlamaExe).Path

# Remove previous rules if re-running
Remove-NetFirewallRule -DisplayName "nvFwd-LLM-Block-Outbound" -ErrorAction SilentlyContinue
Remove-NetFirewallRule -DisplayName "nvFwd-LLM-Allow-VM-Inbound" -ErrorAction SilentlyContinue

# 1. Block ALL outbound traffic from llama-server.exe (prevents data exfiltration)
New-NetFirewallRule -DisplayName "nvFwd-LLM-Block-Outbound" `
    -Direction Outbound -Action Block -Program $exe -Profile Any | Out-Null

# 2. Allow inbound TCP ONLY from the Linux VM IP on the LLM port
New-NetFirewallRule -DisplayName "nvFwd-LLM-Allow-VM-Inbound" `
    -Direction Inbound -Action Allow -Protocol TCP -LocalPort $Port `
    -RemoteAddress $VmIp -Program $exe -Profile Any | Out-Null

Write-Host "Firewall locked down for $exe (Outbound: BLOCKED, Inbound: $VmIp -> :$Port ONLY)"
