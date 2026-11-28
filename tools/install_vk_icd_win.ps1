# Configure Windows Vulkan loader to use nvFwd's Vulkan ICD (nvfwd_vk.dll).
param(
    [string]$ManifestPath = "",
    [string]$HostAddr = "",
    [switch]$RegisterHklm,
    [switch]$PersistEnv,
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"

function Resolve-Manifest([string]$Given) {
    if ($Given -and (Test-Path -LiteralPath $Given)) {
        return (Resolve-Path -LiteralPath $Given).Path
    }
    $local = Join-Path $PSScriptRoot "nvfwd_vk_icd.json"
    if (Test-Path -LiteralPath $local) { return (Resolve-Path -LiteralPath $local).Path }
    $built = Join-Path $PSScriptRoot "..\build\win\nvfwd_vk_icd.json"
    if (Test-Path -LiteralPath $built) { return (Resolve-Path -LiteralPath $built).Path }
    throw "nvfwd_vk_icd.json not found; pass -ManifestPath or build first."
}

$RegKey = "HKLM:\SOFTWARE\Khronos\Vulkan\Drivers"

if ($Uninstall) {
    $env:VK_ICD_FILENAMES = $null
    if ($PersistEnv) {
        [Environment]::SetEnvironmentVariable("VK_ICD_FILENAMES", $null, "Machine")
    }
    if ($RegisterHklm -and (Test-Path -LiteralPath $RegKey)) {
        $resolved = if ($ManifestPath) { $ManifestPath } else { Join-Path $PSScriptRoot "nvfwd_vk_icd.json" }
        if (Get-ItemProperty -LiteralPath $RegKey -Name $resolved -ErrorAction SilentlyContinue) {
            Remove-ItemProperty -LiteralPath $RegKey -Name $resolved
        }
    }
    Write-Output "nvFwd Vulkan ICD configuration cleared."
    exit 0
}

$JsonPath = Resolve-Manifest $ManifestPath
$DllPath = Join-Path (Split-Path -Parent $JsonPath) "nvfwd_vk.dll"
if (-not (Test-Path -LiteralPath $DllPath)) {
    throw "Missing nvfwd_vk.dll next to $JsonPath"
}

$env:VK_ICD_FILENAMES = $JsonPath
Write-Output "Set process VK_ICD_FILENAMES=$JsonPath"

if ($HostAddr) {
    $env:GPUMIXER_HOST = $HostAddr
    Write-Output "Set process GPUMIXER_HOST=$HostAddr"
}

if ($PersistEnv) {
    [Environment]::SetEnvironmentVariable("VK_ICD_FILENAMES", $JsonPath, "Machine")
    if ($HostAddr) {
        [Environment]::SetEnvironmentVariable("GPUMIXER_HOST", $HostAddr, "Machine")
    }
    Write-Output "Persisted Machine environment variables."
}

if ($RegisterHklm) {
    if (-not (Test-Path -LiteralPath $RegKey)) {
        New-Item -Path $RegKey -Force | Out-Null
    }
    New-ItemProperty -Path $RegKey -Name $JsonPath -Value 0 -PropertyType DWord -Force | Out-Null
    Write-Output "Registered ICD in $RegKey"
}
