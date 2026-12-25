$ErrorActionPreference = "Stop"
$script = Join-Path $PSScriptRoot "start-service.ps1"

function Show-Error([string]$message) {
    Add-Type -AssemblyName System.Windows.Forms
    [System.Windows.Forms.MessageBox]::Show(
        "启动七圣召唤采集服务失败：`n$message",
        "七圣召唤采集",
        [System.Windows.Forms.MessageBoxButtons]::OK,
        [System.Windows.Forms.MessageBoxIcon]::Error
    ) | Out-Null
}

try {
    $principal = New-Object System.Security.Principal.WindowsPrincipal(
        [System.Security.Principal.WindowsIdentity]::GetCurrent()
    )
    $isAdmin = $principal.IsInRole(
        [System.Security.Principal.WindowsBuiltInRole]::Administrator
    )
    if ($isAdmin) {
        & $script -Notify
        if (-not $?) { exit 1 }
    } else {
        $scriptCommand = @(
            "-NoProfile",
            "-ExecutionPolicy", "Bypass",
            "-File", "`"$PSCommandPath`""
        )
        Start-Process -FilePath "powershell.exe" -Verb RunAs `
            -ArgumentList $scriptCommand -Wait
    }
} catch {
    Show-Error $_.Exception.Message
    exit 1
}
