param(
    [switch]$Build,
    [switch]$Notify
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Python virtual environment not found: $python"
}

$arguments = @("-m", "arena.gcg_capture_service", "--start")
if ($Build) {
    $arguments += "--build"
}
function Show-Result([string]$message, [bool]$error = $false) {
    if (-not $Notify) { return }
    Add-Type -AssemblyName System.Windows.Forms
    Add-Type -AssemblyName System.Drawing
    $box = New-Object System.Windows.Forms.NotifyIcon
    try {
        $box.Icon = [System.Drawing.SystemIcons]::Information
        $box.BalloonTipTitle = "七圣召唤采集"
        $box.BalloonTipText = $message
        $box.BalloonTipIcon = if ($error) {
            [System.Windows.Forms.ToolTipIcon]::Error
        } else {
            [System.Windows.Forms.ToolTipIcon]::Info
        }
        $box.Visible = $true
        $box.ShowBalloonTip(5000)
        Start-Sleep -Milliseconds 5500
    } finally {
        $box.Visible = $false
        $box.Dispose()
    }
}
$result = $null
$failure = $null
Push-Location $root
try {
    $output = & $python @arguments 2>&1
    $result = ($output | Out-String).Trim() | ConvertFrom-Json
    $output | Write-Output
    if ($LASTEXITCODE -ne 0) {
        throw ($output | Out-String).Trim()
    }
} catch {
    $failure = $_.Exception.Message
} finally {
    Pop-Location
}
if ($Notify) {
    if ($failure) {
        Show-Result ("启动失败：" + $failure) $true
    } elseif ($result.status -eq "already_running") {
        Show-Result "采集服务已经在运行。`n状态：$($result.status)"
    } elseif ($result.status -eq "listening") {
        Show-Result "采集服务已启动，正在监听。`n可以先录屏，再登录游戏完成一局。"
    } else {
        Show-Result "启动结果：$($result | ConvertTo-Json -Compress)"
    }
}
if ($failure) { exit 1 }
