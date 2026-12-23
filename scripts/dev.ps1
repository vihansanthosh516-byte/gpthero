# Start the GPTHero engine and the web app on Windows. Ctrl+C stops both.
#
#   powershell -ExecutionPolicy Bypass -File scripts\dev.ps1
#
# Env (all optional): PORT (web, default 3100), LITMUS_PORT (engine, default 8787; when another
# program holds it, the next free port is used), LITMUS_PYTHON (default .venv\Scripts\python.exe).
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$engine = Join-Path $root 'engine'
$web = Join-Path $root 'web'
$python = if ($env:LITMUS_PYTHON) { $env:LITMUS_PYTHON } else { Join-Path $root '.venv\Scripts\python.exe' }

if (-not (Test-Path $python)) { throw "Python not found: $python. Make .venv and install the requirements first." }
if (-not (Test-Path (Join-Path $web 'node_modules'))) { throw "Run 'pnpm install' in web\ first." }

function Test-PortBusy([int]$p) {
    [bool](Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue)
}

$webPort = if ($env:PORT) { [int]$env:PORT } else { 3100 }
if (Test-PortBusy $webPort) { throw "Web port $webPort is in use. Set `$env:PORT to another number." }

$enginePort = if ($env:LITMUS_PORT) { [int]$env:LITMUS_PORT } else { 8787 }
while (Test-PortBusy $enginePort) {
    Write-Host "engine: port $enginePort is used by another program, trying $($enginePort + 1)"
    $enginePort++
}
$engineUrl = "http://127.0.0.1:$enginePort"
$env:LITMUS_ENGINE_URL = $engineUrl
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:PYTHONUNBUFFERED = '1'

$logs = Join-Path $engine 'logs'
New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs 'engine.log'
Write-Host "engine: starting on $engineUrl (log: $log)"
$server = Start-Process -FilePath $python -PassThru -NoNewWindow -WorkingDirectory $engine `
    -ArgumentList '-m', 'uvicorn', 'main:app', '--host', '127.0.0.1', '--port', "$enginePort" `
    -RedirectStandardError $log -RedirectStandardOutput (Join-Path $logs 'engine.out.log')

try {
    $up = $false
    foreach ($i in 1..120) {
        if ($server.HasExited) { Get-Content $log -Tail 20; throw 'The engine stopped. See the lines above.' }
        try { Invoke-RestMethod "$engineUrl/v1/health" -TimeoutSec 2 | Out-Null; $up = $true; break }
        catch { Start-Sleep -Seconds 1 }
    }
    if (-not $up) { throw "The engine did not answer. See $log" }
    Write-Host "engine: up"
    Write-Host "web: open http://127.0.0.1:$webPort"
    Set-Location $web
    pnpm exec next dev -H 127.0.0.1 -p $webPort
}
finally {
    Set-Location $root
    # /T also stops the child processes of the engine
    if (-not $server.HasExited) { taskkill /PID $server.Id /T /F | Out-Null }
}
