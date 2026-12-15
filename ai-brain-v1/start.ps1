param(
    [ValidateSet("backend", "frontend")]
    [string]$Service
)

$ErrorActionPreference = "Stop"
$projectRoot = $PSScriptRoot

if ($Service -eq "backend") {
    $backendRoot = Join-Path $projectRoot "backend"
    Set-Location -LiteralPath $backendRoot
    & (Join-Path $backendRoot ".venv\Scripts\python.exe") -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
    exit $LASTEXITCODE
}

if ($Service -eq "frontend") {
    $frontendRoot = Join-Path $projectRoot "frontend"
    Set-Location -LiteralPath $frontendRoot
    npm run dev -- --host 127.0.0.1 --strictPort
    exit $LASTEXITCODE
}

$venvPython = Join-Path $projectRoot "backend\.venv\Scripts\python.exe"
$envFile = Join-Path $projectRoot "backend\.env"
$nodeModules = Join-Path $projectRoot "frontend\node_modules"
if (-not (Test-Path -LiteralPath $venvPython) -or -not (Test-Path -LiteralPath $envFile) -or -not (Test-Path -LiteralPath $nodeModules)) {
    throw "Project setup is incomplete. Run .\setup.ps1 first."
}

$shell = Get-Command powershell.exe -ErrorAction SilentlyContinue
if (-not $shell) {
    $shell = Get-Command pwsh.exe -ErrorAction SilentlyContinue
}
if (-not $shell) {
    throw "PowerShell was not found."
}

$scriptPath = $PSCommandPath
$backendArgs = '-NoExit -ExecutionPolicy Bypass -File "{0}" -Service backend' -f $scriptPath
$frontendArgs = '-NoExit -ExecutionPolicy Bypass -File "{0}" -Service frontend' -f $scriptPath
Start-Process -FilePath $shell.Source -ArgumentList $backendArgs
Start-Process -FilePath $shell.Source -ArgumentList $frontendArgs

Write-Host "Starting the local API and web app..."
$frontendReady = $false
$apiReady = $false
for ($attempt = 0; $attempt -lt 60; $attempt++) {
    try {
        $response = Invoke-WebRequest -Uri "http://127.0.0.1:5173/" -TimeoutSec 2 -UseBasicParsing
        if ($response.StatusCode -eq 200) {
            $frontendReady = $true
        }
    }
    catch {
        $frontendReady = $false
    }
    try {
        $response = Invoke-WebRequest -Uri "http://127.0.0.1:8000/health" -TimeoutSec 2 -UseBasicParsing
        if ($response.StatusCode -eq 200) {
            $apiReady = $true
        }
    }
    catch {
        $apiReady = $false
    }
    if ($frontendReady -and $apiReady) {
        break
    }
    Start-Sleep -Seconds 1
}

if (-not $frontendReady) {
    Write-Warning "The web app did not respond yet. Check the frontend terminal for startup errors."
    return
}
if (-not $apiReady) {
    Write-Warning "The API did not respond yet. Check the backend terminal before signing in."
}

Start-Process "http://127.0.0.1:5173/"
Write-Host "AI Brain is open at http://127.0.0.1:5173/"
Write-Host "Keep both service windows open. Close them to stop the local app."
