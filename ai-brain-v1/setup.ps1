$ErrorActionPreference = "Stop"

$projectRoot = $PSScriptRoot
$backendRoot = Join-Path $projectRoot "backend"
$frontendRoot = Join-Path $projectRoot "frontend"
$venvPython = Join-Path $backendRoot ".venv\Scripts\python.exe"

$pythonCommand = $null
$pythonPrefix = @()
if (Test-Path -LiteralPath $venvPython) {
    $pythonCommand = $venvPython
}
else {
    $pythonLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pythonLauncher) {
        foreach ($version in @("3.14", "3.13", "3.12", "3.11")) {
            & $pythonLauncher.Source "-$version" --version *> $null
            if ($LASTEXITCODE -eq 0) {
                $pythonCommand = $pythonLauncher.Source
                $pythonPrefix = @("-$version")
                break
            }
        }
    }

    if (-not $pythonCommand) {
        $pythonExecutable = Get-Command python -ErrorAction SilentlyContinue
        if ($pythonExecutable) {
            $versionOutput = & $pythonExecutable.Source --version 2>&1
            if ($versionOutput -match "Python 3\.(1[1-9]|[2-9]\d)(\.|$)") {
                $pythonCommand = $pythonExecutable.Source
            }
        }
    }

    if (-not $pythonCommand) {
        throw "Python 3.11 or newer is required. Install Python from https://www.python.org/downloads/ and rerun setup.ps1."
    }
}

$nodeCommand = Get-Command node -ErrorAction SilentlyContinue
if (-not $nodeCommand) {
    throw "Node.js 20 or newer is required. Install it from https://nodejs.org/ and rerun setup.ps1."
}
$nodeVersion = & $nodeCommand.Source --version
if ($nodeVersion -notmatch "^v?(\d+)" -or [int]$Matches[1] -lt 20) {
    throw "Node.js 20 or newer is required. Detected: $nodeVersion"
}

if (-not (Test-Path -LiteralPath $venvPython)) {
    Write-Host "Creating the backend Python environment..."
    & $pythonCommand @pythonPrefix -m venv (Join-Path $backendRoot ".venv")
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create the Python environment."
    }
}

Write-Host "Installing backend packages..."
& $venvPython -m pip install -r (Join-Path $backendRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    throw "Backend package installation failed."
}

if (-not (Test-Path -LiteralPath (Join-Path $backendRoot ".env"))) {
    Copy-Item (Join-Path $backendRoot ".env.example") (Join-Path $backendRoot ".env")
}

$envPath = Join-Path $backendRoot ".env"
$settings = [System.Collections.Generic.List[string]]::new()
foreach ($line in (Get-Content -LiteralPath $envPath)) {
    [void]$settings.Add($line)
}

function Get-EnvSetting([string]$Name) {
    foreach ($line in $settings) {
        if ($line -match "^\s*$([regex]::Escape($Name))\s*=\s*(.*)$") {
            return $Matches[1].Trim().Trim('"').Trim("'")
        }
    }
    return ""
}

function Set-EnvSetting([string]$Name, [string]$Value) {
    $escaped = $Value.Replace("\", "\\").Replace('"', '\"')
    $newLine = "$Name=`"$escaped`""
    for ($index = 0; $index -lt $settings.Count; $index++) {
        if ($settings[$index] -match "^\s*$([regex]::Escape($Name))\s*=") {
            $settings[$index] = $newLine
            return
        }
    }
    [void]$settings.Add($newLine)
}

function Read-PrivateValue([string]$Prompt, [int]$MinimumLength = 1) {
    do {
        $secureValue = Read-Host -Prompt $Prompt -AsSecureString
        $pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureValue)
        try {
            $value = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer)
        }
        finally {
            [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer)
        }
        if ($value.Length -lt $MinimumLength) {
            Write-Warning "Please enter at least $MinimumLength characters."
        }
    } while ($value.Length -lt $MinimumLength)
    return $value
}

if ([string]::IsNullOrWhiteSpace((Get-EnvSetting "GEMINI_API_KEY"))) {
    Write-Host "Each installation needs its own Gemini API key. Get one from https://aistudio.google.com/apikey."
    $apiKey = Read-PrivateValue "Gemini API key"
    Set-EnvSetting "GEMINI_API_KEY" $apiKey
    $apiKey = $null
}

$adminPasscode = Get-EnvSetting "ADMIN_PASSCODE"
if ([string]::IsNullOrWhiteSpace($adminPasscode) -or $adminPasscode.StartsWith("change-this", [StringComparison]::OrdinalIgnoreCase)) {
    Write-Host "Choose a private admin passcode for this laptop (at least 12 characters)."
    $adminPasscode = Read-PrivateValue "Admin passcode" 12
    Set-EnvSetting "ADMIN_PASSCODE" $adminPasscode
    $adminPasscode = $null
}

$tokenSecret = Get-EnvSetting "ADMIN_TOKEN_SECRET"
if ([string]::IsNullOrWhiteSpace($tokenSecret) -or $tokenSecret.StartsWith("set-a-long-random-secret", [StringComparison]::OrdinalIgnoreCase)) {
    $tokenSecret = (& $venvPython -c "import secrets; print(secrets.token_urlsafe(48))").Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($tokenSecret)) {
        throw "Could not generate the local token signing secret."
    }
    Set-EnvSetting "ADMIN_TOKEN_SECRET" $tokenSecret
    $tokenSecret = $null
}

[System.IO.File]::WriteAllLines(
    $envPath,
    $settings.ToArray(),
    [System.Text.UTF8Encoding]::new($false)
)

$npmCommand = Get-Command npm -ErrorAction SilentlyContinue
if (-not $npmCommand) {
    throw "npm was not found. Reinstall Node.js 20 or newer, open a new PowerShell window, and rerun setup.ps1."
}
Write-Host "Installing frontend packages..."
Push-Location $frontendRoot
try {
    & $npmCommand.Source install
    if ($LASTEXITCODE -ne 0) {
        throw "Frontend package installation failed."
    }
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "Setup complete. Start the app with: .\start.ps1"
Write-Host "Your API key, admin passcode, and data stay on this laptop in backend\.env and backend\data\."
