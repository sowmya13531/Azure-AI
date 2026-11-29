# Bring up the local stack: DTS emulator + Azurite, then the Functions host on :7071.
# Run from anywhere. Requires a reboot to have happened after 'wsl --install'.

$ErrorActionPreference = "Stop"
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")

$root = Split-Path -Parent $PSScriptRoot

# 1. Docker engine
Write-Host "Waiting for Docker engine..." -ForegroundColor Cyan
if (-not (Get-Process "Docker Desktop" -ErrorAction SilentlyContinue)) {
    Start-Process "C:\Program Files\Docker\Docker\Docker Desktop.exe"
}
$ready = $false
foreach ($i in 1..90) {
    docker info 2>$null | Out-Null
    if ($?) { $ready = $true; break }
    Start-Sleep -Seconds 5
}
if (-not $ready) { throw "Docker engine did not come up. Open Docker Desktop and check its status." }
Write-Host "Docker ready." -ForegroundColor Green

# 2. Backing containers (README:275-276)
foreach ($c in @(
    @{ name = "dtsemulator"; args = @("-p","8080:8080","-p","8082:8082","mcr.microsoft.com/dts/dts-emulator:latest") },
    @{ name = "azurite";     args = @("-p","10000:10000","-p","10001:10001","-p","10002:10002","mcr.microsoft.com/azure-storage/azurite") }
)) {
    $existing = docker ps -aq -f "name=^$($c.name)$"
    if ($existing) {
        Write-Host "Starting existing container $($c.name)..." -ForegroundColor Cyan
        docker start $c.name | Out-Null
    } else {
        Write-Host "Creating container $($c.name)..." -ForegroundColor Cyan
        docker run -d --name $c.name @($c.args) | Out-Null
    }
}

# 3. Functions host
Write-Host "Starting Functions host on http://localhost:7071 ..." -ForegroundColor Cyan
Set-Location (Join-Path $root "durable-app")
$env:VIRTUAL_ENV = Join-Path $root ".venv"
$env:Path = (Join-Path $env:VIRTUAL_ENV "Scripts") + ";" + $env:Path
func start
