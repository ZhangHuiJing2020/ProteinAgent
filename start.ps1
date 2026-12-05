param(
    [switch]$Lan,
    [int]$Port = 8000
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$evolvePython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $evolvePython)) {
    Write-Error '请先按 README 创建 .venv 并安装依赖。'
}
if (-not (Test-Path -LiteralPath 'outputs/forest.joblib') -or -not (Test-Path -LiteralPath 'data/processed/gb1.csv')) {
    & $evolvePython -m evolvelab.cli prepare
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $evolvePython -m evolvelab.cli train
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$evolveBindAddress = if ($Lan) { '0.0.0.0' } else { '127.0.0.1' }
if ($Lan) {
    Write-Host "LAN mode: open http://<this computer's LAN IPv4>:$Port from the same network."
    Write-Host 'If blocked, allow this port on the Windows Private network only; see docs/DEPLOYMENT.md.'
}
& $evolvePython -m evolvelab.cli serve --host $evolveBindAddress --port $Port
