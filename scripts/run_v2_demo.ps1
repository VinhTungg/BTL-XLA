param(
    [ValidateSet('oxford_iiit_pets', 'caltech101')]
    [string]$Dataset = 'oxford_iiit_pets',
    [ValidateSet('auto', 'cuda', 'cpu')]
    [string]$Device = 'auto',
    [int]$Port = 7860,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Continue'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonExe = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $pythonExe -PathType Leaf)) {
    throw "Không tìm thấy môi trường Python của project: $pythonExe"
}

Push-Location -LiteralPath $projectRoot
try {
    $demoArgs = @('-X', 'utf8', '-m', 'tacs.v2_demo', '--dataset', $Dataset, '--device', $Device, '--port', "$Port")
    if ($NoBrowser) { $demoArgs += '--no-browser' }
    & $pythonExe @demoArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Two-Stage v2 Demo dừng với mã $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
