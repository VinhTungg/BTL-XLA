$ErrorActionPreference = "Continue"
Set-Location "d:\BTL-XLA"

$env:PYTHONUNBUFFERED = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"

$outRoot = "artifacts\caltech_demo\seed44_tacs_paper_v1"
$logFile = Join-Path $outRoot "train.log"

$header = "`n=== LAUNCH PAPER TACS $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') (RTX 3050 6GB) ==="
$header | Tee-Object -FilePath $logFile -Append

& ".\.venv\Scripts\python.exe" -X utf8 -u -m tacs.caltech.run `
    --data-root data `
    --output-root $outRoot `
    --baseline tacs_paper `
    --epochs 100 `
    --batch-size 8 2>&1 | Tee-Object -FilePath $logFile -Append

$code = $LASTEXITCODE
"=== EXIT CODE $code at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" | Tee-Object -FilePath $logFile -Append
exit $code
