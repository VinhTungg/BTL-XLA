$ErrorActionPreference = "Continue"
Set-Location "d:\BTL-XLA"

$env:PYTHONUNBUFFERED = "1"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"

$outRoot = "artifacts\pets_bench\seed44_ep50_v1"
New-Item -ItemType Directory -Force -Path $outRoot | Out-Null
$logFile = Join-Path $outRoot "train.log"

"`n=== LAUNCH PETS ALL-4 (50ep) $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" | Tee-Object -FilePath $logFile -Append

& ".\.venv\Scripts\python.exe" -X utf8 -u -m tacs.pets.run `
    --data-root data `
    --output-root $outRoot `
    --baseline all4 `
    --epochs 50 `
    --seed 44 2>&1 | Tee-Object -FilePath $logFile -Append

if ($LASTEXITCODE -eq 0) {
    "`n=== RUNNING FINAL TEST EVAL (3,669 IMAGES) ===" | Tee-Object -FilePath $logFile -Append
    & ".\.venv\Scripts\python.exe" -X utf8 -u scripts/eval_pets_test_final.py `
        --data-root data `
        --run-root $outRoot `
        --output artifacts/pets_bench/pets_test3669_all4models.json `
        --batch-size 32 2>&1 | Tee-Object -FilePath $logFile -Append
}

"=== FINISHED CODE=$LASTEXITCODE at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" | Tee-Object -FilePath $logFile -Append
exit $LASTEXITCODE
