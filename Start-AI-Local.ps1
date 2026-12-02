# Start-AI-Local.ps1
# Script khoi dong AI service (HomeRepair-AI / PhoBERT) local
# Chay (tu thu muc AI_RIENG): .\Start-AI-Local.ps1

$port = 8000

$aiDir = Join-Path $PSScriptRoot "HomeRepair-AI"

if (!(Test-Path (Join-Path $aiDir "server.py"))) {
    Write-Host "=== KHONG TIM THAY THU MUC HOMEREPAIR-AI ===" -ForegroundColor Red
    Write-Host "Khong tim thay server.py trong '$PSScriptRoot\HomeRepair-AI'." -ForegroundColor Yellow
    exit 1
}

$sentimentModelDir = Join-Path $aiDir "models\model_sentiment"
$toxicModelDir = Join-Path $aiDir "models\model_toxic"

if (!(Test-Path $sentimentModelDir)) {
    Write-Host "=== THIEU MODEL DA TRAIN ===" -ForegroundColor Red
    Write-Host "Thieu thu muc: $sentimentModelDir" -ForegroundColor Yellow
    Write-Host "Vui long train hoac giai nen model_sentiment vao thu muc '$aiDir\models\' truoc khi chay." -ForegroundColor Cyan
    exit 1
}
if (!(Test-Path $toxicModelDir)) {
    Write-Host "[CANH BAO] Chua co model_toxic -> toxic chua co, chi chay sentiment." -ForegroundColor Yellow
}

Push-Location $aiDir
try {
    $venvActivate = Join-Path $aiDir "venv\Scripts\Activate.ps1"
    $venvPython = Join-Path $aiDir "venv\Scripts\python.exe"

    if (!(Test-Path $venvPython)) {
        Write-Host "=== TAO MOI TRUONG PYTHON VENV ===" -ForegroundColor Yellow
        python -m venv venv
        if ($LASTEXITCODE -ne 0 -or !(Test-Path $venvPython)) {
            Write-Host "Khong the tao venv. Hay kiem tra da cai Python va them vao PATH chua." -ForegroundColor Red
            exit 1
        }
        Write-Host "=== CAI DAT THU VIEN TU requirements.txt ===" -ForegroundColor Yellow
        & $venvPython -m pip install -r requirements.txt
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Cai dat requirements.txt that bai." -ForegroundColor Red
            exit 1
        }
    }

    if (Test-Path $venvActivate) {
        . $venvActivate
    }

    Write-Host "=== KHOI DONG HOMEREPAIR-AI SERVICE ===" -ForegroundColor Green
    Write-Host "Thu muc service: $aiDir"
    Write-Host "Health check   : http://localhost:$port/health" -ForegroundColor Cyan
    Write-Host ""
    Write-Host ">>> Dat cac bien moi truong sau cho Tomcat (Run > Edit Configurations > Tomcat > Environment variables):" -ForegroundColor Yellow
    Write-Host "    REVIEW_AI_URL=http://localhost:$port" -ForegroundColor Cyan
    Write-Host "    REVIEW_AI_MODEL=phobert-review-v1" -ForegroundColor Cyan
    Write-Host "    REVIEW_AI_AUTO_HIDE_THRESHOLD=0.85   (mac dinh; co the tuy chinh)" -ForegroundColor Cyan
    Write-Host ""

    # Dung python -m uvicorn de tranh loi launcher .exe neu thu muc venv vua duoc di chuyen
    & $venvPython -m uvicorn server:app --port $port
} finally {
    Pop-Location
}

