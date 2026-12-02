"""Service chạy model cho web Java.
Chạy: python server.py   |   uvicorn server:app --host 127.0.0.1 --port 8000
- POST /api/chat : giả lập định dạng của Ollama -> ReviewAiClient.java KHÔNG cần sửa
- POST /analyze  : endpoint gọn {"text": "..."} (để test hoặc dùng sau này)
- GET  /health"""
import json
import os
import secrets

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

from common import LABELS, MODEL_DIR, ensure_models, load_model, predict_logits, segment
from metrics import softmax

MODEL_NAME = os.environ.get("REVIEW_AI_MODEL_NAME", "phobert-review-v1")
API_KEY = os.environ.get("REVIEW_AI_API_KEY", "").strip()
PROMPT_PREFIX = "Hãy phân loại nhận xét sau:\n"      # trùng với ReviewAiClient.java
MAX_CHARS = 2000

ensure_models(MODEL_DIR)

_calib_path = os.path.join(MODEL_DIR, "calibration.json")
CALIB = json.load(open(_calib_path, encoding="utf-8")) if os.path.exists(_calib_path) else {}
if not CALIB:
    print("[CẢNH BÁO] Chưa có models/calibration.json -> confidence CHƯA calibrate. Chạy evaluate.py trước.")

MODELS = {}
for task in LABELS:
    model_path = os.path.join(MODEL_DIR, f"model_{task}")
    if os.path.isdir(model_path):
        MODELS[task] = load_model(task)
    else:
        print(f"[CẢNH BÁO] Không tìm thấy {model_path} -> bỏ qua task '{task}'.")

if "sentiment" not in MODELS:
    raise FileNotFoundError(f"Thiếu model bắt buộc tại {os.path.join(MODEL_DIR, 'model_sentiment')}.")
if "toxic" not in MODELS:
    print("[CẢNH BÁO] Thiếu model_toxic -> server chạy ở chế độ CHỈ SENTIMENT "
          "(toxic=null, toxicityConfidence=null, toxicAvailable=false; không tự ẩn theo ngôn từ xúc phạm).")

_docs_kwargs = {"docs_url": None, "redoc_url": None, "openapi_url": None} if API_KEY else {}
app = FastAPI(title="HomeRepair review AI", **_docs_kwargs)

try:
    segment("khởi tạo")
except Exception as exc:
    print(f"[CẢNH BÁO] Pre-warm segment() thất bại: {exc}")


def _clamp_conf(value):
    return round(max(0.0, min(1.0, float(value))), 4)


def _probs(task, text):
    tok, model = MODELS[task]
    T = CALIB.get(task, {}).get("temperature", 1.0)
    return softmax(predict_logits(model, tok, [text]), T)[0]


def analyze_text(text):
    text = (text or "").strip()[:MAX_CHARS]
    toxic_available = "toxic" in MODELS
    if not text:
        return {
            "sentiment": "NEUTRAL",
            "sentimentConfidence": 0.5,
            "toxic": False if toxic_available else None,
            "toxicityConfidence": 0.5 if toxic_available else None,
            "toxicAvailable": toxic_available,
            "reason": "Nội dung trống.",
        }
    ps = _probs("sentiment", text)
    sent = LABELS["sentiment"][int(ps.argmax())]
    sent_conf = _clamp_conf(ps.max())
    if toxic_available:
        pt = _probs("toxic", text)
        toxic = bool(pt[1] >= 0.5)
        tox_conf = _clamp_conf(pt[1] if toxic else pt[0])
        if toxic:
            reason = "Phát hiện ngôn từ có thể xúc phạm."
        else:
            reason = {
                "POSITIVE": "Đánh giá tích cực, không phát hiện ngôn từ xúc phạm.",
                "NEGATIVE": "Đánh giá tiêu cực, không phát hiện ngôn từ xúc phạm.",
                "NEUTRAL": "Đánh giá trung tính, không phát hiện ngôn từ xúc phạm.",
            }[sent]
    else:
        toxic = None
        tox_conf = None
        reason = {
            "POSITIVE": "Đánh giá tích cực (chưa có model kiểm tra ngôn từ xúc phạm).",
            "NEGATIVE": "Đánh giá tiêu cực (chưa có model kiểm tra ngôn từ xúc phạm).",
            "NEUTRAL": "Đánh giá trung tính (chưa có model kiểm tra ngôn từ xúc phạm).",
        }[sent]
    return {
        "sentiment": sent,
        "sentimentConfidence": sent_conf,
        "toxic": toxic,
        "toxicityConfidence": tox_conf,
        "toxicAvailable": toxic_available,
        "reason": reason[:255],
    }


class AnalyzeIn(BaseModel):
    text: str


class ChatIn(BaseModel):
    model: str = ""
    messages: list[dict]
    stream: bool = False
    format: str | None = None


def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")):
    if not API_KEY:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.get("/health")
def health():
    loaded = "sentiment" in MODELS
    return {"status": "ok" if loaded else "degraded", "model_loaded": loaded}


# Dùng "async def" để inference chạy trên main thread đã khởi tạo CUDA
# (trên Windows + Python 3.15, gọi PyTorch CUDA từ AnyIO worker thread có thể gây Access Violation).
@app.post("/analyze", dependencies=[Depends(verify_api_key)])
async def analyze(body: AnalyzeIn):
    return analyze_text(body.text)


@app.post("/api/chat", dependencies=[Depends(verify_api_key)])
async def chat(body: ChatIn):
    user = [m for m in body.messages if m.get("role") == "user"]
    raw_content = user[-1].get("content") if user else ""
    content = raw_content if isinstance(raw_content, str) else ("" if raw_content is None else str(raw_content))
    if content.startswith(PROMPT_PREFIX):
        content = content[len(PROMPT_PREFIX):]
    result = analyze_text(content)
    return {"model": body.model or MODEL_NAME, "done": True,
            "message": {"role": "assistant", "content": json.dumps(result, ensure_ascii=False)}}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="127.0.0.1", port=port)