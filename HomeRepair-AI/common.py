"""Hàm dùng chung cho train / evaluate / server.
QUAN TRỌNG: train, evaluate và server phải dùng CHUNG hàm segment() này,
nếu không model sẽ nhận đầu vào khác lúc train và chạy kém đi."""
import os
import re
import shutil
import tempfile

import numpy as np
import pandas as pd

LABELS = {
    "sentiment": ["NEGATIVE", "NEUTRAL", "POSITIVE"],
    "toxic": ["CLEAN", "TOXIC"],
}
BASE_MODEL = "vinai/phobert-base-v2"
DEFAULT_HF_REPO = "khanhdinhthpt/Repair-FixHome"
MAX_LEN = 128
DATA_DIR = "data"
MODEL_DIR = os.environ.get("REVIEW_AI_MODEL_DIR", "models").strip() or "models"

_segmenter = None


def segment(text):
    """Chuẩn hóa khoảng trắng + tách từ tiếng Việt (PhoBERT yêu cầu đầu vào đã tách từ)."""
    global _segmenter
    text = re.sub(r"\s+", " ", str(text)).strip()
    if _segmenter is None:
        try:
            from underthesea import word_tokenize
            _segmenter = lambda t: word_tokenize(t, format="text")
        except ImportError:
            print("[CẢNH BÁO] Chưa cài underthesea: bỏ qua bước tách từ, "
                  "chất lượng PhoBERT sẽ giảm. Chạy: pip install underthesea")
            _segmenter = lambda t: t
    return _segmenter(text)


def label_to_id(task, series):
    if task == "sentiment":
        mapping = {name: i for i, name in enumerate(LABELS["sentiment"])}
        ids = series.astype(str).str.strip().str.upper().map(mapping)
    else:
        ids = pd.to_numeric(series, errors="coerce")
        ids = ids.where(ids.isin([0, 1]))
    if ids.isna().any():
        bad = series[ids.isna()].unique()[:5]
        raise ValueError(f"Nhãn không hợp lệ cho task '{task}': {list(bad)}")
    return ids.astype(int)


def load_split(task, split, sources=("public", "own")):
    """Đọc data/{task}_{split}.csv (dataset công khai) và data/own_{task}_{split}.csv (của bạn).
    Trả về DataFrame: text, y (số nguyên), src."""
    frames = []
    for src in sources:
        name = f"{task}_{split}.csv" if src == "public" else f"own_{task}_{split}.csv"
        path = os.path.join(DATA_DIR, name)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path).dropna(subset=["text", "label"])
        df = df[df["text"].astype(str).str.strip() != ""]
        frames.append(pd.DataFrame({
            "text": df["text"].astype(str).values,
            "y": label_to_id(task, df["label"]).values,
            "src": src,
        }))
    if not frames:
        raise FileNotFoundError(
            f"Không thấy dữ liệu cho task={task}, split={split}, sources={sources} trong '{DATA_DIR}/'. "
            "Chạy prepare_data.py (và make_splits.py nếu có dữ liệu riêng) trước.")
    return pd.concat(frames, ignore_index=True)


def ensure_models(model_dir=None):
    """Đảm bảo có sẵn model_sentiment và calibration.json trong model_dir; thiếu thì tải từ HF."""
    target_dir = (model_dir or MODEL_DIR).strip() or "models"
    sentiment_dir = os.path.join(target_dir, "model_sentiment")
    calib_path = os.path.join(target_dir, "calibration.json")
    has_sentiment = os.path.isdir(sentiment_dir) and any(
        os.path.exists(os.path.join(sentiment_dir, f)) for f in ("config.json", "model.safetensors", "pytorch_model.bin")
    )
    has_calib = os.path.isfile(calib_path)
    if has_sentiment and has_calib:
        return target_dir

    from huggingface_hub import snapshot_download

    repo_id = os.environ.get("REVIEW_AI_HF_REPO", DEFAULT_HF_REPO).strip() or DEFAULT_HF_REPO
    revision = os.environ.get("REVIEW_AI_HF_REVISION", "").strip() or None
    token = os.environ.get("HF_TOKEN", "").strip() or None

    os.makedirs(target_dir, exist_ok=True)
    patterns = []
    if not has_sentiment:
        patterns.append("sentiment/*")
    if not has_calib:
        patterns.append("calibration.json")

    print(f"[Model] Đang tải {', '.join(patterns)} từ Hugging Face repo '{repo_id}'...")
    with tempfile.TemporaryDirectory(prefix="hf_dl_", dir=target_dir) as tmp_dir:
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            token=token,
            local_dir=tmp_dir,
            allow_patterns=patterns,
        )
        dl_sentiment = os.path.join(tmp_dir, "sentiment")
        if not has_sentiment and os.path.isdir(dl_sentiment):
            if os.path.isdir(sentiment_dir):
                shutil.rmtree(sentiment_dir)
            shutil.copytree(dl_sentiment, sentiment_dir)
        dl_calib = os.path.join(tmp_dir, "calibration.json")
        if not has_calib and os.path.isfile(dl_calib):
            shutil.copy2(dl_calib, calib_path)
    return target_dir


def load_model(task, device=None):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = os.path.join(MODEL_DIR, f"model_{task}")
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Chưa có model tại {path}. Hãy train trước: python train.py {task}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    return tok, model


def predict_logits(model, tok, texts, batch_size=32):
    """Trả về logits (N x số lớp), đúng thứ tự đầu vào."""
    import torch
    device = next(model.parameters()).device
    texts = [segment(t) for t in texts]
    order = np.argsort([len(t) for t in texts])          # gom câu cùng độ dài cho nhanh
    logits = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            idx = order[i:i + batch_size]
            enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True,
                      truncation=True, max_length=MAX_LEN).to(device)
            logits[idx] = model(**enc).logits.float().cpu().numpy()
    return logits
