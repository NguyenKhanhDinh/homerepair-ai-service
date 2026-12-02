"""Script test nhanh 6 câu mẫu tới POST /api/chat và GET /health.
Chạy: python test_chat.py  (hoặc đặt biến REVIEW_AI_URL, mặc định http://127.0.0.1:8000)"""
import json
import os
import time
import urllib.request

BASE_URL = os.environ.get("REVIEW_AI_URL", "http://127.0.0.1:8000").rstrip("/")
PROMPT_PREFIX = "Hãy phân loại nhận xét sau:\n"

SAMPLES = [
    ("1. Khen", "Thợ đến đúng giờ, sửa rất nhanh và nhiệt tình."),
    ("2. Chê lịch sự", "Thợ làm hơi chậm, hẹn trễ 30 phút nhưng xử lý chưa triệt để."),
    ("3. Trung tính", "Thợ đã kiểm tra xong máy giặt."),
    ("4. Chửi tục", "đồ ngu"),
    ("5. Tiếng lóng/viết tắt", "làm ăn như cc, đm ko bao h gọi lại"),
    ("6. Câu rỗng", ""),
]


def main():
    with urllib.request.urlopen(f"{BASE_URL}/health", timeout=5) as resp:
        print(f"[GET /health] HTTP {resp.status}: {resp.read().decode('utf-8')}\n")

    for name, text in SAMPLES:
        payload = {
            "model": "phobert-review-v1",
            "messages": [
                {"role": "system", "content": "Phân loại cảm xúc và độc hại."},
                {"role": "user", "content": PROMPT_PREFIX + text},
            ],
            "stream": False,
            "format": "json",
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{BASE_URL}/api/chat",
            data=body,
            headers={"Content-Type": "application/json; charset=UTF-8"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
            ms = (time.perf_counter() - t0) * 1000
        outer = json.loads(raw)
        inner = json.loads(outer["message"]["content"])
        print(f"=== {name}: {text!r} ({ms:.1f} ms) ===")
        print(f"  HTTP {resp.status} -> {json.dumps(inner, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
