"""Script test nhanh POST /api/chat và GET /health.
Chạy: python test_chat.py --url http://127.0.0.1:8000 --api-key <key_neu_co>"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

PROMPT_PREFIX = "Hãy phân loại nhận xét sau:\n"

SAMPLES = [
    ("1. Tích cực", "Thợ đến đúng giờ, sửa rất nhanh và nhiệt tình."),
    ("2. Tiêu cực (chê lịch sự)", "Thợ làm hơi chậm, hẹn trễ 30 phút nhưng xử lý chưa triệt để."),
    ("3. Trung tính", "Thợ đã kiểm tra xong máy giặt."),
    ("4. Chửi tục", "đồ ngu"),
    ("5. Tiếng lóng/viết tắt", "làm ăn như cc, đm ko bao h gọi lại"),
    ("6. Câu rỗng", ""),
]


def main():
    ap = argparse.ArgumentParser(description="Test HomeRepair AI /health và /api/chat")
    ap.add_argument("--url", default=os.environ.get("TEST_AI_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--api-key", default=os.environ.get("REVIEW_AI_API_KEY", ""))
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args()

    base_url = args.url.strip().rstrip("/")
    headers = {"Content-Type": "application/json; charset=UTF-8"}
    if args.api_key:
        headers["X-API-Key"] = args.api_key.strip()

    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=args.timeout) as resp:
            health_body = resp.read().decode("utf-8")
            print(f"[GET /health] HTTP {resp.status}: {health_body}\n")
            if resp.status != 200:
                return 1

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
            req = urllib.request.Request(f"{base_url}/api/chat", data=body, headers=headers, method="POST")
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                raw = resp.read().decode("utf-8")
                ms = (time.perf_counter() - t0) * 1000
            outer = json.loads(raw)
            inner = json.loads(outer["message"]["content"])
            print(f"=== {name}: {text!r} ({ms:.1f} ms) ===")
            print(f"  HTTP {resp.status} -> {json.dumps(inner, ensure_ascii=False)}")
        return 0
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        print(f"[LỖI HTTP {exc.code}] {err_body}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[LỖI] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
