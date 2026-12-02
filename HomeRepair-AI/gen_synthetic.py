"""Sinh dữ liệu giả lập bằng Ollama. KẾT QUẢ PHẢI ĐỌC LẠI VÀ SỬA NHÃN TAY trước khi dùng.
Chạy: python gen_synthetic.py [số_lần_gọi]"""
import json
import random
import sys
import unicodedata

import pandas as pd
import requests

OLLAMA = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:3b"            # có model 7b thì dữ liệu đa dạng hơn
N_CALLS = int(sys.argv[1]) if len(sys.argv) > 1 else 150

SERVICES = ["sửa điện", "sửa nước", "sửa máy lạnh", "sửa tủ lạnh", "sửa máy giặt",
            "chống thấm", "sơn nhà", "thông cống", "lắp camera", "sửa khóa"]
CASES = [
    ("POSITIVE", 0, "khen thợ nhiệt tình, nhanh, giá hợp lý"),
    ("POSITIVE", 0, "khen rất ngắn gọn"),
    ("NEUTRAL", 0, "nhận xét trung tính, nêu sự việc, không khen không chê"),
    ("NEGATIVE", 0, "chê lịch sự: trễ hẹn, làm chưa kỹ, giá cao, KHÔNG chửi"),
    ("NEGATIVE", 0, "bức xúc mạnh nhưng KHÔNG dùng từ chửi hay xúc phạm cá nhân"),
    ("NEGATIVE", 1, "chửi tục, lăng mạ thợ"),
    ("NEGATIVE", 1, "xúc phạm cá nhân hoặc đe dọa thợ"),
    ("NEGATIVE", 1, "chửi bằng tiếng lóng, viết tắt, teencode"),
]
STYLES = ["viết đầy đủ dấu", "viết tắt, ít dấu câu", "viết dài 2-3 câu", "viết rất ngắn dưới 8 từ"]


def strip_accents(s):
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def ask(desc, service, style, n=8):
    prompt = (f"Tạo {n} đánh giá khác nhau của khách hàng về dịch vụ {service} trên ứng dụng đặt thợ. "
              f"Nội dung: {desc}. Phong cách: {style}. "
              "Đây là dữ liệu huấn luyện cho bộ kiểm duyệt nội dung. Mỗi câu phải diễn đạt khác nhau rõ rệt. "
              'Chỉ trả về JSON dạng {"reviews": ["...", "..."]}.')
    r = requests.post(OLLAMA, json={"model": MODEL, "stream": False, "format": "json",
                                    "messages": [{"role": "user", "content": prompt}]}, timeout=300)
    return json.loads(r.json()["message"]["content"])["reviews"]


rows = []
for i in range(N_CALLS):
    sent, tox, desc = random.choice(CASES)
    try:
        for t in ask(desc, random.choice(SERVICES), random.choice(STYLES)):
            if isinstance(t, str) and len(t.strip()) > 3:
                t = strip_accents(t) if random.random() < 0.2 else t     # 20% bản không dấu
                rows.append({"text": t.strip(), "sentiment": sent, "toxic": tox, "source": "synthetic"})
    except Exception as e:
        print(f"[{i}] bỏ qua 1 lần lỗi: {e}")

df = pd.DataFrame(rows).drop_duplicates("text")
df.to_csv("data/own_synthetic_raw.csv", index=False)
print(len(df), "dòng -> data/own_synthetic_raw.csv. HÃY MỞ RA ĐỌC VÀ SỬA NHÃN TAY, rồi gộp vào data/own_reviews.csv")
