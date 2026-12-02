"""Xuất review thật từ MySQL để gắn nhãn tay / huấn luyện lại HomeRepair-AI.

Chỉ đọc (SELECT), không ghi hoặc chỉnh sửa dữ liệu DB.
Kết nối qua biến môi trường:
  DB_HOST (mặc định: localhost), DB_PORT (mặc định: 3306),
  DB_USER, DB_PASSWORD, DB_NAME.

Kết quả: data/real_to_label.csv
"""
import csv
import os
import re
import sys

import pymysql

PHONE_RE = re.compile(r"(?<!\d)\d{9,11}(?!\d)")

CSV_FIELDS = [
    "id",
    "text",
    "rating",
    "ai_sentiment",
    "ai_toxicity_label",
    "ai_toxicity_confidence",
    "moderation_status",
    "hint",
    "sentiment",
    "toxic",
    "source",
]


def mask_phones(text: str) -> str:
    return PHONE_RE.sub("[SDT]", text)


def build_hint(moderation_status, ai_toxicity_label) -> str:
    status = (moderation_status or "").strip().upper()
    tox = (ai_toxicity_label or "").strip().upper()
    if status == "CLEAR" and tox == "TOXIC":
        return "AI_TU_AN_NHUNG_ADMIN_BO_AN"
    if status == "ADMIN_HIDDEN":
        return "ADMIN_AN"
    if status == "AUTO_HIDDEN":
        return "AI_TU_AN"
    return ""


def main() -> int:
    db_host = os.environ.get("DB_HOST", "localhost").strip() or "localhost"
    db_port_raw = os.environ.get("DB_PORT", "3306").strip() or "3306"
    try:
        db_port = int(db_port_raw)
    except ValueError:
        print(f"[LỖI] DB_PORT không hợp lệ: {db_port_raw}", file=sys.stderr)
        return 1

    db_user = os.environ.get("DB_USER", "").strip()
    db_password = os.environ.get("DB_PASSWORD", "")
    db_name = os.environ.get("DB_NAME", "").strip()

    if not db_user or not db_name:
        print(
            "[LỖI] Thiếu biến môi trường DB_USER hoặc DB_NAME. "
            "Ví dụ PowerShell:\n"
            '  $env:DB_HOST="localhost"; $env:DB_PORT="3306"; '
            '$env:DB_USER="root"; $env:DB_PASSWORD="..."; $env:DB_NAME="repair_platform"',
            file=sys.stderr,
        )
        return 1

    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "real_to_label.csv")

    query = (
        "SELECT id, comment, rating, ai_sentiment, ai_toxicity_label, "
        "ai_toxicity_confidence, moderation_status "
        "FROM reviews "
        "WHERE comment IS NOT NULL AND TRIM(comment) <> '' "
        "ORDER BY id ASC"
    )

    conn = pymysql.connect(
        host=db_host,
        port=db_port,
        user=db_user,
        password=db_password,
        database=db_name,
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        read_timeout=30,
    )

    exported = 0
    try:
        with conn.cursor() as cursor:
            cursor.execute(query)
            rows = cursor.fetchall()

        with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for row in rows:
                raw_comment = row.get("comment")
                if raw_comment is None:
                    continue
                cleaned = mask_phones(str(raw_comment).strip())
                if not cleaned:
                    continue

                tox_conf = row.get("ai_toxicity_confidence")
                writer.writerow({
                    "id": row["id"],
                    "text": cleaned,
                    "rating": row["rating"],
                    "ai_sentiment": row.get("ai_sentiment") or "",
                    "ai_toxicity_label": row.get("ai_toxicity_label") or "",
                    "ai_toxicity_confidence": "" if tox_conf is None else str(tox_conf),
                    "moderation_status": row.get("moderation_status") or "",
                    "hint": build_hint(row.get("moderation_status"), row.get("ai_toxicity_label")),
                    "sentiment": "",
                    "toxic": "",
                    "source": "real",
                })
                exported += 1
    finally:
        conn.close()

    print(f"Đã xuất {exported} đánh giá ra {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

