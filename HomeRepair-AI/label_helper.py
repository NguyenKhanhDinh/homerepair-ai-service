"""Điền gợi ý nhãn tự động vào cột pre_sentiment và pre_toxic (KHÔNG ghi đè sentiment/toxic).

Dùng:
  python label_helper.py
  python label_helper.py --input data/real_to_label.csv
"""
import argparse
import csv
import os
import re
import sys
import unicodedata
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT = os.path.join(BASE_DIR, "data", "real_to_label.csv")

TOXIC_EXACT_PATTERNS = [
    r"\bóc\s*chó\b",
    r"\boc\s*cho\b",
    r"\bđồ\s*ngu\b",
    r"\bdo\s*ngu\b",
    r"\bngu\s*như\b",
    r"\bngu\s*nhu\b",
    r"\bngu\s*si\b",
    r"\bmất\s*dạy\b",
    r"\bmat\s*day\b",
    r"\bvô\s*học\b",
    r"\bvo\s*hoc\b",
    r"\bkhốn\s*nạn\b",
    r"\bkhon\s*nan\b",
    r"\bsúc\s*vật\b",
    r"\bsuc\s*vat\b",
    r"\bthằng\s*chó\b",
    r"\bthang\s*cho\b",
    r"\bcon\s*chó\b",
    r"\bđồ\s*chó\b",
    r"\bđập\s*chết\b",
    r"\bdap\s*chet\b",
    r"\bgiết\b",
    r"\bchết\s*mẹ\b",
    r"\bđm\b",
    r"\bdm\b",
    r"\bđịt\b",
    r"\bdit\b",
    r"\bvcl\b",
    r"\bvl\b",
    r"\bcc\b",
    r"\bcặc\b",
    r"\blồn\b",
    r"\bđĩ\b",
    r"\brác\s*rưởi\b",
    r"\bcút\b",
]
TOXIC_REGEX = re.compile("|".join(TOXIC_EXACT_PATTERNS), re.IGNORECASE)

POS_TERMS = [
    "tốt", "tot", "nhanh", "đúng giờ", "dung gio", "hài lòng", "hai long",
    "nhiệt tình", "nhiet tinh", "chu đáo", "chu dao", "sạch sẽ", "sach se",
    "gọn gàng", "gon gang", "hợp lý", "hop ly", "uy tín", "uy tin",
    "ổn", "on", "tuyệt", "tuyet", "chuyên nghiệp", "chuyen nghiep",
    "cẩn thận", "can than", "rẻ", "đẹp", "dễ thương", "vui vẻ", "ok", "oke",
]

NEG_TERMS = [
    "tệ", "te", "chán", "chan", "ẩu", "au", "chậm", "cham", "trễ", "tre",
    "muộn", "muon", "hỏng", "hong", "hư", "mắc", "mac", "đắt", "dat",
    "thất vọng", "that vong", "không hài lòng", "khong hai long", "làm lại",
    "chặt chém", "chat chem", "kém", "kem", "bực", "buc", "sai", "bẩn",
    "dơ", "lừa", "lua", "tồi", "cẩu thả", "cau tha", "phá", "bỏ về",
]


def strip_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")


def count_hits(text_lower: str, text_plain: str, terms: list[str]) -> int:
    hits = 0
    for term in terms:
        pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
        if re.search(pattern, text_lower) or re.search(pattern, text_plain):
            hits += 1
    return hits


def suggest_labels(text: str, rating_raw: str = "") -> tuple[str, str]:
    text_lower = re.sub(r"\s+", " ", (text or "").strip().lower())
    text_plain = strip_accents(text_lower)

    is_toxic = bool(TOXIC_REGEX.search(text_lower) or TOXIC_REGEX.search(text_plain))
    if is_toxic:
        return "NEGATIVE", "1"

    pos_hits = count_hits(text_lower, text_plain, POS_TERMS)
    neg_hits = count_hits(text_lower, text_plain, NEG_TERMS)

    # Xử lý phủ định đơn giản cho từ tích cực ("không hài lòng", "không ổn", "chẳng tốt")
    negated_pos = re.search(
        r"\b(không|ko|k|chẳng|chả|chưa|khong|chang|cha|chua)\s+"
        r"(tốt|tot|ổn|on|nhanh|hài lòng|hai long|hợp lý|hop ly|uy tín|sạch|đẹp)\b",
        text_lower,
    )
    if negated_pos:
        neg_hits += 2

    if neg_hits > pos_hits:
        return "NEGATIVE", "0"
    if pos_hits > neg_hits:
        return "POSITIVE", "0"

    try:
        rating = int(str(rating_raw).strip())
    except ValueError:
        rating = None

    if rating is not None:
        if rating <= 2:
            return "NEGATIVE", "0"
        if rating >= 4:
            return "POSITIVE", "0"
    return "NEUTRAL", "0"


def resolve_path(path: str) -> str:
    if os.path.isabs(path) or os.path.exists(path):
        return path
    return os.path.join(BASE_DIR, path)


def atomic_write_csv(path: str, fieldnames: list[str], rows: list[dict]) -> None:
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    os.replace(tmp_path, path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Điền cột gợi ý pre_sentiment và pre_toxic.")
    ap.add_argument("--input", default=DEFAULT_INPUT, help="Đường dẫn file CSV cần gợi ý nhãn")
    ap.add_argument("--output", default="", help="File đầu ra (mặc định ghi cập nhật vào file đầu vào)")
    args = ap.parse_args()

    in_path = resolve_path(args.input)
    out_path = resolve_path(args.output) if args.output else in_path

    if not os.path.exists(in_path):
        print(f"[LỖI] Không tìm thấy file đầu vào: {in_path}", file=sys.stderr)
        return 1

    with open(in_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "text" not in reader.fieldnames:
            print("[LỖI] File CSV phải có cột 'text'.", file=sys.stderr)
            return 1
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    for col in ("pre_sentiment", "pre_toxic"):
        if col not in fieldnames:
            if "sentiment" in fieldnames:
                fieldnames.insert(fieldnames.index("sentiment"), col)
            else:
                fieldnames.append(col)

    sent_counts = Counter()
    tox_counts = Counter()
    for row in rows:
        pre_s, pre_t = suggest_labels(row.get("text", ""), row.get("rating", ""))
        row["pre_sentiment"] = pre_s
        row["pre_toxic"] = pre_t
        sent_counts[pre_s] += 1
        tox_counts[pre_t] += 1

    atomic_write_csv(out_path, fieldnames, rows)
    print(f"Đã cập nhật gợi ý pre_sentiment / pre_toxic cho {len(rows)} dòng tại: {out_path}")
    print(f"  Phân bố pre_sentiment: {dict(sent_counts)}")
    print(f"  Phân bố pre_toxic    : {dict(tox_counts)}")
    print("Lưu ý: cột sentiment và toxic gốc được giữ nguyên, không bị ghi đè.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

