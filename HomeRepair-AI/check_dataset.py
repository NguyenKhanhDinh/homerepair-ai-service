"""Kiểm tra chất lượng và phân bố nhãn của dataset gán nhãn (mặc định data/own_reviews.csv).

Dùng:
  python check_dataset.py
  python check_dataset.py --file data/real_to_label.csv
"""
import argparse
import csv
import os
import re
import sys
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FILE = os.path.join(BASE_DIR, "data", "own_reviews.csv")

VALID_SENTIMENTS = ("NEGATIVE", "NEUTRAL", "POSITIVE")
VALID_TOXIC = ("0", "1")
MIN_PER_CLASS = 200


def resolve_path(path: str) -> str:
    if os.path.isabs(path) or os.path.exists(path):
        return path
    return os.path.join(BASE_DIR, path)


def percentile(sorted_vals: list[int], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def main() -> int:
    ap = argparse.ArgumentParser(description="Kiểm tra phân bố nhãn, trùng lặp, dòng trống và độ dài câu.")
    ap.add_argument("--file", default=DEFAULT_FILE, help="Đường dẫn file CSV cần kiểm tra (mặc định data/own_reviews.csv)")
    args = ap.parse_args()

    path = resolve_path(args.file)
    if not os.path.exists(path):
        print(f"[LỖI] Không tìm thấy file: {path}", file=sys.stderr)
        return 1

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            print(f"[LỖI] File rỗng hoặc không có header: {path}", file=sys.stderr)
            return 1
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    print(f"=== KIỂM TRA DATASET: {path} ===")
    print(f"Cột hiện có ({len(fieldnames)}): {', '.join(fieldnames)}")
    print(f"Tổng số dòng: {len(rows)}")

    missing_cols = [c for c in ("text", "sentiment", "toxic", "source") if c not in fieldnames]
    if missing_cols:
        print(f"[CẢNH BÁO] Thiếu cột chuẩn của pipeline: {missing_cols}")

    empty_text = 0
    missing_sentiment = 0
    invalid_sentiment = Counter()
    missing_toxic = 0
    invalid_toxic = Counter()

    sent_counts = Counter()
    toxic_counts = Counter()
    source_counts = Counter()

    seen_exact = Counter()
    seen_norm = Counter()
    char_lens: list[int] = []
    word_lens: list[int] = []
    very_short = 0
    very_long = 0

    for row in rows:
        raw_text = row.get("text")
        text = "" if raw_text is None else str(raw_text).strip()
        if not text:
            empty_text += 1
        else:
            seen_exact[text] += 1
            norm = re.sub(r"\s+", " ", text.lower())
            seen_norm[norm] += 1
            char_lens.append(len(text))
            words = text.split()
            word_lens.append(len(words))
            if len(text) < 5 or len(words) <= 1:
                very_short += 1
            if len(text) > 500:
                very_long += 1

        s = (row.get("sentiment") or "").strip().upper()
        if not s:
            missing_sentiment += 1
        elif s in VALID_SENTIMENTS:
            sent_counts[s] += 1
        else:
            invalid_sentiment[s] += 1

        t = (row.get("toxic") or "").strip()
        if not t:
            missing_toxic += 1
        elif t in VALID_TOXIC:
            toxic_counts[t] += 1
        else:
            invalid_toxic[t] += 1

        src = (row.get("source") or "").strip().lower() or "(trống)"
        source_counts[src] += 1

    exact_dups = sum(c - 1 for c in seen_exact.values() if c > 1)
    norm_dups = sum(c - 1 for c in seen_norm.values() if c > 1)

    print("\n--- 1. Tính đầy đủ & Trùng lặp ---")
    print(f"  Dòng text rỗng          : {empty_text}")
    print(f"  Thiếu sentiment         : {missing_sentiment}" + (f" (sai định dạng: {dict(invalid_sentiment)})" if invalid_sentiment else ""))
    print(f"  Thiếu toxic             : {missing_toxic}" + (f" (sai định dạng: {dict(invalid_toxic)})" if invalid_toxic else ""))
    print(f"  Trùng lặp chính xác     : {exact_dups} dòng thừa ({sum(1 for c in seen_exact.values() if c > 1)} câu bị lặp)")
    print(f"  Trùng lặp sau chuẩn hóa : {norm_dups} dòng thừa")

    print("\n--- 2. Độ dài câu ---")
    if char_lens:
        char_sorted = sorted(char_lens)
        word_sorted = sorted(word_lens)
        print(
            f"  Số ký tự: min={char_sorted[0]}, median={percentile(char_sorted, 0.5):.0f}, "
            f"mean={sum(char_sorted)/len(char_sorted):.1f}, p95={percentile(char_sorted, 0.95):.0f}, max={char_sorted[-1]}"
        )
        print(
            f"  Số từ   : min={word_sorted[0]}, median={percentile(word_sorted, 0.5):.0f}, "
            f"mean={sum(word_sorted)/len(word_sorted):.1f}, p95={percentile(word_sorted, 0.95):.0f}, max={word_sorted[-1]}"
        )
        print(f"  Câu rất ngắn (<5 ký tự hoặc <=1 từ): {very_short}")
        print(f"  Câu rất dài (>500 ký tự)           : {very_long}")
    else:
        print("  Không có câu hợp lệ để thống kê.")

    print("\n--- 3. Phân bố nhãn ---")
    total_sent = sum(sent_counts.values())
    print("  Sentiment:")
    for label in VALID_SENTIMENTS:
        cnt = sent_counts[label]
        pct = (cnt / total_sent * 100) if total_sent else 0.0
        print(f"    {label:<8}: {cnt:>5} ({pct:5.1f}%)")

    total_tox = sum(toxic_counts.values())
    print("  Toxic:")
    for label in VALID_TOXIC:
        cnt = toxic_counts[label]
        pct = (cnt / total_tox * 100) if total_tox else 0.0
        name = "CLEAN (0)" if label == "0" else "TOXIC (1)"
        print(f"    {name:<9}: {cnt:>5} ({pct:5.1f}%)")

    print(f"  Nguồn (source): {dict(source_counts)}")

    warnings: list[str] = []
    if empty_text > 0:
        warnings.append(f"Có {empty_text} dòng text rỗng.")
    if missing_sentiment > 0 or missing_toxic > 0:
        warnings.append(f"Còn dòng chưa gán đủ nhãn (thiếu sentiment={missing_sentiment}, thiếu toxic={missing_toxic}).")
    if invalid_sentiment or invalid_toxic:
        warnings.append("Có giá trị nhãn sai quy ước (sentiment phải là NEGATIVE/NEUTRAL/POSITIVE, toxic phải là 0/1).")
    if exact_dups > 0:
        warnings.append(f"Có {exact_dups} dòng trùng lặp text (make_splits.py sẽ tự drop_duplicates nhưng nên kiểm tra lại).")

    for label in VALID_SENTIMENTS:
        if sent_counts[label] < MIN_PER_CLASS:
            warnings.append(f"Nhãn sentiment={label} chỉ có {sent_counts[label]} dòng (< {MIN_PER_CLASS} dòng/nhãn).")
    for label in VALID_TOXIC:
        if toxic_counts[label] < MIN_PER_CLASS:
            warnings.append(f"Nhãn toxic={label} chỉ có {toxic_counts[label]} dòng (< {MIN_PER_CLASS} dòng/nhãn).")

    if total_sent > 0:
        s_vals = [sent_counts[k] for k in VALID_SENTIMENTS]
        if min(s_vals) == 0 or max(s_vals) / max(min(s_vals), 1) >= 3.0:
            warnings.append(f"Lệch nhãn sentiment nặng ({dict(sent_counts)}).")
    if total_tox > 0:
        t_vals = [toxic_counts[k] for k in VALID_TOXIC]
        if min(t_vals) == 0 or max(t_vals) / max(min(t_vals), 1) >= 3.0:
            warnings.append(f"Lệch nhãn toxic nặng ({dict(toxic_counts)}) — cân nhắc chạy 'train.py toxic --weighted'.")

    real_cnt = source_counts.get("real", 0)
    if real_cnt < 50:
        warnings.append(f"Số dòng source=real hiện là {real_cnt} (< 50): make_splits.py chưa thể tách test toàn bộ là review thật.")

    print("\n--- 4. Cảnh báo ---")
    if warnings:
        for w in warnings:
            print(f"  [!] {w}")
    else:
        print("  Không có cảnh báo. Dataset đạt tiêu chuẩn tối thiểu.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

