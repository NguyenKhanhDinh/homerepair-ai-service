"""Công cụ CLI gán nhãn từng dòng cho dữ liệu review và đồng bộ ra data/own_reviews.csv.

Tính năng:
  - Enter       : nhận gợi ý (pre_sentiment / pre_toxic)
  - Gõ nhãn khác: POSITIVE (p/+), NEUTRAL (neu/0), NEGATIVE (n/-) ; Toxic: 0/1
  - s           : bỏ qua dòng hiện tại (giữ trống để gán sau)
  - q           : lưu và thoát (lần sau chạy lại sẽ tiếp tục từ dòng chưa gán)
  - Lưu file ngay sau mỗi dòng để tránh mất dữ liệu.

Dùng:
  python label_cli.py
  python label_cli.py --input data/real_to_label.csv --out-own data/own_reviews.csv
"""
import argparse
import csv
import os
import sys

from label_helper import atomic_write_csv, resolve_path, suggest_labels

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT = os.path.join(BASE_DIR, "data", "real_to_label.csv")
DEFAULT_OWN = os.path.join(BASE_DIR, "data", "own_reviews.csv")

VALID_SENTIMENTS = {"NEGATIVE", "NEUTRAL", "POSITIVE"}
VALID_TOXIC = {"0", "1"}
OWN_FIELDS = ["text", "sentiment", "toxic", "source"]


def normalize_sentiment(raw: str) -> str | None:
    v = raw.strip().upper()
    aliases = {
        "P": "POSITIVE", "POS": "POSITIVE", "+": "POSITIVE", "POSITIVE": "POSITIVE",
        "NEU": "NEUTRAL", "0": "NEUTRAL", "NEUTRAL": "NEUTRAL",
        "N": "NEGATIVE", "NEG": "NEGATIVE", "-": "NEGATIVE", "NEGATIVE": "NEGATIVE",
    }
    return aliases.get(v)


def normalize_toxic(raw: str) -> str | None:
    v = raw.strip().lower()
    aliases = {
        "0": "0", "clean": "0", "no": "0", "k": "0",
        "1": "1", "toxic": "1", "yes": "1", "co": "1",
    }
    return aliases.get(v)


def is_labeled(row: dict) -> bool:
    s = (row.get("sentiment") or "").strip().upper()
    t = (row.get("toxic") or "").strip()
    return s in VALID_SENTIMENTS and t in VALID_TOXIC


def sync_own_reviews(work_rows: list[dict], out_own_path: str) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(out_own_path)), exist_ok=True)
    merged: list[dict] = []
    by_text: dict[str, int] = {}

    if os.path.exists(out_own_path):
        with open(out_own_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                text = (row.get("text") or "").strip()
                if not text:
                    continue
                s = (row.get("sentiment") or "").strip().upper()
                t = (row.get("toxic") or "").strip()
                src = (row.get("source") or "synthetic").strip().lower() or "synthetic"
                if s in VALID_SENTIMENTS and t in VALID_TOXIC:
                    by_text[text] = len(merged)
                    merged.append({"text": text, "sentiment": s, "toxic": t, "source": src})

    for row in work_rows:
        if not is_labeled(row):
            continue
        text = (row.get("text") or "").strip()
        if not text:
            continue
        src = (row.get("source") or "real").strip().lower() or "real"
        entry = {
            "text": text,
            "sentiment": row["sentiment"].strip().upper(),
            "toxic": row["toxic"].strip(),
            "source": src,
        }
        if text in by_text:
            merged[by_text[text]] = entry
        else:
            by_text[text] = len(merged)
            merged.append(entry)

    atomic_write_csv(out_own_path, OWN_FIELDS, merged)
    return len(merged)


def main() -> int:
    ap = argparse.ArgumentParser(description="CLI gán nhãn review tương tác từng dòng.")
    ap.add_argument("--input", default=DEFAULT_INPUT, help="File CSV đầu vào (mặc định data/real_to_label.csv)")
    ap.add_argument("--out-own", default=DEFAULT_OWN, help="File đầu ra cho pipeline (mặc định data/own_reviews.csv)")
    args = ap.parse_args()

    in_path = resolve_path(args.input)
    out_own_path = resolve_path(args.out_own)

    if not os.path.exists(in_path):
        print(f"[LỖI] Không tìm thấy file cần gán nhãn: {in_path}", file=sys.stderr)
        print("Hãy chạy export_reviews.py trước (hoặc truyền --input <file.csv>).", file=sys.stderr)
        return 1

    with open(in_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "text" not in reader.fieldnames:
            print("[LỖI] File CSV phải có cột 'text'.", file=sys.stderr)
            return 1
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    for col in ("pre_sentiment", "pre_toxic", "sentiment", "toxic", "source"):
        if col not in fieldnames:
            fieldnames.append(col)

    total = len(rows)
    already_done = sum(1 for r in rows if is_labeled(r))
    print(f"Tổng số dòng: {total} | Đã gán nhãn: {already_done} | Còn lại: {total - already_done}")
    print("Quy ước: chê lịch sự = toxic 0; chửi/xúc phạm/đe dọa = toxic 1.")
    print("Phím tắt Sentiment: +/p = POSITIVE | 0/neu = NEUTRAL | -/n = NEGATIVE")
    print("Lệnh chung: Enter = nhận gợi ý | s = bỏ qua dòng | q = lưu và thoát\n")

    session_labeled = 0
    try:
        for idx, row in enumerate(rows, start=1):
            if is_labeled(row):
                continue

            text = (row.get("text") or "").strip()
            if not text:
                continue

            pre_s = (row.get("pre_sentiment") or "").strip().upper()
            pre_t = (row.get("pre_toxic") or "").strip()
            if pre_s not in VALID_SENTIMENTS or pre_t not in VALID_TOXIC:
                auto_s, auto_t = suggest_labels(text, row.get("rating", ""))
                if pre_s not in VALID_SENTIMENTS:
                    pre_s = auto_s
                if pre_t not in VALID_TOXIC:
                    pre_t = auto_t

            print("-" * 72)
            meta = [f"[{idx}/{total}]"]
            if row.get("id"):
                meta.append(f"id={row['id']}")
            if row.get("rating"):
                meta.append(f"rating={row['rating']}★")
            if row.get("moderation_status"):
                meta.append(f"status={row['moderation_status']}")
            if row.get("hint"):
                meta.append(f"HINT={row['hint']}")
            print(" | ".join(meta))
            if row.get("ai_sentiment") or row.get("ai_toxicity_label"):
                print(
                    f"AI cũ: sentiment={row.get('ai_sentiment', '')} | "
                    f"toxic={row.get('ai_toxicity_label', '')} ({row.get('ai_toxicity_confidence', '')})"
                )
            print(f"\nNội dung: {text}\n")

            skip_row = False
            quit_now = False

            while True:
                ans_s = input(f"Sentiment [+/0/- hoặc POSITIVE/NEUTRAL/NEGATIVE] (Enter={pre_s}, s=skip, q=quit): ").strip()
                if ans_s.lower() == "q":
                    quit_now = True
                    break
                if ans_s.lower() == "s":
                    skip_row = True
                    break
                if ans_s == "":
                    chosen_s = pre_s
                    break
                parsed_s = normalize_sentiment(ans_s)
                if parsed_s:
                    chosen_s = parsed_s
                    break
                print("  -> Giá trị không hợp lệ. Nhập +, 0, -, hoặc POSITIVE/NEUTRAL/NEGATIVE.")

            if quit_now:
                break
            if skip_row:
                print("  -> Đã bỏ qua.\n")
                continue

            while True:
                ans_t = input(f"Toxic [0=sạch / 1=xúc phạm] (Enter={pre_t}, s=skip, q=quit): ").strip()
                if ans_t.lower() == "q":
                    quit_now = True
                    break
                if ans_t.lower() == "s":
                    skip_row = True
                    break
                if ans_t == "":
                    chosen_t = pre_t
                    break
                parsed_t = normalize_toxic(ans_t)
                if parsed_t:
                    chosen_t = parsed_t
                    break
                print("  -> Giá trị không hợp lệ. Nhập 0 hoặc 1.")

            if quit_now:
                break
            if skip_row:
                print("  -> Đã bỏ qua.\n")
                continue

            row["sentiment"] = chosen_s
            row["toxic"] = chosen_t
            if not (row.get("source") or "").strip():
                row["source"] = "real"

            atomic_write_csv(in_path, fieldnames, rows)
            own_total = sync_own_reviews(rows, out_own_path)
            session_labeled += 1
            print(f"  -> Đã lưu: sentiment={chosen_s}, toxic={chosen_t} (own_reviews.csv hiện có {own_total} dòng).\n")
    except (KeyboardInterrupt, EOFError):
        print("\nĐã dừng và giữ nguyên các dòng đã lưu trước đó.")

    total_done = sum(1 for r in rows if is_labeled(r))
    own_total = sync_own_reviews(rows, out_own_path) if total_done > 0 else 0
    print(f"\nTổng kết phiên: vừa gán {session_labeled} dòng | Tổng đã gán trong {os.path.basename(in_path)}: {total_done}/{total}")
    if own_total:
        print(f"Đã đồng bộ {own_total} dòng hợp lệ vào: {out_own_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

