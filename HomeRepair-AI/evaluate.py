"""Đánh giá model đã train + calibrate + tìm ngưỡng tự ẩn.
Dùng: python evaluate.py toxic [--target-precision 0.95]
      python evaluate.py sentiment
Kết quả: in báo cáo, lưu models/calibration.json (temperature + ngưỡng) và reports/errors_*.csv"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from common import LABELS, MODEL_DIR, load_model, load_split, predict_logits
from metrics import (ece, fit_temperature, nll, precision_recall_at, print_report,
                     print_threshold_table, softmax, threshold_for_precision)

AUTO_HIDE_MIN_THRESHOLD = 0.85

ap = argparse.ArgumentParser()
ap.add_argument("task", choices=list(LABELS))
ap.add_argument("--target-precision", type=float, default=0.95,
                help="precision tối thiểu mong muốn của lớp TOXIC ở ngưỡng tự ẩn")
ap.add_argument("--batch-size", type=int, default=32)
args = ap.parse_args()

labels = LABELS[args.task]
os.makedirs("reports", exist_ok=True)
tok, model = load_model(args.task)

# ---------- 1) Calibrate trên tập validation ----------
val = load_split(args.task, "validation")
val_logits = predict_logits(model, tok, val["text"].tolist(), args.batch_size)
y_val = val["y"].values
T = fit_temperature(val_logits, y_val)
print(f"\n[Calibrate] Temperature T = {T}")
print(f"  NLL  val: trước {nll(val_logits, y_val, 1.0):.4f} -> sau {nll(val_logits, y_val, T):.4f}")
print(f"  ECE  val: trước {ece(softmax(val_logits, 1.0), y_val):.4f} -> sau {ece(softmax(val_logits, T), y_val):.4f}")

calib = {"temperature": T}
thr_val = None
auto_hide_threshold = None
if args.task == "toxic":
    p_val = softmax(val_logits, T)[:, 1]
    thr_val = threshold_for_precision(p_val, y_val, args.target_precision)
    auto_hide_threshold = AUTO_HIDE_MIN_THRESHOLD
    calib["auto_hide_threshold"] = auto_hide_threshold
    print(f"\n[Ngưỡng] Ngưỡng nhỏ nhất đạt precision TOXIC >= {args.target_precision:.0%} trên VAL: "
          f"{thr_val if thr_val is not None else 'KHÔNG TÌM ĐƯỢC (model chưa đủ tốt hoặc val quá ít)'}")
    print(f"  Ngưỡng tự ẩn đang cấu hình: {auto_hide_threshold:.2f}.")
    if thr_val is not None and thr_val > auto_hide_threshold:
        print(f"  CẢNH BÁO: ngưỡng {auto_hide_threshold:.2f} có thể không đạt precision "
              f"mục tiêu; validation cần ít nhất {thr_val:.3f}.")

# ---------- 2) Báo cáo trên các tập test ----------
for src in ["own", "public"]:
    try:
        test = load_split(args.task, "test", sources=(src,))
    except FileNotFoundError:
        continue
    title = {"own": "TEST - dữ liệu của bạn (đáng tin nhất)", "public": "TEST - dataset công khai"}[src]
    logits = predict_logits(model, tok, test["text"].tolist(), args.batch_size)
    y = test["y"].values
    probs = softmax(logits, T)
    print_report(y, probs, labels, f"{args.task.upper()} | {title}")

    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    wrong = test.assign(true=[labels[i] for i in y], pred=[labels[i] for i in pred], confidence=conf.round(4))
    wrong = wrong[pred != y].sort_values("confidence", ascending=False)
    wrong[["text", "true", "pred", "confidence"]].to_csv(f"reports/errors_{args.task}_{src}.csv", index=False)
    print(f"Số câu đoán sai: {len(wrong)} (đã lưu reports/errors_{args.task}_{src}.csv)")

    if args.task == "toxic":
        p_tox = probs[:, 1]
        thrs = [0.5, 0.65, AUTO_HIDE_MIN_THRESHOLD, 0.99]
        print("\nPrecision/Recall của TOXIC theo ngưỡng (0.65 = chờ duyệt, "
              f"{AUTO_HIDE_MIN_THRESHOLD:.2f} = ngưỡng tự ẩn mặc định):")
        print_threshold_table(p_tox, y, thrs)
        use = auto_hide_threshold or AUTO_HIDE_MIN_THRESHOLD
        fp = test[(p_tox >= use) & (y == 0)].assign(p_toxic=p_tox[(p_tox >= use) & (y == 0)].round(3))
        print(f"\nCác review TỐT bị ẨN NHẦM ở ngưỡng {use} (nguy hiểm nhất): {len(fp)}")
        for _, r in fp.sort_values("p_toxic", ascending=False).head(15).iterrows():
            print(f"  [{r.p_toxic}] {r.text[:110]}")
        fn = test[(p_tox < 0.65) & (y == 1)]
        print(f"Các câu TOXIC bị SÓT (p_toxic < 0.65, không vào hàng chờ): {len(fn)}")
        for _, r in fn.head(10).iterrows():
            print(f"  {r.text[:110]}")
    else:
        print("\nLưu ý: ReviewAiAnalysis đưa review vào hàng chờ khi sentiment=NEGATIVE và confidence >= 0.65.")
        neg = y == 0
        flagged = (pred == 0) & (conf >= 0.65)
        if neg.sum():
            print(f"  Recall NEGATIVE ở ngưỡng 0.65: {(flagged & neg).sum() / neg.sum():.1%}")

# ---------- 3) Lưu calibration cho server ----------
path = os.path.join(MODEL_DIR, "calibration.json")
data = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
data[args.task] = calib
json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"\nĐã lưu {path}: {data[args.task]}")
