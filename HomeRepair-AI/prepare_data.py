"""Tải UIT-VSFC (sentiment) và ViHSD (toxic) từ Hugging Face, đổi về CSV: text,label."""
import os
import sys

import pandas as pd
from datasets import load_dataset

os.makedirs("data", exist_ok=True)
SPLITS = ["train", "validation", "test"]


def pick(columns, candidates, what):
    for c in candidates:
        if c in columns:
            return c
    sys.exit(f"Không tìm thấy cột {what} trong {list(columns)}. Hãy sửa danh sách ứng viên trong prepare_data.py.")


# ---------- Sentiment: UIT-VSFC ----------
try:
    vsfc = load_dataset("uitnlp/vietnamese_students_feedback", trust_remote_code=True)
except Exception as e:
    sys.exit(f"Không tải được UIT-VSFC: {e}\n"
             "Thử: pip install 'datasets<4'  hoặc tải thủ công tại http://nlp.uit.edu.vn/datasets/ "
             "rồi tự tạo data/sentiment_{train,validation,test}.csv (cột text,label).")
SENT = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}
for split in SPLITS:
    d = vsfc[split].to_pandas()
    text_col = pick(d.columns, ["sentence", "text"], "văn bản (UIT-VSFC)")
    out = pd.DataFrame({"text": d[text_col], "label": d["sentiment"].map(SENT)})
    assert out["label"].notna().all(), "Nhãn sentiment ngoài 0/1/2 - kiểm tra lại dataset"
    out.to_csv(f"data/sentiment_{split}.csv", index=False)
    print("sentiment", split, len(out), out["label"].value_counts().to_dict())

# ---------- Toxic: ViHSD (HATE/OFFENSIVE -> 1, CLEAN -> 0) ----------
try:
    vihsd = load_dataset("sonlam1102/vihsd")
except Exception as e:
    sys.exit(f"Không tải được ViHSD: {e}")
print("\nCột/nhãn của ViHSD (KIỂM TRA: nhãn nào là CLEAN?):")
print(vihsd["train"].features)
for split in SPLITS:
    d = vihsd[split].to_pandas()
    text_col = pick(d.columns, ["free_text", "text", "comment"], "văn bản (ViHSD)")
    lab_col = pick(d.columns, ["label_id", "label"], "nhãn (ViHSD)")
    lab = d[lab_col]
    # Nếu nhãn là số: 0 = CLEAN (theo quy ước của ViHSD). Nếu là chữ: so với "CLEAN".
    toxic = (lab != 0) if pd.api.types.is_numeric_dtype(lab) else (lab.astype(str).str.upper() != "CLEAN")
    out = pd.DataFrame({"text": d[text_col], "label": toxic.astype(int)})
    out.to_csv(f"data/toxic_{split}.csv", index=False)
    print("toxic", split, len(out), out["label"].value_counts().to_dict())

print("\nXong. Kiểm tra mấy dòng đầu của data/toxic_train.csv: label=1 phải là câu chửi/xúc phạm.")
