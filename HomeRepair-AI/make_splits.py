"""Chia data/own_reviews.csv (cột: text,sentiment,toxic,source) thành train/validation/test.
- Nếu có >= 50 review thật, giữ lại 20% làm test thật; phần còn lại được chia train/validation.
- Dữ liệu synthetic chỉ dùng để train/validation."""
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/own_reviews.csv").dropna(subset=["text", "sentiment", "toxic"])
df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"] != ""].drop_duplicates("text")
if "source" not in df.columns:
    df["source"] = "synthetic"

real, syn = df[df.source == "real"], df[df.source != "real"]
strat = lambda d: d["sentiment"].astype(str) + "_" + d["toxic"].astype(str)


def safe_split(d, test_size):
    try:
        return train_test_split(d, test_size=test_size, random_state=42, stratify=strat(d))
    except ValueError:                      # lớp quá ít để stratify
        return train_test_split(d, test_size=test_size, random_state=42)


if len(real) >= 50:
    real_train_val, test = safe_split(real, 0.2)
    train, val = safe_split(real_train_val, 0.2)
    if len(syn) >= 20:
        syn_train, syn_val = safe_split(syn, 0.15)
        train = pd.concat([train, syn_train], ignore_index=True)
        val = pd.concat([val, syn_val], ignore_index=True)
else:
    print("CẢNH BÁO: chưa đủ 50 review thật -> test lấy từ dữ liệu hiện có, "
          "con số đánh giá chưa đáng tin cậy.")
    rest, test = safe_split(df, 0.2)
    train, val = safe_split(rest, 0.2)

for split, d in [("train", train), ("validation", val), ("test", test)]:
    d[["text", "sentiment"]].rename(columns={"sentiment": "label"}).to_csv(
        f"data/own_sentiment_{split}.csv", index=False)
    d[["text", "toxic"]].rename(columns={"toxic": "label"}).to_csv(
        f"data/own_toxic_{split}.csv", index=False)
    print(split, len(d))
