"""Chia data/own_reviews.csv (cột: text,sentiment,toxic,source) thành train/validation/test.
- Tập test = review THẬT (source=real) nếu đủ 50 dòng, vì đó là phép đo đáng tin nhất.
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
    test = real
    train, val = safe_split(syn, 0.15) if len(syn) >= 20 else (syn, syn.iloc[0:0])
    if len(val) == 0:                       # không có synthetic: lấy val từ real? -> tránh rò rỉ, cảnh báo
        print("CẢNH BÁO: không có dữ liệu synthetic để làm validation.")
else:
    print("CẢNH BÁO: chưa đủ 50 review thật -> test lấy từ dữ liệu synthetic, "
          "con số đánh giá sẽ LẠC QUAN hơn thực tế.")
    rest, test = safe_split(df, 0.15)
    train, val = safe_split(rest, 0.15)

for split, d in [("train", train), ("validation", val), ("test", test)]:
    d[["text", "sentiment"]].rename(columns={"sentiment": "label"}).to_csv(
        f"data/own_sentiment_{split}.csv", index=False)
    d[["text", "toxic"]].rename(columns={"toxic": "label"}).to_csv(
        f"data/own_toxic_{split}.csv", index=False)
    print(split, len(d))
