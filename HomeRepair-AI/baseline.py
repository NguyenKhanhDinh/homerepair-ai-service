"""Baseline TF-IDF + Logistic Regression (không cần GPU) để có mốc so sánh với PhoBERT.
Dùng: python baseline.py toxic   |   python baseline.py sentiment"""
import argparse

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from common import LABELS, load_split
from metrics import print_report, print_threshold_table

ap = argparse.ArgumentParser()
ap.add_argument("task", choices=list(LABELS))
args = ap.parse_args()
labels = LABELS[args.task]

train = load_split(args.task, "train")
clf = make_pipeline(
    make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                        max_features=300000),      # char n-gram chịu được teencode / không dấu
    ),
    LogisticRegression(max_iter=1000, C=3.0),
)
clf.fit(train["text"], train["y"])

for src in ["own", "public"]:
    try:
        test = load_split(args.task, "test", sources=(src,))
    except FileNotFoundError:
        continue
    probs = clf.predict_proba(test["text"])
    y = test["y"].values
    print_report(y, probs, labels, f"BASELINE {args.task.upper()} | test {src}")
    if args.task == "toxic":
        print_threshold_table(probs[:, 1], y, [0.5, 0.65, 0.85, 0.99])
