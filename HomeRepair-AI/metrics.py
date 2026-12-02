"""Các hàm đánh giá thuần numpy/sklearn (không cần torch)."""
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score


def softmax(logits, T=1.0):
    z = np.asarray(logits, dtype=np.float64) / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits, y, T=1.0):
    p = softmax(logits, T)
    return float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)))


def fit_temperature(logits, y):
    """Temperature scaling: tìm T làm giảm NLL trên tập val (tức là làm confidence 'thật' hơn)."""
    grid = np.arange(0.3, 6.001, 0.01)
    return float(round(min(grid, key=lambda T: nll(logits, y, T)), 2))


def ece(probs, y, bins=10):
    """Expected Calibration Error: độ lệch trung bình giữa confidence và độ chính xác thật."""
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def precision_recall_at(p_pos, y, thr):
    flagged = p_pos >= thr
    n_flag = int(flagged.sum())
    tp = int((flagged & (y == 1)).sum())
    n_pos = int((y == 1).sum())
    precision = tp / n_flag if n_flag else float("nan")
    recall = tp / n_pos if n_pos else float("nan")
    return precision, recall, n_flag


def threshold_for_precision(p_pos, y, target, min_flagged=10):
    """Ngưỡng NHỎ NHẤT (>=0.5) mà precision >= target và có ít nhất min_flagged mẫu bị gắn cờ."""
    grid = list(np.arange(0.50, 0.99, 0.005)) + [0.99, 0.995]
    for thr in grid:
        precision, _, n_flag = precision_recall_at(p_pos, y, thr)
        if n_flag >= min_flagged and precision >= target:
            return round(float(thr), 3)
    return None


def print_threshold_table(p_pos, y, thresholds):
    print("  Ngưỡng | Precision | Recall | Số mẫu bị gắn cờ")
    for thr in thresholds:
        precision, recall, n_flag = precision_recall_at(p_pos, y, thr)
        p = "  n/a  " if np.isnan(precision) else f"{precision:7.1%}"
        r = "  n/a " if np.isnan(recall) else f"{recall:6.1%}"
        print(f"  {thr:6.3f} | {p}   | {r} | {n_flag}")


def print_report(y, probs, labels, title=""):
    pred = probs.argmax(axis=1)
    print(f"\n=== {title} (n={len(y)}) ===")
    print(classification_report(y, pred, labels=list(range(len(labels))),
                                target_names=labels, digits=3, zero_division=0))
    print(f"Macro-F1: {f1_score(y, pred, average='macro', labels=list(range(len(labels))), zero_division=0):.3f}"
          f"   |   ECE (độ lệch confidence): {ece(probs, y):.3f}")
    cm = confusion_matrix(y, pred, labels=list(range(len(labels))))
    print("Confusion matrix (hàng = nhãn thật, cột = model đoán):")
    print("          " + " ".join(f"{l[:8]:>9}" for l in labels))
    for i, row in enumerate(cm):
        print(f"{labels[i][:9]:>9} " + " ".join(f"{v:9d}" for v in row))
