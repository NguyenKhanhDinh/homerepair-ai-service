"""Fine-tune PhoBERT.   Dùng: python train.py sentiment   |   python train.py toxic
Dữ liệu: data/{task}_*.csv (công khai) + data/own_{task}_*.csv (của bạn) được tự động gộp."""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)

from common import BASE_MODEL, LABELS, MAX_LEN, MODEL_DIR, load_split, segment

ap = argparse.ArgumentParser()
ap.add_argument("task", choices=list(LABELS))
ap.add_argument("--epochs", type=float, default=4)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--weighted", action="store_true", help="dùng class weight khi dữ liệu mất cân bằng")
ap.add_argument("--base-model", default=BASE_MODEL)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

set_seed(args.seed)
labels = LABELS[args.task]
tok = AutoTokenizer.from_pretrained(args.base_model)


def build(split):
    df = load_split(args.task, split)
    print(f"[{split}] {len(df)} mẫu; phân bố nhãn: {df['y'].value_counts().sort_index().to_dict()}; "
          f"nguồn: {df['src'].value_counts().to_dict()}")
    ds = Dataset.from_dict({"text": df["text"].tolist(), "labels": df["y"].tolist()})
    ds = ds.map(lambda b: tok([segment(t) for t in b["text"]], truncation=True, max_length=MAX_LEN),
                batched=True, remove_columns=["text"])
    return ds, df["y"].values


train_ds, y_train = build("train")
val_ds, _ = build("validation")

model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=len(labels))
for i, name in enumerate(labels):
    model.config.id2label[i], model.config.label2id[name] = name, i


def compute_metrics(p):
    pred = p.predictions.argmax(-1)
    return {"macro_f1": f1_score(p.label_ids, pred, average="macro")}


class WeightedTrainer(Trainer):
    def __init__(self, *a, class_weights=None, **kw):
        super().__init__(*a, **kw)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels_ = inputs.pop("labels")
        outputs = model(**inputs)
        w = self.class_weights.to(outputs.logits.device) if self.class_weights is not None else None
        loss = F.cross_entropy(outputs.logits, labels_, weight=w)
        return (loss, outputs) if return_outputs else loss


weights = None
if args.weighted:
    counts = np.bincount(y_train, minlength=len(labels)).astype(float)
    weights = torch.tensor(len(y_train) / (len(labels) * np.maximum(counts, 1)), dtype=torch.float)
    print("class weights:", weights.tolist())

common_kw = dict(output_dir=f"out_{args.task}", num_train_epochs=args.epochs, learning_rate=args.lr,
                 per_device_train_batch_size=args.batch, per_device_eval_batch_size=64,
                 weight_decay=0.01, warmup_ratio=0.1, save_strategy="epoch", save_total_limit=1,
                 load_best_model_at_end=True, metric_for_best_model="macro_f1",
                 fp16=torch.cuda.is_available(), report_to="none", seed=args.seed)
try:
    targs = TrainingArguments(eval_strategy="epoch", **common_kw)
except TypeError:                                   # transformers bản cũ
    targs = TrainingArguments(evaluation_strategy="epoch", **common_kw)

trainer = WeightedTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                          data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics,
                          class_weights=weights)
trainer.train()

out = f"{MODEL_DIR}/model_{args.task}"
trainer.save_model(out)
tok.save_pretrained(out)
print(f"\nĐã lưu model tại {out}. Bước tiếp theo: python evaluate.py {args.task}")
