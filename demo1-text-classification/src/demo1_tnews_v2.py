# -*- coding: utf-8 -*-
"""
================================================================================
Demo1 v2：在 v1 基础上做三项提分改造（可单独开关，便于消融）
================================================================================
改造点：
  1. --use_keywords   把数据第 5 列"关键词"拼到标题后面：
                        [CLS] 标题 [SEP] 关键词1 关键词2 ... [SEP]
                      原始数据 68.5% 的样本带关键词，平均 15.6 字，是白送的信号。
  2. --class_weight   类别加权交叉熵。小类（股票 40 条 / 故事 49 条）权重抬高，
                      主要收益在 macro-F1 和召回率。
  3. --select_by      按 dev_acc 或 dev_macro_f1 挑最优轮次。选 f1 通常更稳。

运行：
  # 只加关键词
  python demo1_tnews_v2.py --name kw --use_keywords 1 --max_len 64
  # 关键词 + 类别加权 + 按 f1 选模型
  python demo1_tnews_v2.py --name kw_cw --use_keywords 1 --max_len 64 --class_weight 1 --select_by f1
================================================================================
"""
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# v1 里的画图与标签表直接复用，避免重复维护
from demo1_tnews import plot_curves, plot_confusion, LABEL_CN, set_seed, SEP


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="kw")
    p.add_argument("--train", default="D:/ing/train_3k.txt")
    p.add_argument("--dev", default="D:/ing/dev_1k.txt")
    p.add_argument("--test", default="D:/ing/test_1k.txt")
    p.add_argument("--model", default="bert-base-chinese")
    p.add_argument("--max_len", type=int, default=64, help="拼了关键词，需要比 v1 的 48 长")
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use_keywords", type=int, default=1, help="1=标题+关键词, 0=仅标题")
    p.add_argument("--class_weight", type=int, default=0, help="1=启用类别加权损失")
    p.add_argument("--cw_beta", type=float, default=0.5,
                   help="权重指数：0=不加权, 1=完全按逆频率（很猛）, 0.5=温和")
    p.add_argument("--select_by", default="acc", choices=["acc", "f1"])
    p.add_argument("--swanlab", default="off", choices=["online", "offline", "off"])
    return p.parse_args()


# ============================== 数据读取（多返回关键词） ==============================
def read_tnews(path: str):
    rows = []
    with open(path, "rb") as f:
        for raw in f:
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError:
                try:
                    line = raw.decode("gbk")
                except UnicodeDecodeError:
                    continue
            parts = line.rstrip("\n").split(SEP)
            if len(parts) < 4:
                continue
            text = parts[3].strip()
            if not text:
                continue
            kw = parts[4].strip() if len(parts) > 4 else ""
            rows.append({"text": text, "label_id": parts[1], "label_desc": parts[2], "keywords": kw})
    print(f"[数据] {Path(path).name}: 有效 {len(rows)} 条")
    return rows


class TNewsDataset(Dataset):
    def __init__(self, rows, id2idx, tokenizer, max_len, use_keywords=True):
        self.texts = []
        for r in rows:
            t = r["text"]
            if use_keywords and r.get("keywords"):
                # 逗号换空格：中文 bert 会把 "," 当噪声符号，空格更利于切分
                t = t + " " + r["keywords"].replace(",", " ").replace("，", " ")
            self.texts.append(t)
        self.labels = [id2idx[r["label_id"]] for r in rows]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tokenizer(self.texts[i], padding="max_length", truncation=True,
                             max_length=self.max_len, return_tensors="pt")
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[i], dtype=torch.long),
        }


# ============================== 类别权重 ==============================
def compute_class_weights(rows, id2idx, num_labels, beta=0.5):
    """w_c = (N / (K * n_c)) ** beta，再归一化到均值 1。

    beta=0    → 全部 1，等价于不加权
    beta=1    → 完全逆频率，小类被抬高 8 倍（容易过冲）
    beta=0.5  → 折中，小类抬高约 2.8 倍
    """
    counts = np.zeros(num_labels)
    for r in rows:
        counts[id2idx[r["label_id"]]] += 1
    N, K = counts.sum(), num_labels
    w = (N / (K * np.clip(counts, 1, None))) ** beta
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float), counts


def train_one_epoch(model, loader, optimizer, scheduler, device, max_grad_norm,
                    epoch, epochs, loss_fn):
    model.train()
    total_loss, total_n = 0.0, 0
    t0 = time.time()
    for step, batch in enumerate(loader, 1):
        labels = batch.pop("labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}

        optimizer.zero_grad()
        outputs = model(**batch)                 # 不传 labels，自己算加权损失
        loss = loss_fn(outputs.logits, labels)   # ← 唯一的算法改动在这里
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        scheduler.step()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_n += bs
        if step % 50 == 0 or step == len(loader):
            print(f"  epoch {epoch}/{epochs} step {step}/{len(loader)} "
                  f"loss={total_loss/total_n:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                  f"({time.time()-t0:.0f}s)")
    return total_loss / total_n


@torch.no_grad()
def evaluate(model, loader, device, loss_fn):
    model.eval()
    preds, golds, total_loss = [], [], 0.0
    for batch in loader:
        labels = batch.pop("labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        total_loss += loss_fn(out.logits, labels).item() * labels.size(0)
        preds.extend(out.logits.argmax(dim=-1).cpu().numpy())
        golds.extend(labels.cpu().numpy())
    acc = accuracy_score(golds, preds)
    f1 = f1_score(golds, preds, average="macro")
    return acc, f1, preds, golds, total_loss / len(loader.dataset)


def build_label_maps(rows):
    ids = sorted({r["label_id"] for r in rows}, key=lambda x: int(x))
    id2idx = {lid: i for i, lid in enumerate(ids)}
    idx2cn = {i: LABEL_CN.get(lid, lid) for lid, i in id2idx.items()}
    return id2idx, idx2cn


def main():
    args = get_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path("runs") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"实验 {args.name} | keywords={args.use_keywords} class_weight={args.class_weight} "
          f"select_by={args.select_by} | max_len={args.max_len}")
    print(f"超参 lr={args.lr} bs={args.bs} epochs={args.epochs} dropout={args.dropout}")
    print("=" * 70)

    train_rows = read_tnews(args.train)
    dev_rows = read_tnews(args.dev)
    test_rows = read_tnews(args.test)
    id2idx, idx2cn = build_label_maps(train_rows)
    num_labels = len(id2idx)
    names = [idx2cn[i] for i in range(num_labels)]

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    kw = bool(args.use_keywords)
    train_loader = DataLoader(TNewsDataset(train_rows, id2idx, tokenizer, args.max_len, kw),
                              batch_size=args.bs, shuffle=True)
    dev_loader = DataLoader(TNewsDataset(dev_rows, id2idx, tokenizer, args.max_len, kw),
                            batch_size=args.bs, shuffle=False)
    test_loader = DataLoader(TNewsDataset(test_rows, id2idx, tokenizer, args.max_len, kw),
                             batch_size=args.bs, shuffle=False)
    print(f"[数据] batch 数 train={len(train_loader)} dev={len(dev_loader)} test={len(test_loader)}")

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=num_labels, local_files_only=True)
    model.dropout.p = args.dropout
    model.to(device)

    # ---- 损失函数：是否加权 ----
    if args.class_weight:
        w, counts = compute_class_weights(train_rows, id2idx, num_labels, args.cw_beta)
        print("[损失] 类别权重（训练集计数 → 权重）:")
        for i, n in enumerate(names):
            print(f"        {n:>3} {int(counts[i]):>4} 条 → w={w[i]:.3f}")
        loss_fn = nn.CrossEntropyLoss(weight=w.to(device))
    else:
        loss_fn = nn.CrossEntropyLoss()

    no_decay = ["bias", "LayerNorm.weight"]
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ], lr=args.lr)

    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps)

    # ---- SwanLab 记录（可 --swanlab off 关闭）----
    use_swan = args.swanlab != "off"
    if use_swan:
        import swanlab
        swanlab.init(
            project="demo1-tnews-bert",
            experiment_name=args.name,
            mode="offline" if args.swanlab == "offline" else "online",
            config={"model": args.model, "max_len": args.max_len, "batch_size": args.bs,
                    "epochs": args.epochs, "learning_rate": args.lr, "dropout": args.dropout,
                    "warmup_ratio": args.warmup_ratio, "seed": args.seed,
                    "use_keywords": bool(args.use_keywords), "device": device,
                    "n_train": len(train_rows)})

    history, best_score, best_acc_seen, best_state = [], -1.0, -1.0, None
    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device,
                                  args.max_grad_norm, epoch, args.epochs, loss_fn)
        dev_acc, dev_f1, _, _, dev_loss = evaluate(model, dev_loader, device, loss_fn)
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 4),
                        "dev_acc": round(dev_acc, 4), "dev_f1": round(dev_f1, 4),
                        "dev_loss": round(dev_loss, 4)})
        print(f"[评估] epoch {epoch}: train_loss={tr_loss:.4f} dev_acc={dev_acc:.4f} "
              f"dev_f1={dev_f1:.4f} dev_loss={dev_loss:.4f}")
        if use_swan:
            swanlab.log({"train_loss": tr_loss, "dev_acc": dev_acc,
                         "dev_f1": dev_f1, "dev_loss": dev_loss})
        score = dev_f1 if args.select_by == "f1" else dev_acc
        best_acc_seen = max(best_acc_seen, dev_acc)
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"        ↑ 新的最优（按 {args.select_by}），已保存")

    model.load_state_dict(best_state)
    test_acc, test_f1, preds, golds, test_loss = evaluate(model, test_loader, device, loss_fn)
    print("=" * 70)
    print(f"[测试] acc={test_acc:.4f} macro_f1={test_f1:.4f} loss={test_loss:.4f}")
    print(f"[测试] 选中的轮次 dev_acc={best_acc_seen:.4f}")
    if use_swan:
        swanlab.log({"final/test_acc": test_acc, "final/test_f1": test_f1})
        swanlab.finish()

    all_labels = list(range(num_labels))
    report = classification_report(golds, preds, labels=all_labels, target_names=names,
                                   digits=4, zero_division=0)
    print(report)
    cm = confusion_matrix(golds, preds, labels=all_labels)

    mis = []
    for i, (p, g) in enumerate(zip(preds, golds)):
        if p != g and len(mis) < 20:
            mis.append({"text": test_rows[i]["text"],
                        "关键词": test_rows[i].get("keywords", ""),
                        "真实": names[g], "预测": names[p]})

    plot_curves(history, out_dir / "curves.png")
    plot_confusion(cm, names, out_dir / "confusion.png")
    torch.save(best_state, out_dir / "best_model.pt")

    per_class = {}
    for i, n in enumerate(names):
        tp = cm[i, i]
        per_class[n] = {"precision": round(tp / cm[:, i].sum(), 4) if cm[:, i].sum() else 0,
                        "recall": round(tp / cm[i, :].sum(), 4) if cm[i, :].sum() else 0,
                        "support": int(cm[i, :].sum())}

    result = {
        "experiment": args.name,
        "hyperparams": {"model": args.model, "max_len": args.max_len, "batch_size": args.bs,
                        "epochs": args.epochs, "lr": args.lr, "dropout": args.dropout,
                        "warmup_ratio": args.warmup_ratio, "seed": args.seed,
                        "use_keywords": bool(args.use_keywords),
                        "class_weight": bool(args.class_weight), "cw_beta": args.cw_beta,
                        "select_by": args.select_by, "device": device},
        "data": {"n_train": len(train_rows), "n_dev": len(dev_rows), "n_test": len(test_rows),
                 "num_labels": num_labels},
        "history": history,
        "best_dev_acc": round(best_acc_seen, 4),
        "test_acc": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "test_loss": round(test_loss, 4),
        "per_class": per_class,
        "misclassified_samples": mis,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "class_names": names,
    }
    json.dump(result, open(out_dir / "result.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"[完成] {out_dir.resolve()}")


if __name__ == "__main__":
    main()