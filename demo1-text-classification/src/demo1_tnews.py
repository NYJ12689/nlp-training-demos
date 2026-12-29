# -*- coding: utf-8 -*-
"""
================================================================================
Demo1：基于 BERT 的中文新闻标题分类（今日头条 TNews 数据集）
================================================================================
任务要求对照：
  ✔ 基于 bert-base-chinese，完成文本分类的训练与评估
  ✔ 用 PyTorch + Hugging Face 独立实现数据预处理、训练、测试全过程
  ✔ 用 SwanLab 可视化训练过程与结果
  ✔ 支持超参数对比实验（学习率 / batch size / dropout / epochs）

运行示例：
  主实验：python demo1_tnews.py --name main --lr 2e-5 --bs 16 --epochs 3 --dropout 0.1
  改学习率：python demo1_tnews.py --name lr5e-5 --lr 5e-5 --epochs 2
  改dropout：python demo1_tnews.py --name drop0.3 --dropout 0.3 --epochs 2

产出（都在 runs/<name>/ 下）：
  result.json        全部指标、超参数、误判样例
  curves.png         loss / acc 曲线
  confusion.png      混淆矩阵热力图
  best_model.pt      验证集最优模型权重
  train.log          完整训练日志
================================================================================
"""
import os
import sys

# ---- 环境设置（必须在 import transformers 之前）----
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")  # 国内镜像
# 模型已缓存到本地，禁止联网检查，避免每次卡在超时重试上
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import matplotlib
matplotlib.use("Agg")  # 无界面画图，避免弹窗
import matplotlib.pyplot as plt

# 控制台中文输出（Windows 下避免 GBK 编码报错）
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ============================== 0. 命令行参数 ==============================
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="main", help="实验名，决定输出目录 runs/<name>")
    p.add_argument("--train", default="D:/ing/train_3k.txt")
    p.add_argument("--dev", default="D:/ing/dev_1k.txt")
    p.add_argument("--test", default="D:/ing/test_1k.txt")
    p.add_argument("--model", default="bert-base-chinese")
    p.add_argument("--max_len", type=int, default=48)   # 标题平均 22.8 字，48 足够
    p.add_argument("--bs", type=int, default=16, help="batch size")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--warmup_ratio", type=float, default=0.1, help="预热步数占比")
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--swanlab", default="offline",
                   choices=["online", "offline", "off"],
                   help="online=上传云端看板; offline=仅本地; off=不用")
    return p.parse_args()


def set_seed(seed: int):
    """固定所有随机源，保证结果可复现。汇报里要写随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================== 1. 数据读取 ==============================
# 数据每行格式：id_!_标签id_!_标签英文名_!_标题_!_关键词
SEP = "_!_"


def read_tnews(path: str):
    """读取 TNews 格式数据，返回 [{'text','label_id','label_desc'}, ...]。

    两个必须做的清洗：
      1. 编码容错：文件可能是 utf-8，也可能是 gbk，逐行尝试，失败就跳过；
      2. 丢弃空标题：空文本进 tokenizer 只会得到 [CLS][SEP]，是纯噪声。
    """
    rows = []
    bad_enc, bad_fmt, empty = 0, 0, 0
    with open(path, "rb") as f:
        for raw in f:
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError:
                try:
                    line = raw.decode("gbk")
                except UnicodeDecodeError:
                    bad_enc += 1
                    continue
            parts = line.rstrip("\n").split(SEP)
            if len(parts) < 4:
                bad_fmt += 1
                continue
            text = parts[3].strip()
            if not text:
                empty += 1
                continue
            rows.append({"text": text, "label_id": parts[1], "label_desc": parts[2]})
    print(f"[数据] {Path(path).name}: 有效 {len(rows)} 条 "
          f"(编码错误 {bad_enc}, 格式错误 {bad_fmt}, 空文本 {empty})")
    return rows


# 标签 id -> 中文类别名（画图用，报告里更好读）
LABEL_CN = {
    "100": "故事", "101": "文化", "102": "娱乐", "103": "体育", "104": "财经",
    "106": "房产", "107": "汽车", "108": "教育", "109": "科技", "110": "军事",
    "112": "旅游", "113": "国际", "114": "股票", "115": "农业", "116": "游戏",
}


def build_label_maps(rows):
    """建立 标签id <-> 连续索引(0..14) 的双向映射。

    注意：模型输出的是 0..14 的连续编号，不能直接用 100/107 这种原始 id，
    否则 num_labels 要设成 117，大部分输出永远用不到。
    """
    ids = sorted({r["label_id"] for r in rows}, key=lambda x: int(x))
    id2idx = {lid: i for i, lid in enumerate(ids)}
    idx2cn = {i: LABEL_CN.get(lid, lid) for lid, i in id2idx.items()}
    idx2desc = {}
    for r in rows:
        idx2desc[id2idx[r["label_id"]]] = r["label_desc"]
    return id2idx, idx2cn, idx2desc


# ============================== 2. Dataset ==============================
class TNewsDataset(Dataset):
    """把 (文本, 标签) 封装成 BERT 需要的张量。

    继承 Dataset 只需实现三个方法：
      __init__  准备原始数据（不在这里分词，省内存）
      __len__   样本总数
      __getitem__ 按索引产出一条样本
    """

    def __init__(self, rows, id2idx, tokenizer, max_len):
        self.texts = [r["text"] for r in rows]
        self.labels = [id2idx[r["label_id"]] for r in rows]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tokenizer(
            self.texts[i],
            padding="max_length",   # 补到统一长度，batch 内才能拼成矩阵
            truncation=True,        # 超长截断
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[i], dtype=torch.long),
        }


# ============================== 3. 训练与评估 ==============================
def train_one_epoch(model, loader, optimizer, scheduler, device, max_grad_norm, epoch, epochs):
    model.train()
    total_loss, total_n = 0.0, 0
    t0 = time.time()
    for step, batch in enumerate(loader, 1):
        batch = {k: v.to(device) for k, v in batch.items()}

        optimizer.zero_grad()            # 清梯度，否则会累加到上一步上
        outputs = model(**batch)         # 前向，labels 已传入所以自带 loss
        loss = outputs.loss
        loss.backward()                  # 反向传播
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)  # 梯度裁剪，防爆炸
        optimizer.step()                 # 更新参数
        scheduler.step()                 # 更新学习率（warmup + 线性衰减）

        bs = batch["labels"].size(0)
        total_loss += loss.item() * bs
        total_n += bs
        if step % 50 == 0 or step == len(loader):
            print(f"  epoch {epoch}/{epochs} step {step}/{len(loader)} "
                  f"loss={total_loss/total_n:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                  f"({time.time()-t0:.0f}s)")
    return total_loss / total_n


@torch.no_grad()
def evaluate(model, loader, device):
    """返回 (acc, macro_f1, 预测, 真实, 平均loss)。"""
    model.eval()                          # 关闭 dropout
    preds, golds, total_loss = [], [], 0.0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        total_loss += out.loss.item() * batch["labels"].size(0)
        preds.extend(out.logits.argmax(dim=-1).cpu().numpy())
        golds.extend(batch["labels"].cpu().numpy())
    acc = accuracy_score(golds, preds)
    f1 = f1_score(golds, preds, average="macro")
    return acc, f1, preds, golds, total_loss / len(loader.dataset)


# ============================== 4. 可视化 ==============================
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def plot_curves(history, out_path):
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(ep, [h["train_loss"] for h in history], "o-", color="#2b7a78")
    axes[0].set_title("训练损失 train_loss"); axes[0].set_xlabel("epoch")
    axes[1].plot(ep, [h["dev_acc"] for h in history], "o-", color="#c0392b")
    axes[1].set_title("验证准确率 dev_acc"); axes[1].set_xlabel("epoch")
    axes[2].plot(ep, [h["dev_loss"] for h in history], "o-", color="#8e44ad")
    axes[2].set_title("验证损失 dev_loss"); axes[2].set_xlabel("epoch")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_confusion(cm, names, out_path, normalize=True):
    if normalize:  # 按行归一化，看"每一类有多少比例被分错"
        cm_show = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    else:
        cm_show = cm
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm_show, cmap="YlGnBu", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
    ax.set_title("测试集混淆矩阵（按真实类别归一化）")
    for i in range(len(names)):
        for j in range(len(names)):
            v = cm_show[i, j]
            if v > 0.01:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=7, color="white" if v > 0.55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ============================== 5. 主流程 ==============================
def main():
    args = get_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path("runs") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"实验: {args.name} | 设备: {device}")
    print(f"超参数: lr={args.lr} bs={args.bs} epochs={args.epochs} "
          f"dropout={args.dropout} max_len={args.max_len}")
    print("=" * 70)

    # ---- 5.1 数据 ----
    train_rows = read_tnews(args.train)
    dev_rows = read_tnews(args.dev)
    test_rows = read_tnews(args.test)
    id2idx, idx2cn, _ = build_label_maps(train_rows)
    num_labels = len(id2idx)
    print(f"[数据] 类别数 = {num_labels}")

    # ---- 5.2 分词器与数据管道 ----
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    train_loader = DataLoader(TNewsDataset(train_rows, id2idx, tokenizer, args.max_len),
                              batch_size=args.bs, shuffle=True)
    dev_loader = DataLoader(TNewsDataset(dev_rows, id2idx, tokenizer, args.max_len),
                            batch_size=args.bs, shuffle=False)
    test_loader = DataLoader(TNewsDataset(test_rows, id2idx, tokenizer, args.max_len),
                             batch_size=args.bs, shuffle=False)
    print(f"[数据] batch 数: train={len(train_loader)} dev={len(dev_loader)} test={len(test_loader)}")

    # ---- 5.3 模型与优化器 ----
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=num_labels, local_files_only=True
    )
    model.dropout.p = args.dropout       # 分类头 dropout，可调
    model.to(device)

    no_decay = ["bias", "LayerNorm.weight"]   # 这两类参数不做权重衰减（BERT 微调惯例）
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ], lr=args.lr)

    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )
    print(f"[模型] 参数量 {sum(p.numel() for p in model.parameters())/1e6:.1f}M, 总步数 {total_steps}")

    # ---- 5.4 SwanLab（可关闭，避免没登录时卡在交互提示）----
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
                    "device": device, "n_train": len(train_rows)},
        )

    # ---- 5.5 训练循环（按验证集 acc 保存最优）----
    history, best_acc, best_state = [], -1.0, None
    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, scheduler,
                                  device, args.max_grad_norm, epoch, args.epochs)
        dev_acc, dev_f1, _, _, dev_loss = evaluate(model, dev_loader, device)
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 4),
                        "dev_acc": round(dev_acc, 4), "dev_f1": round(dev_f1, 4),
                        "dev_loss": round(dev_loss, 4)})
        print(f"[评估] epoch {epoch}: train_loss={tr_loss:.4f} dev_acc={dev_acc:.4f} "
              f"dev_f1={dev_f1:.4f} dev_loss={dev_loss:.4f}")
        if dev_acc > best_acc:
            best_acc = dev_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"        ↑ 新的最优，已保存 (dev_acc={best_acc:.4f})")
        if use_swan:
            swanlab.log({"train_loss": tr_loss, "dev_acc": dev_acc,
                         "dev_f1": dev_f1, "dev_loss": dev_loss})

    # ---- 5.6 载入最优模型，在测试集上做最终评估 ----
    model.load_state_dict(best_state)
    test_acc, test_f1, preds, golds, test_loss = evaluate(model, test_loader, device)
    print("=" * 70)
    print(f"[测试] acc={test_acc:.4f} macro_f1={test_f1:.4f} loss={test_loss:.4f}")
    print(f"[测试] 最优验证 acc={best_acc:.4f}（第 {max(history, key=lambda h: h['dev_acc'])['epoch']} 轮）")

    names = [idx2cn[i] for i in range(num_labels)]
    # labels 显式指定全部类别：即使某个类在测试集中没出现，也不会报维度不匹配
    all_labels = list(range(num_labels))
    report = classification_report(golds, preds, labels=all_labels, target_names=names,
                                   digits=4, zero_division=0)
    print(report)
    cm = confusion_matrix(golds, preds, labels=all_labels)

    # ---- 5.7 误判样例（报告里做定性分析用）----
    mis = []
    for i, (p, g) in enumerate(zip(preds, golds)):
        if p != g and len(mis) < 20:
            mis.append({"text": test_rows[i]["text"],
                        "真实": names[g], "预测": names[p]})

    # ---- 5.8 保存产物 ----
    plot_curves(history, out_dir / "curves.png")
    plot_confusion(cm, names, out_dir / "confusion.png")
    torch.save(best_state, out_dir / "best_model.pt")

    per_class = {}
    for i, n in enumerate(names):
        tp = cm[i, i]
        per_class[n] = {
            "precision": round(tp / cm[:, i].sum(), 4) if cm[:, i].sum() else 0,
            "recall": round(tp / cm[i, :].sum(), 4) if cm[i, :].sum() else 0,
            "support": int(cm[i, :].sum()),
        }

    result = {
        "experiment": args.name,
        "hyperparams": {"model": args.model, "max_len": args.max_len, "batch_size": args.bs,
                        "epochs": args.epochs, "lr": args.lr, "dropout": args.dropout,
                        "warmup_ratio": args.warmup_ratio, "seed": args.seed,
                        "max_grad_norm": args.max_grad_norm, "device": device},
        "data": {"n_train": len(train_rows), "n_dev": len(dev_rows), "n_test": len(test_rows),
                 "num_labels": num_labels},
        "history": history,
        "best_dev_acc": round(best_acc, 4),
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
    print(f"[完成] 结果已保存到 {out_dir.resolve()}")

    if use_swan:
        swanlab.log({"final/test_acc": test_acc, "final/test_f1": test_f1})
        swanlab.finish()


if __name__ == "__main__":
    main()