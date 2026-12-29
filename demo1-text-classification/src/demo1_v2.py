"""
demo1_v2.py —— TNEWS 短文本分类 / BERT-base 微调 改进版

相对 demo1.py 的改动，每条都有实测依据：

1) 数据去重（最重要）
   train 里与 dev/test 完全相同的文本会被剔除。
   实测：dev 有 40 条、test 有 40 条与 train 一字不差（其中 39 条标签也一致），
   dev 与 test 之间还重叠 18 条。不剔除的话验证/测试分数是虚高的。

2) 预分词
   训练前一次性把全部样本 tokenize 成张量，Dataset 的 __getitem__ 不再现场分词。
   注意：这不是提速关键（3000 条分词总共不到 2 秒），只是代码更干净，
   也便于以后开 DataLoader 的 num_workers。

3) EPOCHS 3 -> 6，加早停 patience=2
   原实验到第 3 轮 dev_loss(0.5284) 仍在降，说明没训够；
   但 train_loss(0.324) 已明显低于 dev_loss，过拟合开始了，所以用早停兜底。

4) 每轮记录单轮耗时 + 写 train_log.csv，最后输出 test 的 acc 和 macro-F1

max_len 保持 64 不变：训练集长度 p50=40 / p90=58 / p95=66 / p99=94 / max=180，
64 已覆盖约 95% 样本，降到 48 会截断 1/4 数据，必然掉分。

用法（在脚本所在目录或任意目录均可，路径是写死的）：
    正常训练：D:\\Anaconda3-2022.05\\envs\\pytorch\\python.exe demo1_v2.py
    冒烟测试（1 轮、各取前 200/100/100 条，约 1 分钟，先确认脚本没写错）：
            D:\\Anaconda3-2022.05\\envs\\pytorch\\python.exe demo1_v2.py --smoke
"""

import os
import sys
import csv
import time
import random
import argparse

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

# ------------------------- 超参数 -------------------------
SEP = "_!_"
DATA_DIR = r"D:\ing"
TRAIN_FILE = os.path.join(DATA_DIR, "train_3k.txt")
DEV_FILE = os.path.join(DATA_DIR, "dev_1k.txt")
TEST_FILE = os.path.join(DATA_DIR, "test_1k.txt")

MODEL_NAME = "bert-base-chinese"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(OUT_DIR, "best_demo1_v2.pt")
LOG_CSV = os.path.join(OUT_DIR, "train_log.csv")

MAX_LEN = 64        # 别降到 48，会截断 1/4 样本
BATCH = 16          # 想试 32 的话把 LR 一起提到 3e-5，否则等于换了一次实验
LR = 2e-5
EPOCHS = 6
PATIENCE = 2        # dev_acc 连续 2 轮不涨就停
SEED = 42


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ------------------------- 读数据 -------------------------
def read_tnews(path):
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
            if len(parts) < 4 or not parts[3].strip():
                continue
            rows.append({
                "text": parts[3].strip(),
                "label_id": parts[1],
                "keywords": parts[4].strip() if len(parts) > 4 else "",
            })
    return rows


def dedup_by_text(rows):
    """同一份文件内部按 text 去重，保留第一次出现的。"""
    seen, out = set(), []
    for r in rows:
        if r["text"] in seen:
            continue
        seen.add(r["text"])
        out.append(r)
    return out


def build_input_text(r):
    """原脚本的做法：正文 + 空格 + 关键词（逗号换空格）。"""
    if r["keywords"]:
        return r["text"] + " " + r["keywords"].replace(",", " ")
    return r["text"]


# ------------------------- 预分词 -------------------------
def encode(rows, id2idx, tok):
    texts = [build_input_text(r) for r in rows]
    enc = tok(
        texts,
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    )
    labels = torch.tensor([id2idx[r["label_id"]] for r in rows], dtype=torch.long)
    return TensorDataset(enc["input_ids"], enc["attention_mask"], labels)


# ------------------------- 评估 -------------------------
@torch.no_grad()
def evaluate(model, ds):
    model.eval()
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    correct = total = 0
    loss_sum = 0.0
    n_batch = 0
    all_pred, all_lab = [], []
    for input_ids, attn, labels in loader:
        out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
        loss_sum += out.loss.item()
        n_batch += 1
        pred = out.logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        all_pred.append(pred)
        all_lab.append(labels)
    acc = correct / total
    avg_loss = loss_sum / max(n_batch, 1)
    return acc, avg_loss, torch.cat(all_pred).numpy(), torch.cat(all_lab).numpy()


# ------------------------- 主流程 -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="小样本快速验证脚本能否跑通")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()

    set_seed(SEED)
    epochs = 1 if args.smoke else args.epochs

    # 1. 读 + 去重
    train = read_tnews(TRAIN_FILE)
    dev = read_tnews(DEV_FILE)
    test = read_tnews(TEST_FILE)
    print(f"原始条数  train={len(train)}  dev={len(dev)}  test={len(test)}")

    train = dedup_by_text(train)
    dev = dedup_by_text(dev)
    test = dedup_by_text(test)
    print(f"文件内去重后  train={len(train)}  dev={len(dev)}  test={len(test)}")

    dev_texts = {r["text"] for r in dev}
    test_texts = {r["text"] for r in test}
    before = len(train)
    train = [r for r in train if r["text"] not in dev_texts and r["text"] not in test_texts]
    # 再防一手：train 内部可能同一文本挂了两个标签，按 text 只留一条
    train = dedup_by_text(train)
    print(f"剔除与 dev/test 重叠的样本: {before - len(train)} 条  ->  train={len(train)}")

    if args.smoke:
        train, dev, test = train[:200], dev[:100], test[:100]
        print(f"[smoke] 只取 train={len(train)} dev={len(dev)} test={len(test)}，epochs=1")

    # 2. 标签映射（用 train 的原始 id 建表，保证 dev/test 能对上）
    ids = sorted({r["label_id"] for r in read_tnews(TRAIN_FILE)}, key=lambda x: int(x))
    id2idx = {lid: i for i, lid in enumerate(ids)}
    idx2label = {i: lid for lid, i in id2idx.items()}
    print(f"类别数: {len(id2idx)}")

    from collections import Counter
    print("每个类多少条(train, 去重后):", Counter(r["label_id"] for r in train).most_common())

    # 3. 分词 + 张量化
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    tr_ds = encode(train, id2idx, tok)
    dv_ds = encode(dev, id2idx, tok)
    te_ds = encode(test, id2idx, tok)
    print(f"预分词完成，用时 {time.time() - t0:.1f}s  input_ids={tuple(tr_ds.tensors[0].shape)}")

    train_loader = DataLoader(tr_ds, batch_size=BATCH, shuffle=True, drop_last=False)
    print(f"每轮步数: {len(train_loader)}")

    # 4. 模型 / 优化器 / 调度器
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(id2idx), local_files_only=True
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    # 5. 训练
    best_acc = 0.0
    best_epoch = 0
    bad_epochs = 0
    log_rows = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        run_loss = 0.0
        ep_t0 = time.time()
        for step, (input_ids, attn, labels) in enumerate(train_loader, 1):
            optimizer.zero_grad()
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            run_loss += loss.item()
            if step % 50 == 0 or step == len(train_loader):
                print(f"  ep{epoch} step{step}/{len(train_loader)} "
                      f"loss={loss.item():.4f} 累计{time.time() - t_start:.0f}s", flush=True)

        ep_sec = time.time() - ep_t0
        train_loss = run_loss / len(train_loader)
        dev_acc, dev_loss, _, _ = evaluate(model, dv_ds)
        print(f"=== ep{epoch} train_loss={train_loss:.4f} dev_acc={dev_acc:.4f} "
              f"dev_loss={dev_loss:.4f} 本轮{ep_sec:.0f}s ===", flush=True)

        log_rows.append({
            "epoch": epoch, "train_loss": round(train_loss, 4),
            "dev_acc": round(dev_acc, 4), "dev_loss": round(dev_loss, 4),
            "epoch_sec": round(ep_sec, 1),
        })
        with open(LOG_CSV, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
            w.writeheader()
            w.writerows(log_rows)

        if dev_acc > best_acc + 1e-6:
            best_acc, best_epoch = dev_acc, epoch
            bad_epochs = 0
            torch.save(model.state_dict(), CKPT)
            print(f"    ↑ 当前最优({dev_acc:.4f})，已保存 {os.path.basename(CKPT)}", flush=True)
        else:
            bad_epochs += 1
            print(f"    未提升，早停计数 {bad_epochs}/{PATIENCE}", flush=True)
            if bad_epochs >= PATIENCE:
                print(f"    连续 {PATIENCE} 轮无提升，停止训练")
                break

    # 6. 取最优权重在 test 上评估
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    test_acc, test_loss, pred, gold = evaluate(model, te_ds)
    print(f"\n最终：best_dev_acc={best_acc:.4f}(ep{best_epoch})  "
          f"test_acc={test_acc:.4f}  test_loss={test_loss:.4f}")

    try:
        from sklearn.metrics import f1_score, classification_report
        all_labels = list(range(len(id2idx)))
        print("test macro-F1 =", round(f1_score(gold, pred, labels=all_labels, average="macro", zero_division=0), 4))
        names = [idx2label[i] for i in all_labels]
        print(classification_report(gold, pred, labels=all_labels, target_names=names,
                                    digits=4, zero_division=0))
    except ImportError:
        print("（未安装 sklearn，跳过 F1 与分类报告）")

    print(f"总耗时 {(time.time() - t_start) / 60:.1f} 分钟；日志已写入 {LOG_CSV}")


if __name__ == "__main__":
    main()
