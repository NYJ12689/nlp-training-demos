# -*- coding: utf-8 -*-
"""数据集体检 + CPU 速度基准，结果写入 stats.json（避免终端编码问题）。"""
import json, time, collections
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

FILES = {"train": ("D:/ing/train_3k.txt", "utf-8"),
         "dev": ("D:/ing/dev_1k.txt", "utf-8"),
         "test": ("D:/ing/test_1k.txt", "utf-8")}


def load(path, enc="utf-8"):
    rows = []
    for line in open(path, "rb"):
        try:
            s = line.decode(enc)
        except UnicodeDecodeError:
            continue
        p = s.rstrip("\n").split("_!_")
        if len(p) >= 4 and p[3].strip():
            rows.append({"label": p[1], "label_desc": p[2], "text": p[3]})
    return rows


stats = {}
for k, (p, enc) in FILES.items():
    rows = load(p, enc)
    stats[k] = {
        "n": len(rows),
        "classes": len(set(r["label"] for r in rows)),
        "dist": dict(collections.Counter(r["label_desc"] for r in rows)),
        "avg_len": round(sum(len(r["text"]) for r in rows) / len(rows), 1),
        "max_len": max(len(r["text"]) for r in rows),
        "sample": rows[0],
    }

# 速度基准：跑 3 个 batch 的 前向+反向
tok = AutoTokenizer.from_pretrained("bert-base-chinese")
model = AutoModelForSequenceClassification.from_pretrained("bert-base-chinese", num_labels=15)
model.train()
opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
bs, ml = 16, 48
texts = [r["text"] for r in load(FILES["train"][0])[:bs]]
enc = tok(texts, padding="max_length", truncation=True, max_length=ml, return_tensors="pt")
labels = torch.zeros(bs, dtype=torch.long)
t0 = time.time()
for _ in range(2):
    opt.zero_grad()
    out = model(**enc, labels=labels)
    out.loss.backward()
    opt.step()
dt = (time.time() - t0) / 2
stats["benchmark"] = {"batch": bs, "max_len": ml, "sec_per_step": round(dt, 2),
                      "est_epoch_sec_3k": round(dt * (3000 // bs), 0)}

json.dump(stats, open("stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("done")