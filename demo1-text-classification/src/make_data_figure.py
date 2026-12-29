# -*- coding: utf-8 -*-
"""从 stats.json 画数据集类别分布图。"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

CN = {"news_story": "故事", "news_culture": "文化", "news_entertainment": "娱乐",
      "news_sports": "体育", "news_finance": "财经", "news_house": "房产",
      "news_car": "汽车", "news_edu": "教育", "news_tech": "科技",
      "news_military": "军事", "news_travel": "旅游", "news_world": "国际",
      "stock": "股票", "news_agriculture": "农业", "news_game": "游戏"}

s = json.load(open("stats.json", encoding="utf-8"))
tr = {CN.get(k, k): v for k, v in s["train"]["dist"].items()}
order = sorted(tr, key=lambda k: -tr[k])

fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
x = np.arange(len(order))
axes[0].bar(x, [tr[k] for k in order], color="#2b7a78")
axes[0].set_xticks(x); axes[0].set_xticklabels(order, rotation=45, ha="right")
axes[0].set_title("训练集各类别样本数（共 3000 条）")
axes[0].set_ylabel("样本数"); axes[0].grid(alpha=0.3, axis="y")
for i, k in enumerate(order):
    axes[0].text(i, tr[k] + 3, str(tr[k]), ha="center", fontsize=8)

lens = [s["train"]["avg_len"]]
axes[1].bar(["平均长度", "最长"], [s["train"]["avg_len"], s["train"]["max_len"]],
            color=["#c0392b", "#d68910"])
axes[1].set_title("标题长度分布（字数）")
axes[1].grid(alpha=0.3, axis="y")
for i, v in enumerate([s["train"]["avg_len"], s["train"]["max_len"]]):
    axes[1].text(i, v + 1, str(v), ha="center")

fig.tight_layout()
fig.savefig("runs/data_dist.png", dpi=160)
print("已生成 runs/data_dist.png")