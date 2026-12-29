# -*- coding: utf-8 -*-
"""从 runs/<name>/result.json 重绘报告用图（不重新训练）。

用法: python make_figures.py main lr5e-5 drop0.3 bs32
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def draw_curves(res, out):
    h = res["history"]
    ep = [x["epoch"] for x in h]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].plot(ep, [x["train_loss"] for x in h], "o-", color="#2b7a78", lw=2)
    axes[0].set_title("训练损失 train_loss")
    axes[0].set_ylim(0, max(x["train_loss"] for x in h) * 1.15)

    axes[1].plot(ep, [x["dev_acc"] for x in h], "o-", color="#c0392b", lw=2)
    axes[1].set_title("验证准确率 dev_acc")
    axes[1].set_ylim(0.5, 1.0)          # 固定 0.5~1，便于不同实验横向对比

    axes[2].plot(ep, [x["dev_loss"] for x in h], "o-", color="#8e44ad", lw=2)
    axes[2].set_title("验证损失 dev_loss")

    for ax, key in zip(axes, ["train_loss", "dev_acc", "dev_loss"]):
        ax.set_xticks(ep)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        for x, y in zip(ep, [d[key] for d in h]):
            ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8)
    fig.suptitle(f"实验 {res['experiment']}：lr={res['hyperparams']['lr']} "
                 f"bs={res['hyperparams']['batch_size']} dropout={res['hyperparams']['dropout']}",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def draw_confusion(res, out):
    cm = np.array(res["confusion_matrix"])
    names = res["class_names"]
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(cm_norm, cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("预测类别", labelpad=8)
    ax.set_ylabel("真实类别", labelpad=12)
    ax.set_title(f"测试集混淆矩阵（{res['experiment']}，按真实类别归一化，acc={res['test_acc']:.4f}）")

    for i in range(len(names)):
        for j in range(len(names)):
            v = cm_norm[i, j]
            if v > 0.01:
                ax.text(j, i, f"{v:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=6.5,
                        color="white" if v > 0.55 else "#333333")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def draw_compare(runs, out):
    """多组实验的 dev_acc 曲线对比 + 最终测试 acc 柱状图。"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    colors = ["#2b7a78", "#c0392b", "#8e44ad", "#d68910", "#1f618d"]
    for i, r in enumerate(runs):
        h = r["history"]
        axes[0].plot([x["epoch"] for x in h], [x["dev_acc"] for x in h], "o-",
                     label=r["experiment"], color=colors[i % len(colors)], lw=2)
        axes[1].bar(r["experiment"], r["test_acc"], color=colors[i % len(colors)], alpha=0.85)
        axes[1].text(i, r["test_acc"] + 0.005, f"{r['test_acc']:.4f}", ha="center", fontsize=9)

    axes[0].set_title("验证准确率对比")
    axes[0].set_xlabel("epoch")
    axes[0].set_xticks(sorted({x["epoch"] for r in runs for x in r["history"]}))
    axes[0].set_ylim(0.5, 1.0)
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].set_title("测试集准确率对比")
    axes[1].set_ylim(0.5, 1.0)
    axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    names = sys.argv[1:] or ["main"]
    results = []
    for n in names:
        p = Path("runs") / n / "result.json"
        if not p.exists():
            print(f"跳过 {n}：无 result.json")
            continue
        res = json.load(open(p, encoding="utf-8"))
        draw_curves(res, p.parent / "curves.png")
        draw_confusion(res, p.parent / "confusion.png")
        results.append(res)
        print(f"已重绘 {n}")
    if len(results) > 1:
        draw_compare(results, Path("runs") / "compare.png")
        print("已生成 runs/compare.png")