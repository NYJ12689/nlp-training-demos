# -*- coding: utf-8 -*-
"""
基线对照：传统机器学习（jieba 分词 + TF-IDF + 朴素贝叶斯 / 线性模型）
对应 B 站那类"基于机器学习的新闻文本分类"视频的标准流程，
用来和 BERT 微调做同数据同口径的对比。

产物：runs/tfidf_nb/result.json
"""
import io
import json
import time
from pathlib import Path

import jieba
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

SEP = "_!_"
LABEL_CN = {"100": "故事", "101": "文化", "102": "娱乐", "103": "体育", "104": "财经",
            "106": "房产", "107": "汽车", "108": "教育", "109": "科技", "110": "军事",
            "112": "旅游", "113": "国际", "114": "股票", "115": "农业", "116": "游戏"}
STOP = set("的 了 是 在 和 也 有 就 不 人 都 一 一个 上 中 到 说 要 去 你 我 他 她 它 们 "
           "这 那 与 为 对 而 及 或 等 被 把 从 但 又 很 更 最 会 能 可 于 以 之 其".split())


def read(path):
    rows = []
    for raw in io.open(path, encoding="utf-8").read().splitlines():
        p = raw.split(SEP)
        if len(p) < 4 or not p[3].strip():
            continue
        kw = p[4].strip() if len(p) > 4 else ""
        rows.append((p[3].strip(), kw, p[1]))
    return rows


def cut(text, kw=""):
    """jieba 精确模式 + 去停用词；关键词一并切进来（与 BERT 版输入口径一致）"""
    words = [w.strip() for w in jieba.lcut(text) if w.strip()]
    words = [w for w in words if w not in STOP and len(w) > 1]
    if kw:
        words += [w for w in kw.replace(",", " ").split() if w and w not in STOP]
    return " ".join(words)


def main():
    tr, dv, te = read(r"D:\ing\train_3k.txt"), read(r"D:\ing\dev_1k.txt"), read(r"D:\ing\test_1k.txt")
    print(f"数据 train={len(tr)} dev={len(dv)} test={len(te)}")

    t0 = time.time()
    Xtr = [cut(t, k) for t, k, _ in tr]
    Xte = [cut(t, k) for t, k, _ in te]
    ytr = [l for _, _, l in tr]
    yte = [l for _, _, l in te]
    print(f"[分词] 耗时 {time.time()-t0:.1f}s，样例: {Xtr[0][:60]}")

    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=1)
    Atr, Ate = vec.fit_transform(Xtr), vec.transform(Xte)
    print(f"[向量化] 特征维度 {Atr.shape[1]}")

    names = [LABEL_CN[l] for l in sorted(set(ytr), key=lambda x: int(x))]
    results = {}
    models = {
        "朴素贝叶斯": MultinomialNB(alpha=0.1),
        "逻辑回归": LogisticRegression(max_iter=1000, C=4.0),
        "线性SVM": LinearSVC(C=1.0),
    }
    for name, clf in models.items():
        t1 = time.time()
        clf.fit(Atr, ytr)
        pred = clf.predict(Ate)
        acc = accuracy_score(yte, pred)
        f1 = f1_score(yte, pred, average="macro")
        results[name] = {"acc": round(acc, 4), "macro_f1": round(f1, 4),
                         "train_seconds": round(time.time() - t1, 1)}
        print(f"[{name}] acc={acc:.4f} macro_f1={f1:.4f} 训练 {time.time()-t1:.1f}s")
        if name == "朴素贝叶斯":
            print(classification_report(yte, pred, labels=sorted(set(ytr), key=lambda x: int(x)),
                                        target_names=names, digits=4, zero_division=0))

    out = Path("runs/tfidf_nb")
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"results": results, "n_features": int(Atr.shape[1]),
               "note": "jieba 分词 + TF-IDF(1-2gram) + 传统分类器；输入含关键词"},
              io.open(out / "result.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[完成] {out.resolve()}")


if __name__ == "__main__":
    main()