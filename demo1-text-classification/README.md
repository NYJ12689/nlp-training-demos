# Demo1：基于 BERT 的中文新闻标题分类

今日头条 TNews 数据集 15 分类任务。用 PyTorch + Hugging Face 独立实现数据预处理、训练、评估全流程，SwanLab 记录训练过程；并与传统机器学习（TF-IDF + 朴素贝叶斯 / 线性模型）做同数据同口径对照。

## 实验结果

| 版本 | 关键改动 | test_acc | macro-F1 | test_loss |
|---|---|---|---|---|
| v1 基线 | bert-base-chinese，仅标题 | 82.52% | 0.8084 | 0.6557 |
| v2 kw | + 关键词字段并入输入 | 85.71% | 0.8229 | 0.5677 |
| **v2 rob_kw** | + roberta-wwm-ext 底座 | **86.75%** | **0.8474** | **0.5261** |

参考指标 acc 83%，最终版超出 3.75 个百分点。

最终版训练曲线与混淆矩阵见 `report/figures/rob_kw/`。

## 目录结构

```
demo1-text-classification/
├── README.md
├── src/
│   ├── demo1.py               # 手写学习版（逐段对应训练流程）
│   ├── demo1_tnews.py         # 基线版（仅标题，对应 v1 main）
│   ├── demo1_tnews_v2.py     # 优化版（关键词 / 类加权 / 选模开关）
│   ├── demo1_v2.py            # 改进版（数据去重等，带实测依据）
│   ├── baseline_tfidf.py     # 传统 ML 对照（jieba + TF-IDF + NB / 线性模型）
│   ├── make_figures.py        # 从 result.json 重绘曲线与混淆矩阵
│   ├── make_data_figure.py    # 数据集分布图
│   ├── summarize.py           # 汇总多组实验结果对比表
│   └── probe_stats.py         # 数据集体检 + CPU 速度基准
└── report/
    ├── Demo1_实验报告.md        # 完整实验报告（指标、超参分析、误判分析）
    ├── Demo1_实验报告.pdf
    └── figures/                # 各实验 result.json 与曲线 / 混淆矩阵图
```

每个 `figures/<name>/result.json` 含完整指标、逐轮 history、分类别 P/R、混淆矩阵、误判样例。

## 环境

- Python 3.9
- torch 2.8.0（CPU 版即可）
- transformers 4.57.6
- scikit-learn 1.6.1
- matplotlib 3.9.4
- swanlab 0.10.6（可选）

```bash
pip install -r ../requirements.txt
```

## 数据

TNews 格式，每行 `id_!_标签id_!_标签英文名_!_标题_!_关键词`，分隔符 `_!_`。本实验使用子集：train 3000 / dev 1000 / test 1064，15 个类别。

数据不随仓库提供，请从官方渠道获取后放到任意目录，用 `--train / --dev / --test` 指定路径（脚本默认路径为 `D:/ing/`，按本机环境修改）。

## 复现

在 `demo1-text-classification/` 目录下执行：

```bash
# 基线（约 35 分钟，CPU）
python src/demo1_tnews.py --name main --lr 2e-5 --bs 16 --epochs 3 --dropout 0.1

# 关键词版
python src/demo1_tnews_v2.py --name kw --use_keywords 1 --max_len 56 --epochs 3

# roberta + 关键词（最终版）
python src/demo1_tnews_v2.py --name rob_kw --model hfl/chinese-roberta-wwm-ext \
    --use_keywords 1 --max_len 56 --epochs 4

# 超参消融
python src/demo1_tnews.py --name lr5e-5  --lr 5e-5 --epochs 2
python src/demo1_tnews.py --name drop0.3 --dropout 0.3 --epochs 2
python src/demo1_tnews.py --name bs32    --bs 32 --epochs 2

# 传统 ML 对照
python src/baseline_tfidf.py

# 重绘图表（不重新训练）
python src/make_figures.py main lr5e-5 drop0.3 bs32
```

## 主要结论

1. **最大收益来自数据利用而非调参**：原始数据的"关键词"字段被基线丢弃，并入输入后单步提升 3.2 个点，准确率与损失同时改善。
2. **小 batch 优于大 batch**：3000 条小数据下，参数更新次数比单步梯度精度更重要（bs32 掉 2.4 个点）。
3. **macro-F1 是比 acc 更敏感的指标**：dropout 从 0.1 提到 0.3 时 acc 仅降 1.2 点，macro-F1 降 5.4 点，能提前暴露小类退化。
4. **过拟合点随信息量后移**：基线第 3 轮回退，加关键词后第 3 轮仍上升，RoBERTa 版稳定在第 3~4 轮。

## 说明

- 全程 CPU 训练，无 GPU 依赖；
- eval 时显式传入 `labels=list(range(num_labels))`，避免测试集缺少某类时 `classification_report` 维度不匹配；
- 模型权重（`best_model.pt`，约 390MB）未提交到仓库，可通过复现命令重新生成；
- SwanLab 记录：基线 main 与最终版 rob_kw 已 online 上传到同一云端项目，看板链接 https://swanlab.cn/@Nyj/demo1-tnews-bert ；`--swanlab offline` 可仅本地记录，`--swanlab off` 关闭。
