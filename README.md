# NLP 实验室新生入门 Demo

实验室新生培训的代码练习集合，按阶段逐步推进，每个 Demo 独立成目录、可单独复现。

## Demo 清单

| 编号 | 任务 | 方法 | 状态 |
|---|---|---|---|
| Demo1 | 中文新闻标题文本分类（TNews 15 类） | BERT / RoBERTa-wwm 微调 + 传统 ML 对照 | ✅ 已完成 |
| Demo2 | 命名实体识别（NER） | BERT 判别式序列标注 | ⬜ 待完成 |
| Demo3 | 基于指令微调的 NER | 大模型 SFT（生成式） | ⬜ 待完成 |
| Demo4 | 基于上下文学习的 NER | ICL（不微调） | ⬜ 待完成 |

## 环境

- Python 3.9
- torch 2.8.0（CPU 可跑 Demo1；Demo3 需 GPU）
- transformers 4.57+
- scikit-learn / matplotlib / numpy / pandas
- swanlab（可选，训练过程可视化）

```bash
pip install -r requirements.txt
```

国内网络建议设置模型镜像：

```powershell
# Windows PowerShell
$env:HF_ENDPOINT="https://hf-mirror.com"
```

## 目录结构

```
nlp-demos/
├── README.md
├── requirements.txt
└── demo1-text-classification/
    ├── README.md            # Demo1 任务、结果、复现命令
    ├── src/                 # 训练 / 对照 / 绘图脚本
    └── report/              # 实验报告（md + pdf）与图表证据
```

## 复现

各 Demo 的运行方式、参数与产物说明见对应目录下的 `README.md`。
