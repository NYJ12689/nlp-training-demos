# -*- coding: utf-8 -*-
"""汇总 runs/*/result.json 的关键指标，输出对比表。"""
import glob
import json

rows = []
for p in sorted(glob.glob("runs/*/result.json")):
    r = json.load(open(p, encoding="utf-8"))
    h = r["hyperparams"]
    rows.append((r["experiment"], h["lr"], h["batch_size"], h["dropout"], h["epochs"],
                 r["best_dev_acc"], r["test_acc"], r["test_macro_f1"]))

print(f"{'实验':<10}{'lr':<9}{'bs':<5}{'dropout':<9}{'ep':<4}{'best_dev':<10}{'test_acc':<10}{'macro_f1'}")
for x in rows:
    print(f"{x[0]:<10}{x[1]:<9}{x[2]:<5}{x[3]:<9}{x[4]:<4}{x[5]:<10.4f}{x[6]:<10.4f}{x[7]:.4f}")