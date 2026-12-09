"""
Prior-matched random baseline: shuffle the gold labels so predictions have exactly the gold class frequencies.
No LLM, no API.

    python random_baseline_min.py --annotations runs/gpt56/annotations.jsonl --out-dir runs/random_prior
"""
import argparse
import json
import os
import random
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--annotations", required=True)
ap.add_argument("--out-dir", default="runs/random_prior")
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()

with open(args.annotations, encoding="utf-8") as f:
    samples = [json.loads(line) for line in f if line.strip()]

golds = [s["gold_label"] for s in samples]
preds = golds[:]
random.Random(args.seed).shuffle(preds)          # same class counts as gold, random assignment

os.makedirs(args.out_dir, exist_ok=True)
with open(os.path.join(args.out_dir, "results.jsonl"), "w", encoding="utf-8") as f:
    for s, p in zip(samples, preds):
        row = {k: v for k, v in s.items() if k != "prompt"}   # keep metadata for grouping, drop the prompt text
        row.update({"model": "random-prior-matched", "pred_label": p, "correct": p == s["gold_label"]})
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print("gold counts:", dict(Counter(golds)))
print("pred counts:", dict(Counter(preds)))
print("accuracy:", sum(g == p for g, p in zip(golds, preds)) / len(golds))