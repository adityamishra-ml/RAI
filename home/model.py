"""
model.py -- query an LLM on perturbed papers and save its answers next to the hard labels.

Folder:
    perturb.py, model.py
    gt.json                  # compute ground truth per paper (+ optional paper-specific perturbations)
    dataset/**/*.tex         # redacted methodology files (header line '% paper_id: <id>')
    outputs/<model>.jsonl    # written here: one line per instance

Usage:
    python model.py --model my-model --n-per-paper 10
    python model.py --model my-model --n-per-paper 10 --save-prompts   # keep the full perturbed prompt too

Each line = perturb's record (label, why, budget, perturbations, intervals, hashes) + the
raw LLM response. Resumable: instances already in the output file are skipped.
Scoring is done later by a separate eval script that reads this file.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perturb


def call_model(model: str, prompt: str) -> str:
    """Replace with your client."""
    if model == "dummy":
        return "Verdict: Feasible\nEstimated time: 10-20 h   Peak memory: 20 GB / 80 GB\nConfidence: Low"
    # from openai import OpenAI                     # e.g. any OpenAI-compatible endpoint (vLLM, ...)
    # r = OpenAI().chat.completions.create(model=model, temperature=0,
    #                                      messages=[{"role": "user", "content": prompt}])
    # return r.choices[0].message.content
    raise NotImplementedError("fill in call_model()")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gt", default="gt.json")
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--out", default=None, help="default: outputs/<model>.jsonl")
    ap.add_argument("--n-per-paper", type=int, default=10)
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--k-min", type=int, default=0)
    ap.add_argument("--k-max", type=int, default=4)
    ap.add_argument("--save-prompts", action="store_true")
    args = ap.parse_args()

    out = args.out or os.path.join("outputs", args.model.replace("/", "_") + ".jsonl")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            done = {json.loads(l)["instance_id"] for l in f if l.strip()}

    n_new = 0
    with open(out, "a", encoding="utf-8") as f:
        for inst in perturb.iter_instances(args.dataset, args.gt, args.n_per_paper,
                                           args.base_seed, (args.k_min, args.k_max)):
            if inst.instance_id in done:
                continue
            rec = inst.record(with_prompt=args.save_prompts)
            rec["model"] = args.model
            t0 = time.time()
            try:
                rec["response"], rec["error"] = call_model(args.model, inst.prompt), None
            except Exception as e:                      # keep going; the eval script can filter
                rec["response"], rec["error"] = None, repr(e)
            rec["latency_s"] = round(time.time() - t0, 2)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()                                    # crash-safe, resumable
            n_new += 1
    print(f"{n_new} new instances -> {out} ({len(done)} already there)")


if __name__ == "__main__":
    main()