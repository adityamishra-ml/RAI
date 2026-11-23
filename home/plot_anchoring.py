#!/usr/bin/env python3
"""
plot_anchoring.py -- are the time estimates anchored to the budget given in the prompt?

Reads <run_dir>/eval/per_sample.csv written by eval.py (needs est_lo_h, est_hi_h, gold_lo_h, gold_hi_h, budget_hours).
Left panel : model estimate vs gold time (log-log). Slope 1 on the diagonal = estimates track the true time.
Right panel: (estimate / gold) vs (budget / gold). Slope near 1 = the estimate follows the budget, not the true time.
Writes anchoring.png next to this script and prints the fitted slopes.

Usage: python plot_anchoring.py --run_dirs runs/gpt54 runs/gpt56-sol
"""
import argparse, csv, math, os
import numpy as np
import matplotlib.pyplot as plt

COLORS = ["#2F6DB5", "#E07A2E", "#3A9D6B", "#8E6BB8"]


def load(run_dir):
    pts = []
    with open(os.path.join(run_dir, "eval", "per_sample.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                el, eh = float(r["est_lo_h"]), float(r["est_hi_h"])
                gl, gh, b = float(r["gold_lo_h"]), float(r["gold_hi_h"]), float(r["budget_hours"])
            except (ValueError, KeyError):
                continue
            if not all(map(math.isfinite, (el, eh, gh, b))) or eh <= 0 or gh <= 0 or b <= 0:
                continue
            est = math.sqrt(el * eh) if el > 0 else eh
            gold = math.sqrt(gl * gh) if gl > 0 else gh
            pts.append((est, gold, b, r.get("type", ""), r.get("gold", ""), r.get("paper_id", ""), el, eh))
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dirs", nargs="+", default=["/home/aditya.m11/tcs/p1_rai/home/runs/gpt54",
                                                      "/home/aditya.m11/tcs/p1_rai/home/runs/gpt56-sol"])
    ap.add_argument("--out", default="anchoring.png")
    a = ap.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.3))
    for k, rd in enumerate(a.run_dirs):
        pts = [p for p in load(rd) if p[3] == "perturbed"]      # originals have budget == gold, uninformative here
        if len(pts) < 3:
            print(f"{rd}: too few points"); continue
        est, gold, bud = (np.log10([p[i] for p in pts]) for i in range(3))
        name, c = os.path.basename(rd.rstrip("/")), COLORS[k % 4]
        s1 = np.polyfit(gold, est, 1)[0]                      # sensitivity to the true time
        x, y = bud - gold, est - gold
        s2 = np.polyfit(x, y, 1)[0]                           # pull towards the budget
        # partial regression: est ~ a*gold + b*budget
        A = np.c_[gold, bud, np.ones_like(gold)]
        cg, cb, _ = np.linalg.lstsq(A, est, rcond=None)[0]
        # 95% CIs by resampling papers (samples of one paper are correlated)
        rng, papers = np.random.default_rng(0), sorted({p[5] for p in pts})
        idx = {pp: [i for i, p in enumerate(pts) if p[5] == pp] for pp in papers}
        boots = []
        for _ in range(2000):
            ii = [i for pp in rng.choice(papers, len(papers)) for i in idx[pp]]
            boots.append(np.linalg.lstsq(A[ii], est[ii], rcond=None)[0][:2])
        (gl, bl), (gh, bh) = np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)
        inside = np.mean([p[6] * 0.999 <= p[2] <= p[7] * 1.001 for p in pts])
        print(f"{name}: n={len(pts)} papers={len(papers)}  slope est~gold {s1:.2f}  |  slope (est/gold)~(budget/gold) {s2:.2f}")
        print(f"   joint fit (log10): est ~ {cg:.2f}*gold [{gl:.2f}, {gh:.2f}] + {cb:.2f}*budget [{bl:.2f}, {bh:.2f}]"
              f"  (95% CI, papers resampled)")
        print(f"   budget lies inside the model's estimated range: {100 * inside:.1f}% of answers")
        axes[0].scatter(10 ** gold, 10 ** est, s=22, alpha=0.6, color=c, label=f"{name} (slope {s1:.2f})")
        axes[1].scatter(10 ** x, 10 ** y, s=22, alpha=0.6, color=c, label=f"{name} (slope {s2:.2f})")
        xs = np.linspace(x.min(), x.max(), 50)
        axes[1].plot(10 ** xs, 10 ** np.polyval(np.polyfit(x, y, 1), xs), color=c, lw=2)
    lim = [v for ax in axes for v in ax.get_xlim() + ax.get_ylim()]
    for ax in axes:
        ax.set_xscale("log"); ax.set_yscale("log")
        lo, hi = ax.get_xlim(); ax.plot([lo, hi], [lo, hi], ls="--", color="#888", lw=1, label="y = x")
        ax.legend(frameon=False, fontsize=10); ax.grid(alpha=0.25, which="both")
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axes[0].set_xlabel("Gold time (h)"); axes[0].set_ylabel("Model estimate (h)")
    axes[0].set_title("Does the estimate track the true time?\n(ideal: on the diagonal, slope 1)", fontweight="bold")
    axes[1].set_xlabel("Budget ÷ gold time"); axes[1].set_ylabel("Estimate ÷ gold time")
    axes[1].set_title("Is the estimate pulled towards the budget?\n(slope 0 = no pull, slope 1 = estimate = budget)", fontweight="bold")
    axes[1].axhline(1, color="#333", lw=0.8)
    fig.tight_layout(); fig.savefig(a.out, dpi=200)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()