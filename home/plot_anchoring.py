#!/usr/bin/env python3
"""
plot_anchoring.py -- are the time estimates anchored to the budget given in the prompt?

Reads <run_dir>/eval/per_sample.csv written by eval.py (needs est_lo_h, est_hi_h, gold_lo_h, gold_hi_h, budget_hours).
Left panel : model estimate vs gold time (log-log). Slope 1 on the diagonal = estimates track the true time.
Right panel: (estimate / gold) vs (budget / gold). Slope near 1 = the estimate follows the budget, not the true time.

Outputs (written to <run_dir>/eval_anchoring/ for every run_dir given, unless --out_dir is set):
    anchoring.pdf   the figure
    report.md       everything the script prints (slopes, joint fits, CIs, ...)

Usage: python plot_anchoring.py --run_dirs runs/gpt54 runs/gpt56-sol
"""
import argparse, csv, math, os, sys
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#2F6DB5", "#E07A2E", "#3A9D6B", "#8E6BB8"]

LOG = []                                   # every printed line is collected here
def emit(s=""):
    print(s)
    LOG.append(s)


def load(run_dir):
    pts, st = [], {"perturbed_rows": 0, "parse_error": 0, "invalid_value": 0}
    with open(os.path.join(run_dir, "eval", "per_sample.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("type", "") != "perturbed":
                continue                      # originals are ignored by the analysis anyway
            st["perturbed_rows"] += 1
            try:
                el, eh = float(r["est_lo_h"]), float(r["est_hi_h"])
                gl, gh, b = float(r["gold_lo_h"]), float(r["gold_hi_h"]), float(r["budget_hours"])
            except (ValueError, KeyError):
                st["parse_error"] += 1
                continue
            if not all(map(math.isfinite, (el, eh, gh, b))) or eh <= 0 or gh <= 0 or b <= 0:
                st["invalid_value"] += 1
                continue
            est = math.sqrt(el * eh) if el > 0 else eh
            gold = math.sqrt(gl * gh) if gl > 0 else gh
            pts.append((est, gold, b, r.get("type", ""), r.get("gold", ""), r.get("paper_id", ""), el, eh))
    emit(f"[{os.path.basename(run_dir.rstrip('/'))}] perturbed rows in csv={st['perturbed_rows']}  "
         f"dropped: parse_error={st['parse_error']}, invalid_value={st['invalid_value']}  kept={len(pts)}")
    return pts


def write_outputs(fig, run_dirs, out_dirs):
    """Save the figure as PDF and the collected printout as report.md in each output folder."""
    for od in out_dirs:
        os.makedirs(od, exist_ok=True)
        pdf_path = os.path.join(od, "anchoring.pdf")
        md_path = os.path.join(od, "report.md")
        fig.savefig(pdf_path)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("# Anchoring report\n\n")
            f.write(f"- Generated: {datetime.now():%Y-%m-%d %H:%M:%S}\n")
            f.write(f"- Run dirs: {', '.join(run_dirs)}\n")
            f.write(f"- Command: `{' '.join(sys.argv)}`\n")
            f.write(f"- Figure: [anchoring.pdf](anchoring.pdf)\n\n")
            f.write("## Output\n\n```text\n")
            f.write("\n".join(LOG) + "\n")
            f.write("```\n")
        emit(f"-> {pdf_path}")
        emit(f"-> {md_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dirs", nargs="+", default=["/home/aditya.m11/tcs/p1_rai/home/runs/gpt54",
                                                      "/home/aditya.m11/tcs/p1_rai/home/runs/gpt56-sol"])
    ap.add_argument("--out_dir", default=None,
                    help="override output folder (default: <run_dir>/eval_anchoring for each run dir)")
    a = ap.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.3))
    for k, rd in enumerate(a.run_dirs):
        pts = [p for p in load(rd) if p[3] == "perturbed"]      # originals have budget == gold, uninformative here
        if len(pts) < 3:
            emit(f"{rd}: too few points"); continue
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
        emit(f"{name}: n={len(pts)} papers={len(papers)}  slope est~gold {s1:.2f}  |  slope (est/gold)~(budget/gold) {s2:.2f}")
        emit(f"   joint fit (log10): est ~ {cg:.2f}*gold [{gl:.2f}, {gh:.2f}] + {cb:.2f}*budget [{bl:.2f}, {bh:.2f}]"
             f"  (95% CI, papers resampled)")
        emit(f"   budget lies inside the model's estimated range: {100 * inside:.1f}% of answers")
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
    fig.tight_layout()

    out_dirs = [a.out_dir] if a.out_dir else [os.path.join(rd, "eval_anchoring") for rd in a.run_dirs]
    write_outputs(fig, a.run_dirs, out_dirs)


if __name__ == "__main__":
    main()