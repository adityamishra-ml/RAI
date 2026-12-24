#!/usr/bin/env python3
"""
exp_d1_recalibration.py -- D1: can a simple monotone recalibration of the model's OWN estimates fix its verdicts?

No API calls. Reads the existing model.py runs (results.jsonl + annotations.jsonl), parses each answer with the
same parsers as eval.py / eval_reasons.py, and asks:

  If we keep the model's time estimate and memory claim but replace its decision rule
      "Feasible iff estimated time <= limit and memory fits"
  by a rule fitted on held-out papers, how much does macro-F1 move?

Two recalibration families (both fitted by grid search, maximising macro-F1 on the training papers):
  shift     Feasible iff  log10(est_mid / T) <= tau                       (1 parameter: a scale bias on time)
  rescale   Feasible iff  a*log10(est_mid) - log10(T) <= tau               (2 parameters: also corrects how
                                                                           strongly the estimate tracks the work)
  and, for both, one of three memory rules: "exceeds or may exceed" -> NF / only "exceeds" -> NF / ignore memory.
"Cannot be decided" answers are kept as they are (recalibration cannot create or remove them); answers without a
parsed time estimate keep the model's verdict; unparsed answers stay wrong.

Evaluation is cross-fitted: papers are split in half at random (--splits times); the rule is fitted on one half and
scored on the other, against the model's own verdicts on the SAME held-out samples. Original samples (all gold
Feasible) are never used for fitting; the rule fitted on the training papers is applied to the originals of the
held-out papers.

What it reports, per run
  * macro-F1 / balanced accuracy of the model as is vs after recalibration (held-out mean and 2.5-97.5% over splits),
    and the in-sample optimum (fit = test; an upper bound for any monotone rule on these estimates);
  * accuracy on original samples before / after;
  * ranking diagnostics a recalibration CANNOT change:
      AUC of the estimate ratio est/T for separating gold Feasible from gold time-limited Not feasible,
      Spearman correlation of the estimate with the gold time and with the budget T.
Reading: a large held-out gain with high AUC -> mostly a calibration (scale) problem, a harness / post-hoc rule
suffices. A small gain and low AUC / low Spearman with gold time -> the estimates themselves are wrong (ranking),
which a decision rule cannot fix.

Usage (from home/)
    python exp_d1_recalibration.py                                   # all standard + agentic model runs
    python exp_d1_recalibration.py --run_dirs runs/gpt56-sol runs/claude-opus-5-5 --splits 500
Writes experiments/d1_recalibration/{report.md, metrics.json}
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_home() -> str:
    """The folder with eval.py / eval_reasons.py / model.py: $CANITRUN_HOME, this folder, or ../home."""
    for d in (os.environ.get("CANITRUN_HOME"), HERE, os.path.join(HERE, "..", "home")):
        if d and os.path.isfile(os.path.join(d, "eval_reasons.py")):
            return os.path.abspath(d)
    sys.exit("cannot find eval.py / eval_reasons.py: put this script in home/, next to icml/ (../home), "
             "or export CANITRUN_HOME=/path/to/home")


HOME = _find_home()
sys.path.insert(0, HOME)
import eval as E                      # noqa: E402  (strict verdict parser, scores, load_run)
import eval_reasons as R              # noqa: E402  (estimate / memory parsers)

F, NF, U, UNP = E.F, E.NF, E.U, E.UNPARSED
CODE = {F: 0, NF: 1, U: 2, UNP: 3}
DEFAULT_RUNS = ["gpt54", "gpt54-agentic", "gpt56-sol", "gpt56-sol-agentic", "claude-opus-5-5",
                "claude-opus-5-5-agentic", "gpt56-sol-oracle-anchor"]
MEM_RULES = ("exceeds_or_may", "exceeds_only", "ignore")

def expand_run_dirs(dirs: list) -> list:
    """A folder without results.jsonl (e.g. runs/) is replaced by its sub-folders that have one."""
    out = []
    for d in dirs:
        if os.path.isfile(os.path.join(d, "results.jsonl")):
            out.append(d)
            continue
        subs = sorted(os.path.join(d, s) for s in os.listdir(d)
                      if os.path.isfile(os.path.join(d, s, "results.jsonl"))
                      and os.path.isfile(os.path.join(d, s, "annotations.jsonl")))
        if not subs:
            print(f"skipped {d}: no results.jsonl in it or in its sub-folders")
        out += subs
    return out



# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load(run_dir: str) -> list:
    raw, _ = E.load_run(run_dir, True)
    out = []
    for r in raw:
        e, f = E.enrich(r), R.enrich(r)
        est = (f["est_lo_h"], f["est_hi_h"]) if f["est_lo_h"] is not None else None
        T = (r.get("budget") or {}).get("hours")
        mid = R.geo_mid(*est) if est else None
        out.append({
            "instance_id": e["instance_id"], "paper_id": e["paper_id"], "type": e["type"],
            "gold": e["gold"], "pred": e["pred"], "nf_reason": e["nf_reason"],
            "x": math.log10(mid / T) if (mid and T and mid > 0) else None,          # log10(est / T)
            "log_est": math.log10(mid) if (mid and mid > 0) else None,
            "log_T": math.log10(T) if T else None,
            "log_gold": math.log10(f["gold_ref_h"]) if f.get("gold_ref_h") else None,
            "mem": f["memory_claim"],
        })
    return out


# ---------------------------------------------------------------------------
# Vectorised rules and scores
# ---------------------------------------------------------------------------
def rule_grid(taus, scales):
    return [(a, t, m) for a in scales for t in taus for m in MEM_RULES]


def pred_matrix(rows: list, grid: list) -> np.ndarray:
    """(len(grid), len(rows)) predicted label codes."""
    base = np.array([CODE[r["pred"]] for r in rows], dtype=np.int8)
    P = np.tile(base, (len(grid), 1))
    idx = [i for i, r in enumerate(rows) if r["pred"] in (F, NF) and r["log_est"] is not None and r["log_T"] is not None]
    if not idx:
        return P
    le = np.array([rows[i]["log_est"] for i in idx])
    lt = np.array([rows[i]["log_T"] for i in idx])
    mem = [rows[i]["mem"] for i in idx]
    mem_strict = np.array([m in ("exceeds", "may exceed") for m in mem])
    mem_hard = np.array([m == "exceeds" for m in mem])
    for gi, (a, tau, mr) in enumerate(grid):
        time_bad = (a * le - lt) > tau
        mbad = mem_strict if mr == "exceeds_or_may" else mem_hard if mr == "exceeds_only" else np.zeros_like(time_bad)
        P[gi, idx] = np.where(time_bad | mbad, CODE[NF], CODE[F])
    return P


def macro_f1_rows(P: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Macro-F1 per row of P (classes = gold classes present, as in eval.scores)."""
    f1s = []
    for l in np.unique(g):
        gl = g == l
        pl = P == l
        tp = (pl & gl).sum(1)
        fp = (pl & ~gl).sum(1)
        fn = (~pl & gl).sum(1)
        prec = np.divide(tp, tp + fp, out=np.zeros(len(P)), where=(tp + fp) > 0)
        rec = np.divide(tp, tp + fn, out=np.zeros(len(P)), where=(tp + fn) > 0)
        f1s.append(np.divide(2 * prec * rec, prec + rec, out=np.zeros(len(P)), where=(prec + rec) > 0))
    return np.mean(f1s, axis=0)


def bal_acc_rows(P: np.ndarray, g: np.ndarray) -> np.ndarray:
    return np.mean([((P == l) & (g == l)).sum(1) / max((g == l).sum(), 1) for l in np.unique(g)], axis=0)


def dec_acc_rows(P: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Balanced accuracy over gold Feasible / Not feasible only (a 'Cannot be decided' answer there is wrong)."""
    return np.mean([((P == l) & (g == l)).sum(1) / max((g == l).sum(), 1) for l in (CODE[F], CODE[NF])
                    if (g == l).any()], axis=0)


def best_rule(P: np.ndarray, g: np.ndarray, grid: list) -> int:
    """argmax macro-F1; ties -> the rule closest to the identity (a=1, tau=0, strict memory)."""
    s = macro_f1_rows(P, g)
    top = np.flatnonzero(s >= s.max() - 1e-12)
    return int(min(top, key=lambda i: (abs(grid[i][0] - 1) + abs(grid[i][1]), MEM_RULES.index(grid[i][2]))))


# ---------------------------------------------------------------------------
# Ranking diagnostics
# ---------------------------------------------------------------------------
def auc(pos, neg):
    """P(score_pos > score_neg) with ties = 1/2."""
    if not pos or not neg:
        return None
    pos, neg = np.array(pos), np.array(neg)
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
                 / (len(pos) * len(neg)))


def spearman(a, b):
    if len(a) < 3:
        return None
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def ranking(rows: list) -> dict:
    pt = [r for r in rows if r["type"] == "perturbed"]
    # higher "Feasible score" = smaller est/T
    pos = [-r["x"] for r in pt if r["gold"] == F and r["x"] is not None]
    neg = [-r["x"] for r in pt if r["gold"] == NF and r["nf_reason"] == "time" and r["x"] is not None]
    g = [(r["log_est"], r["log_gold"]) for r in pt if r["log_est"] is not None and r["log_gold"] is not None]
    t = [(r["log_est"], r["log_T"]) for r in pt if r["log_est"] is not None and r["log_T"] is not None]
    # budget-free: does est/T track gold/T? (raw correlations are inflated by budgets spanning 3 orders of magnitude)
    gt = [(r["log_est"] - r["log_T"], r["log_gold"] - r["log_T"]) for r in pt
          if r["log_est"] is not None and r["log_gold"] is not None and r["log_T"] is not None]
    return {"auc_F_vs_NFtime_from_est_over_T": auc(pos, neg), "n_auc": [len(pos), len(neg)],
            "spearman_est_vs_gold_time": spearman(*zip(*g)) if len(g) > 2 else None, "n_gold_time": len(g),
            "spearman_est_over_T_vs_gold_over_T": spearman(*zip(*gt)) if len(gt) > 2 else None,
            "spearman_est_vs_budget_T": spearman(*zip(*t)) if len(t) > 2 else None}


# ---------------------------------------------------------------------------
def analyse(run_dir: str, args, grid_shift, grid_rescale) -> dict:
    rows = load(run_dir)
    pt = [r for r in rows if r["type"] == "perturbed"]
    og = [r for r in rows if r["type"] == "original"]
    if not pt:
        return {"run": run_dir, "error": "no perturbed samples"}
    g = np.array([CODE[r["gold"]] for r in pt], dtype=np.int8)
    papers = sorted({r["paper_id"] for r in pt})
    pidx = defaultdict(list)
    for i, r in enumerate(pt):
        pidx[r["paper_id"]].append(i)
    oidx = defaultdict(list)
    for i, r in enumerate(og):
        oidx[r["paper_id"]].append(i)
    base_p = np.array([CODE[r["pred"]] for r in pt], dtype=np.int8)[None, :]
    base_o = np.array([CODE[r["pred"]] for r in og], dtype=np.int8)
    out = {"run": run_dir, "n_perturbed": len(pt), "n_original": len(og),
           "with_estimate": sum(r["x"] is not None for r in pt),
           "as_is": {"macro_f1": float(macro_f1_rows(base_p, g)[0]), "balanced_acc": float(bal_acc_rows(base_p, g)[0]),
                     "decidable_bal_acc": float(dec_acc_rows(base_p, g)[0]),
                     "original_acc": float(np.mean(base_o == CODE[F])) if len(og) else None},
           "ranking": ranking(rows)}
    for fam, grid in (("shift", grid_shift), ("rescale", grid_rescale)):
        P = pred_matrix(pt, grid)
        PO = pred_matrix(og, grid) if og else None
        # in-sample optimum (upper bound for this family)
        bi = best_rule(P, g, grid)
        res = {"in_sample": {"rule": dict(zip(("a", "tau", "mem"), grid[bi])),
                             "macro_f1": float(macro_f1_rows(P[bi:bi + 1], g)[0]),
                             "balanced_acc": float(bal_acc_rows(P[bi:bi + 1], g)[0]),
                             "original_acc": float(np.mean(PO[bi] == CODE[F])) if og else None}}
        rng = random.Random(args.seed)
        d_f1, d_ba, f1s, bas, o_before, o_after, taus, scales, d_dec = [], [], [], [], [], [], [], [], []
        for _ in range(args.splits):
            sh = papers[:]
            rng.shuffle(sh)
            tr_p, te_p = set(sh[: len(sh) // 2]), set(sh[len(sh) // 2:])
            tr = [i for p in tr_p for i in pidx[p]]
            te = [i for p in te_p for i in pidx[p]]
            if len(set(g[te])) < 2:
                continue
            bi = best_rule(P[:, tr], g[tr], grid)
            a, tau, _ = grid[bi]
            taus.append(tau)
            scales.append(a)
            f_new = macro_f1_rows(P[bi:bi + 1, te], g[te])[0]
            f_old = macro_f1_rows(base_p[:, te], g[te])[0]
            b_new = bal_acc_rows(P[bi:bi + 1, te], g[te])[0]
            b_old = bal_acc_rows(base_p[:, te], g[te])[0]
            f1s.append(f_new)
            bas.append(b_new)
            d_f1.append(f_new - f_old)
            d_ba.append(b_new - b_old)
            d_dec.append(dec_acc_rows(P[bi:bi + 1, te], g[te])[0] - dec_acc_rows(base_p[:, te], g[te])[0])
            ote = [i for p in te_p for i in oidx.get(p, [])]
            if ote:
                o_before.append(float(np.mean(base_o[ote] == CODE[F])))
                o_after.append(float(np.mean(PO[bi, ote] == CODE[F])))
        q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None
        res["held_out"] = {
            "splits": len(f1s),
            "macro_f1_mean": float(np.mean(f1s)) if f1s else None, "macro_f1_delta_mean": float(np.mean(d_f1)) if d_f1 else None,
            "macro_f1_delta_q": q(d_f1),
            "balanced_acc_mean": float(np.mean(bas)) if bas else None,
            "balanced_acc_delta_mean": float(np.mean(d_ba)) if d_ba else None, "balanced_acc_delta_q": q(d_ba),
            "decidable_bal_acc_delta_mean": float(np.mean(d_dec)) if d_dec else None, "decidable_bal_acc_delta_q": q(d_dec),
            "share_of_splits_improved": float(np.mean([d > 0 for d in d_f1])) if d_f1 else None,
            "original_acc_before": float(np.mean(o_before)) if o_before else None,
            "original_acc_after": float(np.mean(o_after)) if o_after else None,
            "tau_median": float(np.median(taus)) if taus else None, "tau_q": q(taus),
            "a_median": float(np.median(scales)) if scales else None,
        }
        out[fam] = res
    return out


def fmt(x, spec):
    return "--" if x is None else format(x, spec)


def pct(x):
    return "--" if x is None else f"{100 * x:.1f}"


def pp(x):
    return "--" if x is None else f"{100 * x:+.1f}"


def report(results: list, args) -> str:
    L = ["# D1 - Recalibration of the models' own estimates", "",
         f"Held-out = rule fitted on a random half of the papers, scored on the other half ({args.splits} splits). "
         "In-sample = fitted and scored on all papers (upper bound). Deltas are percentage points vs the model's "
         "own verdicts on the same samples. Originals are never used for fitting.", "",
         "## Verdicts (perturbed samples)", "",
         "| run | n | with est. | macro-F1 as is | shift: held-out | shift: delta [95%] | rescale: held-out | "
         "rescale: delta [95%] | rescale in-sample | improved splits | F/NF bal. acc. as is | F/NF delta (rescale) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if "error" in r:
            L.append(f"| {r['run']} | {r['error']} |")
            continue
        s, c = r["shift"]["held_out"], r["rescale"]["held_out"]
        qs = lambda h: "--" if not h["macro_f1_delta_q"] else f"{pp(h['macro_f1_delta_mean'])} [{pp(h['macro_f1_delta_q'][0])}, {pp(h['macro_f1_delta_q'][1])}]"
        L.append(f"| {os.path.basename(r['run'].rstrip('/'))} | {r['n_perturbed']} | {r['with_estimate']} | "
                 f"{pct(r['as_is']['macro_f1'])} | {pct(s['macro_f1_mean'])} | {qs(s)} | {pct(c['macro_f1_mean'])} | "
                 f"{qs(c)} | {pct(r['rescale']['in_sample']['macro_f1'])} | {pct(c['share_of_splits_improved'])}% | "
                 f"{pct(r['as_is']['decidable_bal_acc'])} | {pp(c['decidable_bal_acc_delta_mean'])} |")
    L += ["", "## Fitted rules and original samples", "",
          "| run | shift: median tau (est/T threshold) | rescale: median a | rescale: median tau | "
          "originals acc. as is | originals acc. after (rescale, held-out) |", "|---|---|---|---|---|---|"]
    for r in results:
        if "error" in r:
            continue
        s, c = r["shift"]["held_out"], r["rescale"]["held_out"]
        thr = "--" if s["tau_median"] is None else f"{s['tau_median']:+.2f} (est <= {10 ** s['tau_median']:.2f}xT)"
        L.append(f"| {os.path.basename(r['run'].rstrip('/'))} | {thr} | "
                 f"{fmt(c['a_median'], '.2f')} | "
                 f"{fmt(c['tau_median'], '+.2f')} | "
                 f"{pct(c['original_acc_before'])} | {pct(c['original_acc_after'])} |")
    L += ["", "## Ranking (what no decision rule can change)", "",
          "| run | AUC: est/T separates gold F from time-limited NF | Spearman(est, gold time) | "
          "Spearman(est/T, gold/T) | Spearman(est, budget T) | n with gold time |", "|---|---|---|---|---|---|"]
    for r in results:
        if "error" in r:
            continue
        k = r["ranking"]
        f = lambda v: "--" if v is None else f"{v:.2f}"
        L.append(f"| {os.path.basename(r['run'].rstrip('/'))} | {f(k['auc_F_vs_NFtime_from_est_over_T'])} | "
                 f"{f(k['spearman_est_vs_gold_time'])} | {f(k['spearman_est_over_T_vs_gold_over_T'])} | "
                 f"{f(k['spearman_est_vs_budget_T'])} | {k['n_gold_time']} |")
    L += ["", "Reading: tau > 0 means the model should accept budgets its own estimate exceeds (pessimism); "
          "a < 1 means its estimates move too much with something other than the budget-free workload. "
          "A large held-out gain = calibration problem (harness / post-hoc rule). A small gain with low AUC and low "
          "Spearman(est/T, gold/T) = the estimates themselves are wrong. 'F/NF' columns ignore the Cannot-be-decided "
          "class, which recalibration cannot fix."]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="E1: cross-fitted recalibration of model time/memory estimates.")
    ap.add_argument("--run_dirs", nargs="+",
                    default=[os.path.join(HOME, "runs", d) for d in DEFAULT_RUNS
                             if os.path.isdir(os.path.join(HOME, "runs", d))])
    ap.add_argument("--splits", type=int, default=200, help="random half/half paper splits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau-range", type=float, default=1.5, help="search tau in [-r, r] (log10 units)")
    ap.add_argument("--tau-step", type=float, default=0.02)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "experiments", "d1_recalibration"))
    args = ap.parse_args()
    args.run_dirs = expand_run_dirs(args.run_dirs)

    taus = np.round(np.arange(-args.tau_range, args.tau_range + 1e-9, args.tau_step), 4).tolist()
    grid_shift = rule_grid(taus, [1.0])
    grid_rescale = rule_grid(taus[::2], np.round(np.arange(0.3, 1.71, 0.1), 2).tolist())
    results = []
    for d in args.run_dirs:
        print(f"... {d}")
        results.append(analyse(d, args, grid_shift, grid_rescale))
    text = report(results, args)
    print("\n" + text)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=1)
    with open(os.path.join(args.out_dir, "report.md"), "w") as f:
        f.write(text + "\n")
    print(f"\n-> {args.out_dir}/ (report.md, metrics.json)")


if __name__ == "__main__":
    main()