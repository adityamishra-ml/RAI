#!/usr/bin/env python3
"""
exp_d5_process_vs_outcome.py -- D5: is a correct VERDICT a reliable signal of correct REASONING?

No API calls. Reads the existing model.py runs and scores every answer factor by factor with eval_reasons.py's
parsers, then asks, per margin band:

    P(reasoning sound | verdict correct)     -- how often an outcome (verdict-only) reward pays for sound reasoning
    P(verdict correct | reasoning unsound)   -- "lucky" correct verdicts an outcome reward would reinforce

"Sound reasoning" = every factor that the gold derivation lets us score is right:
    time      the estimate's geometric midpoint is within --time-tol x of the gold reference time
              (only samples with ONE gold time interval, as in eval_reasons.py; others: time not scored)
    workload  the run count the answer states (none stated = 1) matches the gold workload multiplier
    memory    gold proven_ok -> the answer says it fits; gold below_floor -> the answer flags memory
              (answers that state no memory number and no memory words are not scored on memory)
A sample counts in the "sound" statistics only if its time factor is scored (--require-time, default on).

Plus a SHORTCUT PROBE (independent of the model): a multinomial logistic regression, cross-validated by paper,
that predicts the gold label from instance features WITHOUT reading the methodology:
    deadline  the wall-clock limit alone (log hours and its square)
    visible   what the prompt's budget line shows: log hours, log GPU count, GPU memory, budget GPU type
    design    + benchmark-design features a policy could learn to recognise from the text: GPU direction,
              number and families of text perturbations, text source
If the probe is far above chance, an outcome reward can be gamed by learning the benchmark's construction.

Reading
  * P(sound | correct) high (> ~0.8) in every band and probe near chance -> outcome RL is a safe reward.
  * P(sound | correct) low, especially on wide margins (verdict right with estimates off by >2x), or a strong
    probe -> use process rewards on the intermediate factors (your gold derivation provides them) and pair rewards.

Usage (from home/)
    python exp_d5_process_vs_outcome.py
    python exp_d5_process_vs_outcome.py --run_dirs runs/gpt56-sol runs/claude-opus-5-5 --time-tol 3
Writes experiments/d5_process_vs_outcome/{report.md, metrics.json, per_sample_<run>.csv}
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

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
import eval as E                      # noqa: E402
import eval_reasons as R              # noqa: E402

F, NF, U = E.F, E.NF, E.U
DEFAULT_RUNS = ["gpt54", "gpt54-agentic", "gpt56-sol", "gpt56-sol-agentic", "claude-opus-5-5",
                "claude-opus-5-5-agentic", "gpt56-sol-oracle-anchor"]
BANDS = ["knife_edge", "tight", "medium", "wide", "memory"]
WORKLOAD_IDS = ("g_seeds", "g_grid", "g_cv")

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
def factor_rows(run_dir: str, tol: float) -> list:
    raw, _ = E.load_run(run_dir, True)
    out = []
    lt = math.log10(tol)
    for r in raw:
        e, f = E.enrich(r), R.enrich(r)
        t_ok = None if f["time_log10_signed"] is None else abs(f["time_log10_signed"]) <= lt
        w_ok = f["wl_match_implicit1"] if f["gold_workload"] else None
        gm, mc = f["gold_memory"], f["memory_claim"]
        if gm == "proven_ok" and mc != "not stated":
            m_ok = mc == "fits"
        elif gm == "below_floor":
            m_ok = mc in ("exceeds", "may exceed")
        else:
            m_ok = None
        scored = [x for x in (t_ok, w_ok, m_ok) if x is not None]
        out.append({
            "instance_id": e["instance_id"], "paper_id": e["paper_id"], "type": e["type"],
            "band": r.get("margin_band") or ("knife_edge" if e["type"] == "original" else None),
            "margin_bucket": e["margin_bucket"], "gold": e["gold"], "pred": e["pred"], "correct": e["correct"],
            "time_ok": t_ok, "time_log10_signed": f["time_log10_signed"], "workload_ok": w_ok, "memory_ok": m_ok,
            "sound": all(scored) if scored else None, "time_scored": t_ok is not None,
            "workload_perturbed": any(p in WORKLOAD_IDS for p in (r.get("perturbation_ids") or [])),
            "perturbation_ids": "|".join(r.get("perturbation_ids") or []),
        })
    return out


def cond(rows, num, den):
    d = [r for r in rows if den(r)]
    n = [r for r in d if num(r)]
    return (len(n) / len(d) if d else None), len(d)


def boot_ci(rows, num, den, reps=1000, seed=0):
    by = defaultdict(list)
    for r in rows:
        by[r["paper_id"]].append(r)
    papers, rng, vals = list(by), random.Random(seed), []
    if len(papers) < 2:
        return None
    for _ in range(reps):
        s = [r for p in (rng.choice(papers) for _ in papers) for r in by[p]]
        v, _ = cond(s, num, den)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    vals.sort()
    return [vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))]]


def block(rows, args) -> dict:
    base = [r for r in rows if r["time_scored"]] if args.require_time else [r for r in rows if r["sound"] is not None]
    c = lambda r: r["correct"]
    s = lambda r: bool(r["sound"])
    out = {"n": len(rows), "n_scored": len(base), "accuracy": cond(rows, c, lambda r: True)[0]}
    out["p_sound_given_correct"], out["n_correct"] = cond(base, s, c)
    out["p_sound_given_wrong"], out["n_wrong"] = cond(base, s, lambda r: not r["correct"])
    out["p_correct_given_unsound"], out["n_unsound"] = cond(base, c, lambda r: not r["sound"])
    out["p_correct_given_sound"], out["n_sound"] = cond(base, c, s)
    out["p_time_ok_given_correct"], _ = cond(base, lambda r: r["time_ok"], c)
    out["p_workload_ok_given_correct"], _ = cond([r for r in base if r["workload_ok"] is not None],
                                                 lambda r: r["workload_ok"], c)
    out["p_memory_ok_given_correct"], _ = cond([r for r in base if r["memory_ok"] is not None],
                                               lambda r: r["memory_ok"], c)
    lucky = [r for r in base if r["correct"] and not r["sound"]]
    out["lucky_share_of_correct"] = len(lucky) / max(out["n_correct"], 1) if out["n_correct"] else None
    # phi correlation between verdict reward and soundness
    if base:
        a = np.array([r["correct"] for r in base], float)
        b = np.array([bool(r["sound"]) for r in base], float)
        out["phi_correct_vs_sound"] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None
    if args.bootstrap and base:
        out["p_sound_given_correct_ci"] = boot_ci(base, s, c, args.bootstrap)
    return out


def analyse(run_dir: str, args) -> tuple:
    rows = factor_rows(run_dir, args.time_tol)
    res = {"run": run_dir, "overall": block(rows, args),
           "perturbed": block([r for r in rows if r["type"] == "perturbed"], args), "by_band": {},
           "by_margin_bucket": {}}
    for b in BANDS:
        rs = [r for r in rows if r["band"] == b]
        if rs:
            res["by_band"][b] = block(rs, args)
    for b in sorted({r["margin_bucket"] for r in rows if r["margin_bucket"]}):
        res["by_margin_bucket"][b] = block([r for r in rows if r["margin_bucket"] == b], args)
    wp = [r for r in rows if r["workload_perturbed"]]
    if wp:
        res["workload_perturbed"] = {
            "n": len(wp), "accuracy": cond(wp, lambda r: r["correct"], lambda r: True)[0],
            "p_workload_ok_given_correct": cond(wp, lambda r: r["workload_ok"], lambda r: r["correct"])[0],
            "n_correct": sum(r["correct"] for r in wp)}
    return res, rows


# ---------------------------------------------------------------------------
# Shortcut probe
# ---------------------------------------------------------------------------
def probe_features(ann: list, design: bool, deadline_only: bool = False):
    gpus = sorted({(a.get("budget") or {}).get("gpu") for a in ann})
    fams = sorted({t for a in ann for t in (a.get("perturbation_types") or []) if t and not t.startswith("gpu_")})
    dirs = sorted({a.get("gpu_direction") for a in ann})
    srcs = sorted({a.get("text_source") for a in ann})
    X = []
    for a in ann:
        b = a.get("budget") or {}
        mem = None
        try:
            import perturb as P
            mem = P.GPU.get(b.get("gpu"), {})[P.MEM] if b.get("gpu") in P.GPU else None
        except Exception:
            pass
        lh = math.log10(b.get("hours") or 1)
        if deadline_only:
            X.append([lh, lh ** 2])
            continue
        row = [lh, math.log2(b.get("n") or 1), (mem or 0) / 80.0]
        row += [float(b.get("gpu") == g) for g in gpus]
        if design:
            types = set(a.get("perturbation_types") or [])
            row += [float(a.get("gpu_direction") == d) for d in dirs]
            row += [float(len(a.get("perturbation_ids") or []))]      # pair_role is NOT used: it encodes the label
            row += [float(t in types) for t in fams]
            row += [float(a.get("text_source") == s) for s in srcs]
        X.append(row)
    return np.array(X, float)


def softmax_lr(X, y, k, l2=1.0, iters=600, lr=0.3, w=None):
    """Multinomial logistic regression (full-batch gradient descent, class-weighted)."""
    n, d = X.shape
    W = np.zeros((d + 1, k))
    Xb = np.hstack([X, np.ones((n, 1))])
    Y = np.eye(k)[y]
    sw = np.ones(n) if w is None else w
    for _ in range(iters):
        Z = Xb @ W
        Z -= Z.max(1, keepdims=True)
        Pm = np.exp(Z)
        Pm /= Pm.sum(1, keepdims=True)
        G = Xb.T @ ((Pm - Y) * sw[:, None]) / sw.sum() + l2 * np.vstack([W[:-1], np.zeros((1, k))]) / n
        W -= lr * G
    return W


def macro_f1(y, p, labels):
    f = []
    for l in labels:
        tp = np.sum((p == l) & (y == l))
        fp = np.sum((p == l) & (y != l))
        fn = np.sum((p != l) & (y == l))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(f))


def shortcut_probe(ann_path: str, folds: int, seed: int) -> dict:
    ann = [a for a in E.read_jsonl(ann_path) if a.get("type") == "perturbed"]
    if not ann:
        return {"error": f"no perturbed annotations in {ann_path}"}
    labs = [F, NF, U]
    y = np.array([labs.index(a["gold_label"]) for a in ann])
    papers = sorted({a["paper_id"] for a in ann})
    rng = random.Random(seed)
    rng.shuffle(papers)
    fold_of = {p: i % folds for i, p in enumerate(papers)}
    fid = np.array([fold_of[a["paper_id"]] for a in ann])
    out = {"n": len(ann), "annotations": ann_path, "gold_counts": dict(Counter(a["gold_label"] for a in ann))}
    for name, design, dl in (("deadline_only", False, True), ("visible_budget_only", False, False),
                             ("budget_plus_design_features", True, False)):
        X = probe_features(ann, design, dl)
        pred = np.zeros_like(y)
        for k in range(folds):
            tr, te = fid != k, fid == k
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
            cw = {c: len(y[tr]) / (3 * max((y[tr] == c).sum(), 1)) for c in range(3)}
            W = softmax_lr((X[tr] - mu) / sd, y[tr], 3, w=np.array([cw[c] for c in y[tr]]))
            Xt = np.hstack([(X[te] - mu) / sd, np.ones((te.sum(), 1))])
            pred[te] = np.argmax(Xt @ W, 1)
        out[name] = {"macro_f1": macro_f1(y, pred, range(3)),
                     "balanced_acc": float(np.mean([np.mean(pred[y == c] == c) for c in range(3) if (y == c).any()])),
                     "n_features": X.shape[1]}
    # chance reference: prior-matched random
    pri = np.bincount(y, minlength=3) / len(y)
    out["prior_matched_random_macro_f1_expected"] = float(np.mean(pri))   # E[F1_c] = prior_c for random-by-prior
    return out


# ---------------------------------------------------------------------------
def fmt(x, spec):
    return "--" if x is None else format(x, spec)


def pct(x):
    return "--" if x is None else f"{100 * x:.1f}"


def report(results, probe, args) -> str:
    L = ["# D5 - Is a correct verdict a reliable signal of correct reasoning?", "",
         f"Sound = time within {args.time_tol:g}x of gold AND run count matches AND memory claim right (where scorable). "
         f"Statistics use samples whose time factor is scorable"
         f"{'' if args.require_time else ' (or any factor scorable)'}. "
         "'Lucky' = correct verdict with unsound reasoning: what a verdict-only reward would reinforce.", ""]
    L += ["## Overall (perturbed + original samples)", "",
          "| run | scored n | acc. | P(sound given correct) [95%] | lucky share of correct | P(correct given unsound) | "
          "P(sound given wrong) | phi(correct, sound) |", "|---|---|---|---|---|---|---|---|"]
    for r in results:
        o = r["overall"]
        ci = o.get("p_sound_given_correct_ci")
        L.append(f"| {os.path.basename(r['run'].rstrip('/'))} | {o['n_scored']} | {pct(o['accuracy'])} | "
                 f"{pct(o['p_sound_given_correct'])}" + (f" [{pct(ci[0])}, {pct(ci[1])}]" if ci else "") +
                 f" | {pct(o['lucky_share_of_correct'])} | {pct(o['p_correct_given_unsound'])} | "
                 f"{pct(o['p_sound_given_wrong'])} | {fmt(o.get('phi_correct_vs_sound'), '.2f')} |")
    L += ["", "## P(sound given correct) by margin band (n correct in brackets)", "",
          "| run | " + " | ".join(BANDS) + " |", "|---|" + "---|" * len(BANDS)]
    for r in results:
        cells = []
        for b in BANDS:
            x = r["by_band"].get(b)
            cells.append("--" if not x or x["p_sound_given_correct"] is None
                         else f"{pct(x['p_sound_given_correct'])} ({x['n_correct']})")
        L.append(f"| {os.path.basename(r['run'].rstrip('/'))} | " + " | ".join(cells) + " |")
    L += ["", "## Which factor fails on correct verdicts (perturbed samples)", "",
          "| run | P(time ok given correct) | P(run count ok given correct) | P(memory ok given correct) | "
          "workload-perturbed: acc. | workload-perturbed: P(run count ok given correct) |", "|---|---|---|---|---|---|"]
    for r in results:
        p, w = r["perturbed"], r.get("workload_perturbed") or {}
        L.append(f"| {os.path.basename(r['run'].rstrip('/'))} | {pct(p['p_time_ok_given_correct'])} | "
                 f"{pct(p['p_workload_ok_given_correct'])} | {pct(p['p_memory_ok_given_correct'])} | "
                 f"{pct(w.get('accuracy'))} | {pct(w.get('p_workload_ok_given_correct'))} |")
    L += ["", "## Shortcut probe (gold label from instance features, no methodology; CV by paper)", ""]
    if "error" in probe:
        L.append(probe["error"])
    else:
        L += [f"n = {probe['n']} perturbed samples ({probe['gold_counts']}); prior-matched random expects "
              f"macro-F1 {pct(probe['prior_matched_random_macro_f1_expected'])}.", "",
              "| features | macro-F1 | balanced acc. | n features |", "|---|---|---|---|"]
        for k in ("deadline_only", "visible_budget_only", "budget_plus_design_features"):
            x = probe[k]
            L.append(f"| {k} | {pct(x['macro_f1'])} | {pct(x['balanced_acc'])} | {x['n_features']} |")
    L += ["", "Reading: if P(sound given correct) is high in every band and the probe is near chance, a verdict-only "
          "(outcome) reward is safe. If it is low (especially on wide margins) or the probe is strong, add process "
          "rewards on time / run count / memory and pair-level rewards on twins."]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="D5: verdict correctness vs factor-level soundness, plus shortcut probe.")
    ap.add_argument("--run_dirs", nargs="+",
                    default=[os.path.join(HOME, "runs", d) for d in DEFAULT_RUNS
                             if os.path.isdir(os.path.join(HOME, "runs", d))])
    ap.add_argument("--time-tol", type=float, default=2.0, help="time estimate counts as right within this factor")
    ap.add_argument("--require-time", action=argparse.BooleanOptionalAction, default=True,
                    help="only samples whose time factor is scorable enter the 'sound' statistics")
    ap.add_argument("--bootstrap", type=int, default=1000, help="paper-bootstrap reps for CIs (0 = off)")
    ap.add_argument("--probe-annotations", default=os.path.join(HOME, "runs", "gpt56-sol", "annotations.jsonl"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "experiments", "d5_process_vs_outcome"))
    args = ap.parse_args()
    args.run_dirs = expand_run_dirs(args.run_dirs)

    os.makedirs(args.out_dir, exist_ok=True)
    results = []
    for d in args.run_dirs:
        print(f"... {d}")
        res, rows = analyse(d, args)
        results.append(res)
        name = os.path.basename(d.rstrip("/"))
        with open(os.path.join(args.out_dir, f"per_sample_{name}.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    probe = shortcut_probe(args.probe_annotations, args.folds, args.seed)
    text = report(results, probe, args)
    print("\n" + text)
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump({"runs": results, "shortcut_probe": probe, "settings": vars(args)}, f, indent=1)
    with open(os.path.join(args.out_dir, "report.md"), "w") as f:
        f.write(text + "\n")
    print(f"\n-> {args.out_dir}/ (report.md, metrics.json, per_sample_<run>.csv)")


if __name__ == "__main__":
    main()