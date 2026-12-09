#!/usr/bin/env python3
"""
decompose.py -- split the errors of a full benchmark run using an oracle run on the SAME samples:
    oracle_model.py --oracle anchor     authors' reported compute given: gain = reading the workload + estimating
                                        compute from scratch; residual = scaling the reference + deciding
    oracle_model.py --oracle workload   gold workload given: gain = extraction; residual = estimation + decision
    analytic_baseline.py --oracle       the rule-based estimator with the gold workload

Per answer (any run), from the model's OWN estimate (Estimated time range, Peak memory per GPU) and the budget:
    implied verdicts    memory > GPU memory                     -> {Not feasible}
                        time range entirely above the deadline  -> {Not feasible}
                        time range entirely within it           -> {Feasible}
                        range straddles the deadline            -> {Feasible, Not feasible, Cannot be decided}
    a wrong answer is
        decision     the verdict is not among the implied verdicts (it contradicts the model's own numbers)
        estimation   the verdict follows from the numbers, but the gold label does not (numbers on the wrong side)
        straddle     verdict and gold label both follow from the numbers: the estimate spans the deadline and the
                     model picked the wrong one (handling of uncertainty / ambiguity)
        no_estimate  no time / memory estimate could be parsed (not attributable)
        unparsed     no verdict
Across the pair (matched instance_ids):
    extraction   = accuracy(oracle) - accuracy(full)   (net; also the fixed / broken counts behind it), with a 95%
                   bootstrap CI over papers
    residual errors of the oracle run = estimation + decision + straddle + no_estimate + unparsed
Time estimates: median factor off the gold interval (full vs oracle), on the samples where both parsed.

Usage
    python decompose.py --pair runs/gpt56-sol runs/gpt56-sol-oracle
    python decompose.py --pair runs/gpt56-sol runs/gpt56-sol-oracle --pair runs/analytic runs/analytic-oracle
    python decompose.py ... --out runs/decompose        (default: <first oracle run>/decompose)
Writes report.md, metrics.json, per_sample.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval as E                                                       # noqa: E402  (loading + strict parser)
import perturb as P                                                    # noqa: E402

F, NF, U, UNP = E.F, E.NF, E.U, E.UNPARSED
CATS = ("estimation", "decision", "straddle", "no_estimate", "unparsed")


def gpu_mem(gpu: str) -> float:
    return P.GPU[gpu][P.MEM] if gpu in P.GPU else min(P.GPU[v][P.MEM] for v in P.variants(gpu))


def gold_interval(r: dict) -> tuple:
    if r.get("gold_time_best_h") is not None:
        return r["gold_time_best_h"], r.get("gold_time_worst_h")
    iv = r.get("intervals") or []
    los = [i["t_best_h"] for i in iv if i.get("t_best_h") is not None]
    his = [i.get("t_worst_h") for i in iv]
    return (min(los) if los else None,
            None if not his or any(h is None for h in his) else max(his))


def analyse(r: dict) -> dict:
    """One answer -> parsed verdict, own estimate, implied verdicts, error category."""
    text = r.get("response") or ""
    b = r["budget"]
    pred = E.parse_verdict(text)[0]
    est = E.parse_estimate(text, b["n"])
    lo, hi = est if est else (None, None)
    mem = r.get("est_peak_memory_gb_per_gpu")
    avail = gpu_mem(b["gpu"])
    H = b["hours"]
    if mem is not None and mem > avail:
        implied = {NF}
    elif lo is None:
        implied = None
    elif lo > H:
        implied = {NF}
    elif hi <= H:
        implied = {F}
    else:
        implied = {F, NF, U}
    gold = r["gold_label"]
    correct = pred == gold
    if correct:
        cat = None
    elif pred == UNP:
        cat = "unparsed"
    elif implied is None:
        cat = "no_estimate"
    elif pred not in implied:
        cat = "decision"
    elif gold not in implied:
        cat = "estimation"
    else:
        cat = "straddle"
    glo, ghi = gold_interval(r)
    factor = None
    if lo is not None and glo:
        mid = math.sqrt(lo * hi) if lo > 0 and hi > 0 else None
        if mid:
            if mid < glo:
                factor = mid / glo
            elif ghi is not None and mid > ghi:
                factor = mid / ghi
            else:
                factor = 1.0
    return {"pred": pred, "correct": correct, "cat": cat, "est_lo": lo, "est_hi": hi, "mem": mem, "avail": avail,
            "implied": "".join(sorted(E.SHORT[x] for x in implied)) if implied else None,
            "consistent": None if implied is None or pred == UNP else pred in implied,
            "factor_off": factor}


def load(run_dir: str) -> dict:
    rows, info = E.load_run(run_dir, True)
    if info.get("missing"):
        print(f"  {run_dir}: {info['missing']} annotated samples without an answer (left out of the pair)")
    return {r["instance_id"]: r for r in rows}


def category_of(r: dict) -> str:
    ids = r.get("perturbation_ids") or []
    types = [t for t in (r.get("perturbation_types") or []) if t and not t.startswith("gpu_")]
    if any(i.startswith(("a_", "g_run_conflict", "v_")) for i in ids):
        return "ambiguity"
    return types[0] if types else "budget only"


def boot_gain(papers: dict, n: int = 2000, seed: int = 0) -> tuple:
    """95% CI of accuracy(oracle) - accuracy(full), resampling papers."""
    keys = list(papers)
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        tot = cf = co = 0
        for k in (rng.choice(keys) for _ in keys):
            for a, b in papers[k]:
                tot += 1
                cf += a
                co += b
        vals.append((co - cf) / tot if tot else 0.0)
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def pct(x, n):
    return f"{100 * x / n:.1f}%" if n else "-"


def md(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def decompose_pair(full_dir: str, oracle_dir: str) -> tuple:
    full, orc = load(full_dir), load(oracle_dir)
    ids = [i for i in orc if i in full]
    if not ids:
        sys.exit(f"no common instance_ids between {full_dir} and {oracle_dir}")
    per, papers = [], defaultdict(list)
    for i in ids:
        a, b = analyse(full[i]), analyse(orc[i])
        o = orc[i]
        rec = {"instance_id": i, "paper_id": o["paper_id"], "gold": o["gold_label"],
               "category": category_of(o), "decided_by": o.get("decided_by"),
               "oracle_complete": o.get("oracle_complete"),
               **{f"full_{k}": v for k, v in a.items()}, **{f"oracle_{k}": v for k, v in b.items()}}
        rec["transition"] = {(True, True): "both right", (False, True): "fixed by gold workload",
                             (True, False): "broken by gold workload", (False, False): "both wrong"}[
            (a["correct"], b["correct"])]
        per.append(rec)
        papers[o["paper_id"]].append((a["correct"], b["correct"]))
    n = len(per)

    def block(rows, name):
        m = len(rows)
        acc_f = sum(r["full_correct"] for r in rows)
        acc_o = sum(r["oracle_correct"] for r in rows)
        tr = Counter(r["transition"] for r in rows)
        cf = Counter(r["full_cat"] for r in rows if r["full_cat"])
        co = Counter(r["oracle_cat"] for r in rows if r["oracle_cat"])
        return {"group": name, "n": m, "acc_full": acc_f / m if m else None, "acc_oracle": acc_o / m if m else None,
                "extraction_net": (acc_o - acc_f) / m if m else None, "transitions": dict(tr),
                "full_errors": dict(cf), "oracle_errors": dict(co)}

    groups = {"all": block(per, "all")}
    for key in ("gold", "category", "decided_by", "oracle_complete"):
        for v in sorted({str(r[key]) for r in per}):
            groups[f"{key}={v}"] = block([r for r in per if str(r[key]) == v], f"{key}={v}")
    lo, hi = boot_gain(papers)
    groups["all"]["extraction_net_ci95"] = [lo, hi]
    both = [r for r in per if r["full_factor_off"] and r["oracle_factor_off"]]

    def med_abs(xs):
        return 10 ** statistics.median(abs(math.log10(x)) for x in xs) if xs else None
    time_stats = {"n_both_parsed": len(both),
                  "median_factor_off_full": med_abs([r["full_factor_off"] for r in both]),
                  "median_factor_off_oracle": med_abs([r["oracle_factor_off"] for r in both]),
                  "within_gold_full": sum(r["full_factor_off"] == 1.0 for r in both),
                  "within_gold_oracle": sum(r["oracle_factor_off"] == 1.0 for r in both),
                  "consistent_full": sum(bool(r["full_consistent"]) for r in per),
                  "consistent_oracle": sum(bool(r["oracle_consistent"]) for r in per),
                  "checkable_full": sum(r["full_consistent"] is not None for r in per),
                  "checkable_oracle": sum(r["oracle_consistent"] is not None for r in per)}
    return {"full": full_dir, "oracle": oracle_dir, "n": n, "groups": groups, "time": time_stats}, per


def report(res: dict) -> str:
    g = res["groups"]["all"]
    n = res["n"]
    L = [f"## {os.path.basename(res['full'].rstrip('/'))}  vs  {os.path.basename(res['oracle'].rstrip('/'))}  "
         f"({n} matched samples)", ""]
    lo, hi = g["extraction_net_ci95"]
    L.append(f"Accuracy full {g['acc_full']:.3f} -> oracle {g['acc_oracle']:.3f}: the oracle information accounts for "
             f"{100 * g['extraction_net']:+.1f} points (95% CI over papers {100 * lo:+.1f} to {100 * hi:+.1f}).")
    tr = g["transitions"]
    L.append("Transitions: " + ", ".join(f"{k} {tr.get(k, 0)}" for k in
                                         ("both right", "fixed by gold workload", "broken by gold workload",
                                          "both wrong")) + ".")
    L += ["", "Error budget (share of all samples):", ""]
    rows = [["oracle information (net)", pct(g["extraction_net"] * n, n), "-"]]
    for c in CATS:
        rows.append([c, pct(g["full_errors"].get(c, 0), n), pct(g["oracle_errors"].get(c, 0), n)])
    rows.append(["total error", pct(n - g["acc_full"] * n, n), pct(n - g["acc_oracle"] * n, n)])
    L.append(md(["", "full run", "oracle run"], rows))
    t = res["time"]
    L += ["", f"Time estimates (both parsed: {t['n_both_parsed']}): median factor off the gold interval "
              f"full {t['median_factor_off_full'] or float('nan'):.2f}x, oracle "
              f"{t['median_factor_off_oracle'] or float('nan'):.2f}x; inside the gold interval "
              f"{t['within_gold_full']} vs {t['within_gold_oracle']}.",
          f"Verdict consistent with own estimate: full {t['consistent_full']}/{t['checkable_full']}, oracle "
          f"{t['consistent_oracle']}/{t['checkable_oracle']}.", "", "By group:", ""]
    rows = []
    for k, v in res["groups"].items():
        if k == "all":
            continue
        oe = v["oracle_errors"]
        rows.append([k, v["n"], f"{v['acc_full']:.3f}", f"{v['acc_oracle']:.3f}", f"{100 * v['extraction_net']:+.1f}",
                     oe.get("estimation", 0), oe.get("decision", 0), oe.get("straddle", 0),
                     oe.get("no_estimate", 0) + oe.get("unparsed", 0)])
    L.append(md(["group", "n", "acc full", "acc oracle", "oracle gain pts", "oracle: estimation", "decision",
                 "straddle", "other"], rows))
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="Extraction / estimation / decision error decomposition.")
    ap.add_argument("--pair", nargs=2, action="append", required=True, metavar=("FULL_RUN", "ORACLE_RUN"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(args.pair[0][1], "decompose")
    os.makedirs(out, exist_ok=True)
    results, texts, all_rows = [], [], []
    for full_dir, oracle_dir in args.pair:
        res, per = decompose_pair(full_dir, oracle_dir)
        results.append(res)
        texts.append(report(res))
        all_rows += [{"full_run": full_dir, "oracle_run": oracle_dir, **r} for r in per]
    text = "# Error decomposition (oracle information / estimation / decision)\n\n" + "\n\n".join(texts) + "\n"
    print(text)
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    with open(os.path.join(out, "per_sample.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        wr.writeheader()
        wr.writerows(all_rows)
    print(f"-> {out}/report.md, metrics.json, per_sample.csv")


if __name__ == "__main__":
    main()