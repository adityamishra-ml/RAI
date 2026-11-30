#!/usr/bin/env python3
"""
review_gt.py -- go through the compute.json files that need a human decision, one paper at a time.

    python review_gt.py /path/to/dataset-tex                    # all papers with status review / no_time
    python review_gt.py /path/to/dataset-tex --only 2510.12586  # one paper
    python review_gt.py /path/to/dataset-tex --gt combined.json # also rewrite the combined json at the end

For each paper you see the review reasons, the current runs and every time mention the LLM found (with its
quote). Commands (type one, press Enter):
    a          accept the current runs                                  -> status "reviewed"
    1,3        use time mentions 1 and 3 as the runs (verified ones)    -> status "reviewed"
    m          add a run by hand (GPU, count, time), then accept
    g          flip gpu_bound (true <-> false)
    t          type a new target sentence (no GPU / time in it!)
    x          drop the paper from the eval                             -> status "excluded"
    s          skip (leave it for later)        q   quit (everything decided so far is saved)
Decisions are written to compute.json immediately and are never overwritten by create_gt_llm.py.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perturb import canon_gpu                                   # noqa: E402

TODO = ("review", "no_time")


def fmt(r):
    if not r:
        return "-"
    t = f"{r['hours']:g} h" if r.get("hours") is not None else f"{r['gpu_hours']:g} GPU-h"
    n = f"{r['n']}x " if r.get("n") else "?x "
    b = {"upper": " (upper bound)", "lower": " (lower bound)"}.get(r.get("bound"), "")
    return f"{t} on {n}{r['gpu']}{b}" + (" [count assumed]" if r.get("n_assumed") else "")


def show(e):
    print("\n" + "=" * 100)
    print(f"{e['paper_id']}  {e.get('title', '')[:80]}")
    src = e.get("source", {})
    print(f"CSV:  gpu={src.get('gpu')!r}  num_gpus={src.get('num_gpus')!r}\n      time={src.get('training_time')!r}")
    print("WHY REVIEW:")
    for r in e.get("review_reasons", []):
        print(f"  - {r}")
    print(f"NOW:  runs = {'; '.join(fmt(r) for r in e.get('runs', [])) or 'none'}"
          f" | lower_runs = {'; '.join(fmt(r) for r in e.get('lower_runs', [])) or 'none'}")
    print(f"      gpu_bound = {e.get('gpu_bound', True)} | replicated = {e.get('replicated', 'unset')}")
    print(f"      target = {e.get('target', '(default)')}")
    cands = e.get("candidates", [])
    if cands:
        print("TIME MENTIONS FOUND:")
    for i, c in enumerate(cands, 1):
        run = fmt(c.get("run")) if c.get("run") else "NOT VERIFIED (" + ", ".join(
            k for k, v in (c.get("checks") or {}).items() if not v) + ")"
        print(f"  [{i}] {c.get('scope')}/{c.get('relation')}/{c.get('evidence')}  -> {run}")
        print(f"      what:  {c.get('describes', '')[:90]}")
        print(f"      quote: {(c.get('text') or '')[:150]!r}")
        q = c.get("quotes", {})
        if q.get("gpu") and q.get("gpu") != c.get("text"):
            print(f"      gpu quote: {q['gpu'][:120]!r}")


def ask_run():
    try:
        gpu = canon_gpu(input("  GPU (e.g. A100 80GB, H100, RTX 4090): ").strip())
    except ValueError as err:
        print(f"  {err}")
        return None
    n = input("  GPU count (empty = unknown): ").strip()
    val = input("  time value (number): ").strip()
    unit = input("  unit: h = wall-clock hours, d = days, gh = GPU-hours: ").strip().lower()
    bound = input("  bound: [a]pprox / [u]pper ('under X') / [l]ower ('over X') [a]: ").strip().lower() or "a"
    try:
        v = float(val) * (24 if unit == "d" else 1)
        n = int(n) if n else None
    except ValueError:
        print("  not a number")
        return None
    run = {"gpu": gpu, "n": n, "bound": {"u": "upper", "l": "lower"}.get(bound[0], "approx")}
    if unit == "gh":
        run.update(gpu_hours=v, n=n or 1)
        if not n:
            run["n_assumed"] = True
    else:
        run["hours"] = v
    run["manual"] = True
    return run


def decide(e, status, how):
    e["status"] = status
    e["manual"] = True
    e["reviewed_at"] = time.strftime("%Y-%m-%d %H:%M")
    e["review_decision"] = how
    if e.get("review_reasons"):
        e["resolved_reasons"] = e.pop("review_reasons")


def review(e):
    """-> 'done', 'skip' or 'quit'."""
    show(e)
    while True:
        cmd = input("\n[a]ccept  [1,2..] use mentions  [m]anual run  [g] flip gpu_bound  [t]arget  "
                    "[x] drop  [s]kip  [q]uit > ").strip().lower()
        if not cmd:
            continue
        if cmd == "q":
            return "quit"
        if cmd == "s":
            return "skip"
        if cmd == "x":
            why = input("  reason for dropping (optional): ").strip()
            decide(e, "excluded", "dropped" + (f": {why}" if why else ""))
            return "done"
        if cmd == "g":
            e["gpu_bound"] = not e.get("gpu_bound", True)
            print(f"  gpu_bound = {e['gpu_bound']}")
            continue
        if cmd == "t":
            t = input("  target (the pipeline to assess, no hardware/time): ").strip().rstrip(".")
            if t:
                e["target"] = f"Run the following training, as described in the methodology, to completion: {t}."
            continue
        if cmd == "m":
            r = ask_run()
            if r:
                e["runs"] = e.get("runs", []) + [r]
                print(f"  runs = {'; '.join(fmt(x) for x in e['runs'])}  (type 'a' to accept)")
            continue
        if cmd == "a":
            if not e.get("runs"):
                print("  no runs yet: pick mentions (e.g. '2'), add one with 'm', or drop with 'x'")
                continue
            decide(e, "reviewed", "accepted runs: " + "; ".join(fmt(r) for r in e["runs"]))
            return "done"
        if re.fullmatch(r"\d+(\s*,\s*\d+)*", cmd):
            idx = [int(i) - 1 for i in cmd.split(",")]
            cands = e.get("candidates", [])
            if any(i < 0 or i >= len(cands) for i in idx):
                print("  no such mention")
                continue
            if any(not cands[i].get("run") for i in idx):
                print("  that mention was not verified -- add the run by hand with 'm' if it is correct")
                continue
            e["runs"] = [cands[i]["run"] for i in idx]
            print(f"  runs = {'; '.join(fmt(r) for r in e['runs'])}  (type 'a' to accept, or keep editing)")
            continue
        print("  unknown command")


def main():
    ap = argparse.ArgumentParser(description="Interactive review of compute.json files.")
    ap.add_argument("dataset")
    ap.add_argument("--only", default="", help="comma-separated arXiv ids")
    ap.add_argument("--name", default="compute.json")
    ap.add_argument("--gt", default=None, help="rewrite this combined json from all compute.json at the end")
    args = ap.parse_args()
    only = {s.strip() for s in args.only.split(",") if s.strip()}

    paths = sorted(glob.glob(os.path.join(args.dataset, "*", args.name)))
    todo = []
    for p in paths:
        e = json.load(open(p, encoding="utf-8"))
        pid = e.get("paper_id") or os.path.basename(os.path.dirname(p))
        if (only and pid in only) or (not only and e.get("status") in TODO):
            todo.append((p, e))
    print(f"{len(todo)} papers to review (of {len(paths)})")
    done = 0
    for k, (p, e) in enumerate(todo, 1):
        print(f"\n### {k}/{len(todo)}")
        r = review(e)
        if r == "quit":
            break
        if r == "done":
            with open(p, "w", encoding="utf-8") as f:
                json.dump(e, f, indent=1, ensure_ascii=False)
            done += 1
            print(f"  saved: status = {e['status']}")
    print(f"\n{done} decisions saved.")
    if args.gt:
        gt = {}
        for p in paths:
            e = json.load(open(p, encoding="utf-8"))
            gt[e.get("paper_id") or os.path.basename(os.path.dirname(p))] = e
        with open(args.gt, "w", encoding="utf-8") as f:
            json.dump(gt, f, indent=1, ensure_ascii=False)
        from collections import Counter
        print(f"wrote {args.gt}: " + ", ".join(f"{s}: {n}" for s, n in sorted(Counter(e['status'] for e in gt.values()).items())))


if __name__ == "__main__":
    main()