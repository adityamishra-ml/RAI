#!/usr/bin/env python3
"""
perturb_llm_fast.py -- run perturb_llm.py on several papers at the same time.

Put this file next to perturb_llm.py. Prompts, checks, output files and cache keys all come from perturb_llm.py,
so answers already in <paper>/llm_cache/ are reused. Variants of one paper stay sequential (they share a cache).

    python perturb_llm_fast.py knobs dataset --model gpt-5.6-sol --model2 gpt-5.4 --workers 8
    python perturb_llm_fast.py texts dataset --model gpt-5.6-sol --checker gpt-5.4 --workers 8

For --dry-run use perturb_llm.py itself.
"""
import argparse
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perturb_llm as M                                                # noqa: E402

P = M.P


def parse_args():
    ap = argparse.ArgumentParser(description="Parallel runner for perturb_llm.py")
    ap.add_argument("task", choices=("knobs", "texts"))
    ap.add_argument("dataset")
    ap.add_argument("--gt", default=None)
    ap.add_argument("--model", default=M.DEFAULT_MODEL)
    ap.add_argument("--model2", default=os.environ.get("GPT_MODEL2"))
    ap.add_argument("--checker", default=None)
    ap.add_argument("--provider", choices=("azure", "openai"), default="azure")
    ap.add_argument("--effort", default="high", choices=("none", "low", "medium", "high"))
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-choices", type=int, default=0)
    ap.add_argument("--no-distractors", action="store_true")
    ap.add_argument("--include-review", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=8, help="papers processed at the same time")
    args = ap.parse_args()
    args.dry_run = False
    args.checker = args.checker or args.model2 or args.model
    if args.workers < 1:
        ap.error("--workers must be at least 1")
    return args


def collect_jobs(args, papers, dirs, gt, stats):
    """Same paper selection as perturb_llm.main(). One job per paper."""
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    jobs = []
    for pid in sorted(papers):
        if only and pid not in only:
            continue
        if args.limit and len(jobs) >= args.limit:
            break
        entry = M.load_entry(dirs[pid], gt)
        if not entry or (entry.get("status", "reviewed") not in M.USABLE and not args.include_review):
            stats["skipped (GT not usable)"] += 1
            continue
        try:
            variants = P.expand_variants(entry)
        except ValueError as e:
            print(f"  {pid}: bad GT entry ({e})")
            stats["failed"] += 1
            continue
        if not any(e.get("runs") for _, e in variants):
            stats["skipped (GT not usable)"] += 1
            continue
        jobs.append((pid, dirs[pid], papers[pid], variants))
    return jobs


def run_paper(job, args, client):
    pid, pdir, tex, variants = job
    llm = M.LLM(args)              # own counters per thread
    llm._client = client           # one shared connection pool
    results = []
    for vid, ventry in variants:
        name = pid + (f"@{vid}" if vid else "")
        start = time.time()
        try:
            if args.task == "knobs":       # the two functions take their arguments in a different order
                result = M.run_knobs(pdir, pid, tex, args, llm, ventry, vid)
            else:
                result = M.run_texts(pdir, pid, tex, ventry, args, llm, vid)
            ok = True
        except Exception as e:
            result, ok = f"FAILED ({e})", False
        results.append((name, result, ok, time.time() - start))
    return results, llm


def main():
    args = parse_args()
    if args.task == "texts" and args.checker == args.model:
        print("WARNING: --checker is the same as --model, so the rewriter checks its own text")
    P.set_text_mode("mixed")

    papers, dirs = P.find_papers(args.dataset), P.find_paper_dirs(args.dataset)
    gt = P.load_gt(args.gt) if args.gt else None
    stats, totals = Counter(), Counter()
    jobs = collect_jobs(args, papers, dirs, gt, stats)

    client = None
    if jobs and not args.offline:
        # extra retries with backoff, because parallel calls hit rate limits (429) more often
        client = M.LLM(args).client().with_options(max_retries=6)

    print(f"{len(jobs)} papers, {args.workers} at a time")
    start, done = time.time(), 0
    pool = ThreadPoolExecutor(max_workers=args.workers)
    try:
        futures = {pool.submit(run_paper, job, args, client): job[0] for job in jobs}
        for future in as_completed(futures):
            done += 1
            try:
                results, llm = future.result()
            except Exception as e:
                print(f"  [{done}/{len(jobs)}] {futures[future]}: FAILED ({e})", flush=True)
                stats["failed"] += 1
                continue
            for name, result, ok, seconds in results:
                print(f"  [{done}/{len(jobs)}] {name}: {result}  ({seconds:.0f}s)", flush=True)
                key = "failed" if not ok else result.split(" ")[0] if args.task == "knobs" else "done"
                stats[key] += 1
            for field in ("calls", "cached", "tokens_in", "tokens_out"):
                totals[field] += getattr(llm, field)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)   # Ctrl-C: drop papers not yet started

    print(f"{args.task}: " + ", ".join(f"{k}: {v}" for k, v in sorted(stats.items()))
          + f" | API calls {totals['calls']} (cached {totals['cached']}), tokens in {totals['tokens_in']:,}, "
          f"out {totals['tokens_out']:,} | {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()