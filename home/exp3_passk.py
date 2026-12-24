#!/usr/bin/env python3
"""
exp_d4_passk.py -- D4 (micro): sampling headroom. Does the model already SAMPLE the right answer sometimes?

Draws --k independent answers per instance for a seeded, label-stratified subset of instances from an existing
annotations.jsonl (identical prompts to the main runs), with the SAME API call as model.py (Azure OpenAI chat
completions) or claude.py (Anthropic Messages API, --provider anthropic). Then scores:

  pass@1, pass@k (unbiased estimator, Chen et al. 2021) for the verdict
  pass@k for "verdict correct AND reasoning sound" (time within --time-tol x of gold, run count right, memory right;
          only samples whose time factor is scorable; see exp_d5_process_vs_outcome.py)
  majority-vote accuracy (ties: expected accuracy of a random tie-break) and macro-F1 (ties: first answer wins)
  verdict agreement: share of instances where all k answers agree, mean pairwise agreement
  everything per gold label, with 95% paper-bootstrap CIs for pass@1, pass@k and majority vote.

Reading: pass@k >> pass@1 -> outcome RL has headroom (it mostly sharpens what the model already samples).
pass@k close to pass@1 (answers are consistent, consistently wrong) -> RL alone will not fix it: start from SFT /
distillation or a harness. A large gap for the VERDICT but a small one for "verdict + sound" -> the extra correct
samples are lucky guesses: use process rewards.

Reasoning deployments (GPT-5.x, Claude with thinking) sample at their default temperature; nothing is set here,
exactly as in model.py. Samples are appended to samples.jsonl as they arrive; re-running resumes and retries errors.

Usage (from home/; same environment variables as model.py / claude.py)
    python exp_d4_passk.py --dry-run                                           # selection + cost estimate only
    python exp_d4_passk.py --n-instances 100 --k 8                             # GPT ($GPT_MODEL, Azure)
    python exp_d4_passk.py --provider anthropic --model claude-opus-5-5 \
        --annotations runs/claude-opus-5-5/annotations.jsonl --reasoning-effort low
    python exp_d4_passk.py --score-only --out-dir experiments/d4_passk/gpt-5.6-sol
Writes <out-dir>/{selection.json, samples.jsonl, report.md, metrics.json, per_instance.csv}
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace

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

F, NF, U, UNP = E.F, E.NF, E.U, E.UNPARSED
LABELS = [F, NF, U]


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------
def select(ann: list, n: int, seed: int, include_originals: bool) -> list:
    """Seeded, stratified by gold label (proportional, at least one per label); originals added on top."""
    pt = [a for a in ann if a.get("type") == "perturbed"]
    by = defaultdict(list)
    for a in pt:
        by[a["gold_label"]].append(a)
    rng = random.Random(seed)
    for v in by.values():
        v.sort(key=lambda a: a["instance_id"])
        rng.shuffle(v)
    n = min(n, len(pt))
    quota = {l: max(1, round(n * len(v) / len(pt))) for l, v in by.items()}
    while sum(quota.values()) > n:
        quota[max(quota, key=quota.get)] -= 1
    chosen = [a for l, v in by.items() for a in v[:quota[l]]]
    if include_originals:
        og = sorted((a for a in ann if a.get("type") == "original"), key=lambda a: a["instance_id"])
        rng.shuffle(og)
        chosen += og[:max(1, n // 4)]
    return sorted(chosen, key=lambda a: a["instance_id"])


# ---------------------------------------------------------------------------
# Calls (model.py / claude.py, unchanged)
# ---------------------------------------------------------------------------
def make_caller(args):
    if args.provider == "azure":
        import model as M
        if not M.API_KEY:
            sys.exit("No API key: export GPT_API_KEY (and GPT_MODEL, AZURE_API_BASE, AZURE_API_VERSION), as for model.py.")
        cargs = SimpleNamespace(model=args.model or M.MODEL, max_tokens=args.max_tokens,
                                reasoning_effort=args.reasoning_effort, retries=args.retries, timeout=args.timeout)
        print(f"provider azure | deployment {cargs.model} | endpoint {M.endpoint_url(cargs.model)}")
        return (lambda prompt: M.call_model(prompt, cargs)), cargs.model
    import claude as C
    if not C.API_KEY or C.API_KEY.endswith("-"):
        sys.exit("No API key: export ANTHROPIC_API_KEY (or set it in claude.py), as for claude.py.")
    cargs = SimpleNamespace(model=args.model or C.MODEL, max_tokens=args.max_tokens,
                            reasoning_effort=args.reasoning_effort, retries=args.retries, timeout=args.timeout,
                            tools="none", max_tool_uses=0, blocked_domains=[], max_continuations=5)
    print(f"provider anthropic | model {cargs.model} | endpoint {C.endpoint_url(cargs.model)}")
    return (lambda prompt: C.call_model(prompt, cargs)), cargs.model


def run_samples(sel: list, args, out_path: str):
    call, model = make_caller(args)
    done = Counter()
    for r in E.read_jsonl(out_path):
        if not r.get("error") and r.get("model") == model:
            done[(r["instance_id"], r["sample_idx"])] += 1
    todo = [(a, j) for a in sel for j in range(args.k) if not done[(a["instance_id"], j)]]
    n_done = len(sel) * args.k - len(todo)
    if args.limit:
        todo = todo[:args.limit]
    print(f"{n_done} of {len(sel) * args.k} samples done, {len(todo)} to run"
          + (f" (--limit {args.limit})" if args.limit else ""))
    lock = threading.Lock()

    def work(item):
        a, j = item
        out = call(a["prompt"])
        rec = {"instance_id": a["instance_id"], "sample_idx": j, "model": model, "provider": args.provider,
               "reasoning_effort": args.reasoning_effort or None, "prompt_sha256": a.get("prompt_sha256"),
               "response": out["text"], "finish_reason": out.get("finish_reason"), "usage": out.get("usage"),
               "latency_s": out.get("latency_s"), "error": out.get("error"),
               "answered_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        with lock:
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    err = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, it) for it in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            err += bool(r["error"])
            if r["error"]:
                print(f"[{i}/{len(todo)}] {r['instance_id']}#{r['sample_idx']}: ERROR {r['error'][:120]}")
            elif i % 20 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] done")
    if err:
        print(f"{err} errors: re-run the same command to retry them")
    return model


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_sample(a: dict, resp: str, tol: float) -> dict:
    row = {k: v for k, v in a.items() if k != "prompt"}
    row["response"] = resp
    e, f = E.enrich(row), R.enrich(row)
    t_ok = None if f["time_log10_signed"] is None else abs(f["time_log10_signed"]) <= math.log10(tol)
    w_ok = f["wl_match_implicit1"] if f["gold_workload"] else None
    gm, mc = f["gold_memory"], f["memory_claim"]
    m_ok = (mc == "fits") if (gm == "proven_ok" and mc != "not stated") else \
        (mc in ("exceeds", "may exceed")) if gm == "below_floor" else None
    sound = None if t_ok is None else all(x for x in (t_ok, w_ok, m_ok) if x is not None)
    return {"pred": e["pred"], "correct": bool(e["correct"]), "time_ok": t_ok, "sound": sound,
            "correct_sound": None if sound is None else (bool(e["correct"]) and sound)}


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def majority(preds: list, gold: str) -> tuple:
    """(expected accuracy under random tie-break, deterministic label = first-seen among the tied)."""
    cnt = Counter(preds)
    top = max(cnt.values())
    tied = [p for p in dict.fromkeys(preds) if cnt[p] == top]
    return sum(p == gold for p in tied) / len(tied), tied[0]


def per_instance(sel: list, samples: list, args) -> list:
    by = defaultdict(list)
    for s in samples:
        if not s.get("error"):
            by[s["instance_id"]].append(s)
    out = []
    for a in sel:
        ss = sorted(by.get(a["instance_id"], []), key=lambda s: s["sample_idx"])[:args.k]
        if not ss:
            continue
        sc = [score_sample(a, s["response"], args.time_tol) for s in ss]
        n, c = len(sc), sum(x["correct"] for x in sc)
        cs = [x["correct_sound"] for x in sc if x["correct_sound"] is not None]
        preds = [x["pred"] for x in sc]
        maj_acc, maj_lab = majority(preds, a["gold_label"])
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        row = {"instance_id": a["instance_id"], "paper_id": a["paper_id"], "type": a["type"],
               "gold": a["gold_label"], "band": a.get("margin_band"), "n": n, "n_correct": c,
               "preds": "|".join(preds), "maj_label": maj_lab, "maj_acc": maj_acc,
               "all_agree": len(set(preds)) == 1,
               "pairwise_agree": sum(preds[i] == preds[j] for i, j in pairs) / len(pairs) if pairs else None,
               "n_cs": len(cs), "n_correct_sound": sum(cs)}
        for k in ks(args.k):
            row[f"pass@{k}"] = pass_at_k(n, c, k) if n >= k else None
            row[f"pass_sound@{k}"] = pass_at_k(len(cs), sum(cs), k) if len(cs) >= k else None
        out.append(row)
    return out


def ks(kmax: int) -> list:
    v, k = [], 1
    while k <= kmax:
        v.append(k)
        k *= 2
    if v[-1] != kmax:
        v.append(kmax)
    return v


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def macro_f1(golds, preds):
    f = []
    for l in [l for l in LABELS if l in golds]:
        tp = sum(g == l and p == l for g, p in zip(golds, preds))
        fp = sum(g != l and p == l for g, p in zip(golds, preds))
        fn = sum(g == l and p != l for g, p in zip(golds, preds))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return sum(f) / len(f) if f else None


def summarise(rows: list, kmax: int) -> dict:
    if not rows:
        return {"n_instances": 0}
    out = {"n_instances": len(rows), "samples": sum(r["n"] for r in rows),
           "majority_acc": mean(r["maj_acc"] for r in rows),
           "all_agree": mean(r["all_agree"] for r in rows), "pairwise_agree": mean(r["pairwise_agree"] for r in rows),
           "n_with_sound_scoring": sum(r["n_cs"] > 0 for r in rows)}
    for k in ks(kmax):
        out[f"pass@{k}"] = mean(r.get(f"pass@{k}") for r in rows)
        out[f"pass_sound@{k}"] = mean(r.get(f"pass_sound@{k}") for r in rows)
    return out


def single_sample_macro_f1(rows: list, kmax: int) -> float | None:
    """Macro-F1 of 'sample j' averaged over j (what one run of model.py would give)."""
    vals = []
    for j in range(kmax):
        g, p = [], []
        for r in rows:
            pr = r["preds"].split("|")
            if j < len(pr):
                g.append(r["gold"])
                p.append(pr[j])
        if g:
            vals.append(macro_f1(g, p))
    return mean(vals)


def boot(rows: list, keys: list, reps: int, seed: int = 0) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["paper_id"]].append(r)
    papers, rng, acc = list(by), random.Random(seed), defaultdict(list)
    if len(papers) < 2 or reps <= 0:
        return {}
    for _ in range(reps):
        s = [r for p in (rng.choice(papers) for _ in papers) for r in by[p]]
        for k in keys:
            v = mean(r.get(k) for r in s)
            if v is not None:
                acc[k].append(v)
    out = {}
    for k, v in acc.items():
        v.sort()
        out[k] = [v[int(0.025 * len(v))], v[min(len(v) - 1, int(0.975 * len(v)))]]
    return out


def pct(x):
    return "--" if x is None else f"{100 * x:.1f}"


def report(model: str, rows: list, args, ref: dict | None) -> tuple:
    kk = ks(args.k)
    pt = [r for r in rows if r["type"] == "perturbed"]
    splits = {"perturbed": pt, "original": [r for r in rows if r["type"] == "original"]}
    for l in LABELS:
        splits[f"gold {l}"] = [r for r in pt if r["gold"] == l]
    m = {"model": model, "settings": {k: v for k, v in vars(args).items()}, "splits": {}}
    for name, rs in splits.items():
        m["splits"][name] = summarise(rs, args.k)
    m["ci95_perturbed"] = boot(pt, ["pass@1", f"pass@{args.k}", f"pass_sound@1", f"pass_sound@{args.k}",
                                    "maj_acc"], args.bootstrap)
    m["macro_f1_perturbed"] = {"single_sample_mean": single_sample_macro_f1(pt, args.k),
                               "majority_vote": macro_f1([r["gold"] for r in pt], [r["maj_label"] for r in pt])
                               if pt else None}
    if ref:
        m["reference_run"] = ref
    ci = m["ci95_perturbed"]
    fci = lambda k: f" [{pct(ci[k][0])}, {pct(ci[k][1])}]" if k in ci else ""
    L = [f"# D4 - Sampling headroom: {model}", "",
         f"{len(rows)} instances x up to {args.k} samples ({sum(r['n'] for r in rows)} answers). "
         f"Sound = time within {args.time_tol:g}x of gold, run count and memory right (only instances with a "
         f"scorable gold time count in the 'sound' rows).", "",
         "## Verdict", "", "| split | n | " + " | ".join(f"pass@{k}" for k in kk) +
         " | majority vote | all k agree | pairwise agreement |", "|---|---|" + "---|" * (len(kk) + 3)]
    for name, s in m["splits"].items():
        if not s.get("n_instances"):
            continue
        L.append(f"| {name} | {s['n_instances']} | " + " | ".join(pct(s.get(f'pass@{k}')) for k in kk) +
                 f" | {pct(s['majority_acc'])} | {pct(s['all_agree'])} | {pct(s['pairwise_agree'])} |")
    # a prior-matched random guesser: P(gold label in k draws) = 1 - (1 - prior(gold))^k
    if pt:
        prior = Counter(r["gold"] for r in pt)
        rnd = {k: mean(1 - (1 - prior[r["gold"]] / len(pt)) ** k for r in pt) for k in kk}
        m["random_guess_pass_at_k_perturbed"] = rnd
        L.append("| *random guess (prior-matched), perturbed* | " + str(len(pt)) + " | " +
                 " | ".join(pct(rnd[k]) for k in kk) + " | | | |")
    L += ["", "## Verdict correct AND reasoning sound", "",
          "| split | n scorable | " + " | ".join(f"pass@{k}" for k in kk) + " |", "|---|---|" + "---|" * len(kk)]
    for name, s in m["splits"].items():
        if not s.get("n_instances"):
            continue
        L.append(f"| {name} | {s['n_with_sound_scoring']} | " +
                 " | ".join(pct(s.get(f'pass_sound@{k}')) for k in kk) + " |")
    p = m["splits"]["perturbed"]
    p1, pk = p.get("pass@1"), p.get(f"pass@{args.k}")
    head = "--" if p1 is None or pk is None else pct(pk - p1)
    L += ["", "## Headline (perturbed, 95% paper-bootstrap CI)", "",
          f"- pass@1 {pct(p1)}{fci('pass@1')} -> pass@{args.k} {pct(pk)}"
          f"{fci(f'pass@{args.k}')}: headroom {head} points",
          f"- verdict + sound: pass@1 {pct(p.get('pass_sound@1'))}{fci('pass_sound@1')} -> pass@{args.k} "
          f"{pct(p.get(f'pass_sound@{args.k}'))}{fci(f'pass_sound@{args.k}')}",
          f"- majority vote accuracy {pct(p.get('majority_acc'))}{fci('maj_acc')}; macro-F1 single sample "
          f"{pct(m['macro_f1_perturbed']['single_sample_mean'])} vs majority vote "
          f"{pct(m['macro_f1_perturbed']['majority_vote'])}"]
    if ref:
        L.append(f"- sanity check: the main run ({ref['run']}) is correct on {pct(ref['accuracy'])} of these "
                 f"{ref['n']} perturbed instances (compare with pass@1)")
    L += ["", "Note: with three verdict classes, verdict pass@k is inflated for large k (see the random-guess row); "
          "the 'verdict + sound' table is the one that measures real headroom.",
          "", "Reading: a large verdict headroom with a small 'sound' headroom means the extra correct samples are "
          "lucky guesses (process rewards needed). Small headroom everywhere: RL alone will not help, start from "
          "SFT / a harness."]
    return "\n".join(L), m


def reference(run_dir: str, sel_ids: set) -> dict | None:
    if not run_dir or not os.path.isdir(run_dir):
        return None
    raw, _ = E.load_run(run_dir, True)
    rs = [E.enrich(r) for r in raw if r["instance_id"] in sel_ids and r.get("type") == "perturbed"]
    if not rs:
        return None
    return {"run": run_dir, "n": len(rs), "accuracy": sum(r["correct"] for r in rs) / len(rs)}


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="D4: pass@k sampling headroom on a subset of CanItRun instances.")
    ap.add_argument("--annotations", default=os.path.join(HOME, "runs", "gpt56-sol", "annotations.jsonl"),
                    help="annotations.jsonl of an existing run (its prompts are sent unchanged)")
    ap.add_argument("--provider", choices=("azure", "anthropic"), default="azure",
                    help="azure: model.py's call (chat completions); anthropic: claude.py's call (Messages API)")
    ap.add_argument("--model", default="", help="Azure deployment / Claude model id (default: $GPT_MODEL / $CLAUDE_MODEL)")
    ap.add_argument("--n-instances", type=int, default=100, help="perturbed instances (stratified by gold label)")
    ap.add_argument("--include-originals", action="store_true", help="also add ~n/4 original instances")
    ap.add_argument("--k", type=int, default=8, help="samples per instance")
    ap.add_argument("--seed", type=int, default=0, help="selection seed")
    ap.add_argument("--time-tol", type=float, default=2.0)
    ap.add_argument("--reference-run", default="", help="run dir whose single answers are compared with pass@1 "
                                                         "(default: the annotations' run dir)")
    ap.add_argument("--out-dir", default="", help="default experiments/d4_passk/<model>")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=16000, help="completion budget incl. reasoning tokens")
    ap.add_argument("--reasoning-effort", default="", help="as in model.py / claude.py (omit for API default)")
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--limit", type=int, default=0, help="only run the first N missing samples (smoke test)")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--dry-run", action="store_true", help="selection and cost estimate only, no API calls")
    ap.add_argument("--score-only", action="store_true", help="score samples.jsonl, no API calls")
    args = ap.parse_args()

    ann = E.read_jsonl(args.annotations)
    if not ann or "prompt" not in ann[0]:
        sys.exit(f"{args.annotations}: no annotations with prompts")
    if args.provider == "azure":
        import model as M
        shas = {a.get("prompt_template_sha256") for a in ann}
        if M.PROMPT_AGENTIC_SHA in shas:
            sys.exit("these annotations use the agentic prompt; this script runs the standard setup (no tools)")
    name = args.model or (os.environ.get("GPT_MODEL", "gpt-5.6-sol") if args.provider == "azure"
                          else os.environ.get("CLAUDE_MODEL", "claude-opus-5-5"))
    out_dir = args.out_dir or os.path.join(HERE, "experiments", "d4_passk", name)
    os.makedirs(out_dir, exist_ok=True)
    sel_path, smp_path = os.path.join(out_dir, "selection.json"), os.path.join(out_dir, "samples.jsonl")

    if os.path.isfile(sel_path):
        prev = json.load(open(sel_path))
        ids = set(prev["instance_ids"])
        sel = sorted((a for a in ann if a["instance_id"] in ids), key=lambda a: a["instance_id"])
        if len(sel) != len(ids):
            sys.exit(f"{sel_path}: {len(ids) - len(sel)} selected instances are not in {args.annotations}")
        print(f"selection reused from {sel_path} ({len(sel)} instances)")
    else:
        sel = select(ann, args.n_instances, args.seed, args.include_originals)
        with open(sel_path, "w") as f:
            json.dump({"annotations": args.annotations, "seed": args.seed, "n_instances": args.n_instances,
                       "include_originals": args.include_originals,
                       "instance_ids": [a["instance_id"] for a in sel]}, f, indent=1)
    cnt = Counter((a["type"], a["gold_label"]) for a in sel)
    print(f"{len(sel)} instances from {len({a['paper_id'] for a in sel})} papers: " +
          ", ".join(f"{t}/{l} {c}" for (t, l), c in sorted(cnt.items())))
    in_tok = sum(len(a["prompt"]) for a in sel) / 4 * args.k
    print(f"~{in_tok / 1e6:.1f}M input tokens for {len(sel) * args.k} calls (chars/4; output ~1-2k tokens per call)")
    if args.dry_run:
        return

    model = name
    if not args.score_only:
        model = run_samples(sel, args, smp_path)
    samples = [s for s in E.read_jsonl(smp_path) if s.get("model") == model]
    if not samples:
        sys.exit(f"no samples for {model} in {smp_path}")
    rows = per_instance(sel, samples, args)
    ref = reference(args.reference_run or os.path.dirname(os.path.abspath(args.annotations)),
                    {r["instance_id"] for r in rows})
    text, m = report(model, rows, args, ref)
    print("\n" + text)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(m, f, indent=1)
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(text + "\n")
    if rows:
        with open(os.path.join(out_dir, "per_instance.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    print(f"\n-> {out_dir}/ (report.md, metrics.json, per_instance.csv, samples.jsonl)")


if __name__ == "__main__":
    main()