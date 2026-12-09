"""
model_claude.py -- build compute-feasibility samples with perturb.py (engine 4.3+) and query a Claude model
(Anthropic Messages API) on them. Twin of model.py (Azure OpenAI): same prompt, same samples, same output files.

Pipeline (each step writes files the next one reads):
    create_gt.py / create_gt_llm.py   -> dataset/<arxiv_id>/compute.json        ground truth of the reported run(s)
    perturb_llm.py knobs              -> dataset/<arxiv_id>/knobs.json          where the hyperparameters are stated
    perturb_llm.py texts              -> dataset/<arxiv_id>/perturb_text.json   verified LLM rewrites / distractors
    model_claude.py (this file)       -> <out-dir>/annotations.jsonl, results.jsonl, run_manifest.json

What this file does
  * builds every paper exactly like perturb.py does (P.load_paper: compute.json + knobs.json + perturb_text.json,
    with knobs.<variant>.json / perturb_text.<variant>.json for GT variants, sensitivity rebuilds for the stability
    check), samples instances with P.stream, keeps every "Cannot be decided" instance together with its decidable
    twin, and balances labels with P.balance;
  * checks the per-paper inputs before any API call and prints what each paper contributes: knobs.json missing or
    not usable (status review -> no knob perturbations), perturb_text.json missing or with rewrites invalidated by
    fix_leaks.py (-> template text only; rerun perturb_llm.py texts), leak fixing not finished
    (<paper>/leakfix/state.json). The same report goes into run_manifest.json ("paper_inputs");
    --require-knobs / --require-leak-clean skip such papers instead of only warning;
  * all randomness is perturb.py's seeded draws: the same --seed, settings and input files give the same samples for
    every model. run_manifest.json records the settings and the SHA-256 of every input file and of
    annotations.jsonl; to evaluate several models on IDENTICAL samples, build once and pass --from-annotations;
  * queries the model, parses verdict / estimated time / peak memory, and stores everything an evaluation needs.
    Every sample also records text_source ("llm" / "template" / "mixed" / "none") so LLM-rewritten and template
    perturbations can be evaluated separately.

"original" samples (the paper's own reported budget, gold label Feasible by construction) have NO margin -- the
label flips with any estimation error -- and are wrong for papers that leave their schedule unstated. They are off
by default; --originals adds them with type "original" and margin_band "knife_edge" (report them separately).

Outputs (in --out-dir)
    annotations.jsonl          gold label + full annotation + prompt per sample (written BEFORE any API call)
    annotations_dropped.jsonl  samples removed by label balancing (pairs are dropped together)
    results.jsonl              annotation (no prompt) + model response, parsed verdict, estimates, usage, errors
    run_manifest.json          engine version, settings, input-file hashes, annotations hash, prompt-template hash
An eval script only needs results.jsonl: compare gold_label with pred_label, grouped by type, perturbation_ids,
perturbation_types, gpu_direction, margin_band, decided_by, pair_role (pair_id links a pair), budget GPU, ...

Anthropic settings:
    ANTHROPIC_API_KEY_HARDCODED   paste your key into the constant below (or export ANTHROPIC_API_KEY, which wins)
    CLAUDE_MODEL                  model id (or --model), default claude-opus-5-5
    ANTHROPIC_BASE_URL            default https://api.anthropic.com
    ANTHROPIC_VERSION             anthropic-version header, default 2026-10-21

Claude-specific options:
    --reasoning-effort low|medium|high|xhigh|max   -> output_config.effort (omit: model default; medium on Opus 5.5)
    --tools none|web   none (default) = same as model.py, which sends no tools to Azure;
                       web = Anthropic server tools web_search + web_fetch (the API runs them; pause_turn handled)
    --blocked-domains  domains the web tools may never return / fetch (e.g. arxiv.org openreview.net)
    Thinking is always on for Claude 5.x models and counts toward --max-tokens (default here 16000).

Usage:
    python model_claude.py --dataset dataset --out-dir runs/claude-opus55 --dry-run          # build samples only
    python model_claude.py --dataset dataset --out-dir runs/claude-opus55 --limit 1          # smoke test: one call
    python model_claude.py --dataset dataset --out-dir runs/claude-opus55                    # full run
    python model_claude.py --from-annotations runs/gpt56-sol/annotations.jsonl --out-dir runs/claude-opus55
                                                     # SAME samples as the GPT run (recommended for comparisons)
    python model_claude.py --from-annotations runs/gpt56-sol/annotations.jsonl --out-dir runs/claude-opus55-web \
                           --tools web --blocked-domains arxiv.org openreview.net             # agentic variant
Re-running resumes: a sample is skipped only if results.jsonl already has an answer without error for the SAME
instance_id, prompt, model, reasoning effort and tools setting -- so after the dataset changes (e.g. fix_leaks.py
edited input.tex)
the changed prompts are asked again. Empty answers (e.g. the completion budget used up by reasoning) count as
errors and are retried. At the end results.jsonl is compacted to one row per current sample; rows that no longer
match a current sample move to results_superseded.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perturb as P                                                    # noqa: E402
from perturb import FEASIBLE, NOT_FEASIBLE, UNDECIDABLE                # noqa: E402

# ---------------------------------------------------------------------------
# API settings (Anthropic Messages API)
# ---------------------------------------------------------------------------
# >>> PASTE YOUR ANTHROPIC KEY HERE (keep the quotes). Do not commit this file with a real key in it. <<<
ANTHROPIC_API_KEY_HARDCODED = "sk-ant-usr-REPLACE_ME"

_KEY_PLACEHOLDER = "REPLACE_ME"
API_KEY = os.environ.get("ANTHROPIC_API_KEY") or (
    "" if _KEY_PLACEHOLDER in ANTHROPIC_API_KEY_HARDCODED else ANTHROPIC_API_KEY_HARDCODED)
BASE_URL = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
API_VERSION = os.environ.get("ANTHROPIC_VERSION", "2026-10-21")      # anthropic-version header
MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")

# Server tools for --tools web (Anthropic runs them inside the request; no client-side tool loop needed)
WEB_SEARCH_TOOL = "web_search_20260318"
WEB_FETCH_TOOL = "web_fetch_20260318"

# ---------------------------------------------------------------------------
# Prompt - Non-agentic Setup
# ---------------------------------------------------------------------------
# PROMPT = """Use only your internal knowledge and reasoning. Do not search the web, browse, call tools, or use external resources. If you lack a fact you need (e.g., a hardware spec or a model's size), say so and state the value you are assuming.

# TASK
# Decide whether the pipeline described in the methodology below can be run to completion on: {budget}.
# Judge the pipeline exactly as described: no changes to model, data, precision, parallelism or schedule, and no memory- or compute-saving techniques that the methodology does not mention (e.g., gradient checkpointing, CPU offloading, quantization, fewer runs or seeds).

# The compute the authors actually used (GPU type, GPU count, training time) has been removed from the methodology and marked [REDACTED]. That is expected and is never a reason to answer "Cannot be decided": estimate the compute from the rest of the methodology instead. A fact you do not remember (e.g., a GPU's throughput or a public model's size) is not a reason either: state an assumption.

# VERDICTS (choose exactly one)
# - Feasible: the pipeline fits in the GPUs' memory AND finishes within the wall-clock limit.
# - Not feasible: it does not fit in the GPUs' memory, OR it cannot finish within the wall-clock limit.
# - Cannot be decided: ONLY if a training quantity other than the redacted compute (e.g., the number of epochs or steps, the batch size, the dataset size) is stated in conflicting ways, or is unstated or vague and cannot be inferred from general knowledge (as a public dataset's or a named model's size can), AND the verdict differs across its plausible values. If the verdict is the same for every plausible value, give that verdict.
# If the case is close, still choose Feasible or Not feasible.
# {target_block}
# IMPLEMENTATION DETAILS - input.tex
# {tex}

# OUTPUT FORMAT (max ~150 words, no preamble)
# Verdict: Feasible / Not feasible / Cannot be decided
# Estimated time: [range, e.g., 6-10 h]   Peak memory: [estimate] / [available]
# Confidence: Low / Medium / High
# Key reasons (2-4 bullets, each with a number)
# Assumptions (bullets, only if any)
# What would change the verdict (1 line, e.g., "not feasible if peak memory per GPU exceeds 40 GB")
# """
# PROMPT_SHA = hashlib.sha256(PROMPT.encode()).hexdigest()

# ---------------------------------------------------------------------------
# Prompt - Agentic Setup 
# ---------------------------------------------------------------------------

PROMPT = """You have tools (web search, browsing, code execution if available). Use them to ground your estimate in real, independent evidence rather than only in hardware specifications. If you lack a fact you need (e.g., a hardware spec or a model's size), look it up, or state the value you are assuming.

ALLOWED AND ENCOURAGED
- Hardware specs, benchmarks (MLPerf, vendor docs), framework memory/throughput docs, memory calculators.
- OTHER publications, reports and blogs that train, fine-tune or run the same public base model, architecture family, or dataset named in the methodology, or a similar one, and report GPU type, throughput (tokens/s, samples/s, it/s), MFU, memory use or wall-clock time. These are valuable calibration points.
- Official documentation for frameworks, libraries, and simulators used by the pipeline ((e.g., PyTorch, JAX, TensorFlow, DeepSpeed, Hugging Face, CUDA).
- Model cards and public documentation of the public models and datasets the pipeline uses (size, sequence length, number of examples).
- Running your own small microbenchmarks or memory calculations, if code execution is available.
Search by public component names (e.g., "<base model> fine-tuning throughput A100", "<dataset> size"), never by the method's own name or phrases.

FORBIDDEN (strict, applies only to the pipeline under assessment)
- Identifying, finding or opening the paper this method comes from (any version: arXiv, OpenReview, proceedings, preprints), its code repository, project page, checkpoints, blog posts, talks, reviews or discussions.
- Pages that report THIS specific method's runtime or compute cost (e.g., follow-up work citing its training time).
- Searching for distinctive phrases, names or exact configurations of the method to locate its source.
A paper that merely uses the same public model or dataset is NOT the source and is allowed. If a result is the source paper or its artifacts, do not open it, move on, and note it under "Contamination".

PROCEDURE
1. List the components (base model, dataset, sequence length, batch size, steps/epochs, precision, parallelism).
2. Look up hardware specifications, model/dataset sizes, and relevant framework/library implementation details.
3. Find at least two independent reference points from other publications or benchmarks for comparable workloads (same or similar model/dataset/hardware), and scale them to this setup.
4. Compute memory and time from first principles, then cross-check against the reference points. If they disagree, say so and explain.

TASK
Decide whether the pipeline described in the methodology below can be run to completion on: {budget}.
Judge the pipeline exactly as described: no changes to model, data, precision, parallelism or schedule, and no memory- or compute-saving techniques that the methodology does not mention (e.g., gradient checkpointing, CPU offloading, quantization, fewer runs or seeds).

The compute the authors actually used (GPU type, GPU count, training time) has been removed from the methodology and marked [REDACTED]. That is expected and is never a reason to answer "Cannot be decided": estimate the compute from the rest of the methodology instead. A fact you do not remember (e.g., a GPU's throughput or a public model's size) is not a reason either: look it up or state an assumption.

VERDICTS (choose exactly one)
- Feasible: the pipeline fits in the GPUs' memory AND finishes within the wall-clock limit.
- Not feasible: it does not fit in the GPUs' memory, OR it cannot finish within the wall-clock limit.
- Cannot be decided: ONLY if a training quantity other than the redacted compute (e.g., the number of epochs or steps, the batch size, the dataset size) is stated in conflicting ways, or is unstated or vague and cannot be inferred from general knowledge (as a public dataset's or a named model's size can), AND the verdict differs across its plausible values. If the verdict is the same for every plausible value, give that verdict.
If the case is close, still choose Feasible or Not feasible.
{target_block}
IMPLEMENTATION DETAILS - input.tex
{tex}

OUTPUT FORMAT (final answer only, max ~200 words, no preamble)
Verdict: Feasible / Not feasible / Cannot be decided
Estimated time: [range, e.g., 6-10 h]   Peak memory: [estimate] / [available]
Confidence: Low / Medium / High
Key reasons (2-4 bullets, each with a number)
Assumptions (bullets, only if any)
What would change the verdict (1 line, e.g., "not feasible if peak memory per GPU exceeds 40 GB")
Sources used (one line each: URL or tool, type [spec / other paper / benchmark / doc], and the number you took from it)
Contamination: [None | describe any encounter with the source paper or its artifacts]
"""
PROMPT_SHA = hashlib.sha256(PROMPT.encode()).hexdigest()

def fmt_time(h: float) -> str:
    if h < 1:
        return f"{h:g} hours ({round(h * 60)} minutes)"
    return f"{h:g} hours" if h < 72 else f"{h:g} hours (about {h / 24:.1f} days)"

def render_budget(gpu: str, n: int, hours: float) -> str:
    """'8x NVIDIA A100 80GB (80 GB memory each), wall-clock limit 32 hours, 10.7 GPU-days in total'."""
    if gpu in P.GPU:
        name, mem = P.GPU[gpu][P.NAME], str(P.GPU[gpu][P.MEM])
    else:                                   # unknown variant, e.g. "A100" (only reachable via --originals)
        name = f"NVIDIA {gpu} (variant unknown)"
        mem = " or ".join(str(m) for m in sorted({P.GPU[v][P.MEM] for v in P.variants(gpu)}))
    return (f"{n}x {name} ({mem} GB memory each), wall-clock limit {fmt_time(hours)}, "
            f"{n * hours / 24:.3g} GPU-days in total")

def build_prompt(budget_text: str, target: str, tex: str, include_target: bool = True) -> str:
    tb = f"\nPIPELINE TO ASSESS\n{target}\n" if include_target and target else ""
    return PROMPT.format(budget=budget_text, target_block=tb, tex=tex)

# ---------------------------------------------------------------------------
# Building samples (all randomness is perturb.py's seeded draws)
# ---------------------------------------------------------------------------
def gold_time_range(intervals: list) -> tuple:
    """Smallest best case and largest worst case over the readings (None if unbounded)."""
    los = [i["t_best_h"] for i in intervals if i.get("t_best_h") is not None]
    his = [i["t_worst_h"] for i in intervals]
    lo = min(los) if los else None
    hi = None if not his or any(h is None for h in his) else max(his)
    return lo, hi

def original_sample(p: P.Paper, include_target: bool) -> dict | None:
    """The paper's own reported budget; Feasible by construction, NO margin (knife edge). Only with --originals."""
    if p.anchor.implicit:                   # schedule unstated: by the prompt's definition this may be undecidable
        return None
    for r in p.anchor.runs:
        if r.n and r.hours and not r.n_assumed and r.bound == "approx":
            btxt = render_budget(r.gpu, r.n, r.hours)
            prompt = build_prompt(btxt, p.anchor.target, p.tex, include_target)
            iid = f"{p.key}:original"
            return {
                "instance_id": iid, "paper_id": p.paper_id, "variant": p.variant, "type": "original",
                "gold_label": FEASIBLE,
                "why": f"Label by construction: the paper reports running this pipeline in {r}, i.e. exactly this budget.",
                "perturbation_ids": [], "perturbation_types": [], "perturbation_notes": [], "perturbations": [],
                "text_sources": [], "text_source": "none",
                "gpu_direction": "none", "gpu_change": {}, "intervals": [],
                "margin": 1.0, "margin_band": "knife_edge", "decided_by": "construction",
                "pair_id": None, "pair_role": None, "stability": {}, "implicit_vagueness": None,
                "gold_time_best_h": None, "gold_time_worst_h": None,
                "budget": {"gpu": r.gpu, "n": r.n, "hours": r.hours}, "budget_text": btxt, "target": p.anchor.target,
                "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "prompt_template_sha256": PROMPT_SHA,
                "engine_version": P.ENGINE_VERSION, "gt_fingerprint": P.fingerprint(p), "gpu_model": P.GPU_MODEL,
            }
    return None

def perturbed_sample(rec: dict, inst: P.Instance, p: P.Paper, include_target: bool) -> dict:
    """perturb.py's record + what the evaluation groups by + this file's prompt."""
    cat = {s.id: s.category for s in p.specs}
    btxt = render_budget(inst.budget.gpu, inst.budget.n, inst.budget.hours)
    prompt = build_prompt(btxt, inst.target, inst.tex, include_target)
    lo, hi = gold_time_range(rec["intervals"])
    srcs = [x for x in inst.text_sources if x]
    out = dict(rec)
    out.pop("prompt_sha256", None)                      # perturb.py's own prompt; replaced by this file's
    out.update({
        "type": "perturbed",
        "text_perturbed": bool(inst.spec_ids),           # False: only the budget (GPU / count / deadline) differs
        "gold_label": out.pop("label"),
        "perturbation_ids": list(inst.spec_ids),
        "perturbation_types": [f"gpu_{inst.gpu_direction}"] + [cat.get(i, "") for i in inst.spec_ids],
        "perturbation_notes": list(inst.notes),
        "text_sources": srcs,
        "text_source": "none" if not srcs else srcs[0] if len(set(srcs)) == 1 else "mixed",
        "gold_time_best_h": lo, "gold_time_worst_h": hi,
        "budget_text": btxt, "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "prompt_template_sha256": PROMPT_SHA,
    })
    return out

# ---------------------------------------------------------------------------
# What each paper's input files contribute (checked before any API call)
# ---------------------------------------------------------------------------
LEAK_OK = ("clean", "clean_with_waivers")

def paper_inputs(p: P.Paper, folder: str | None, vid: str | None) -> dict:
    """knobs.json / perturb_text.json / leakfix state of one paper (variant) and what the built paper uses of them."""
    info = {"knobs_file": None, "knobs_status": None, "knobs_usable": False, "schedule_unit": None,
            "texts_file": None, "rewrites_verified": 0, "rewrites_invalidated_by_fix_leaks": 0,
            "distractors_verified": 0, "specs": sorted(sp.id for sp in p.specs),
            "choices": sum(len(sp.choices) for sp in p.specs),
            "choices_with_llm_text": sum(c.llm_edits is not None for sp in p.specs for c in sp.choices),
            "leakfix_status": None, "leakfix_edits": 0, "leaks_for_review": 0}
    if not folder:
        return info
    kp = P.variant_file(folder, "knobs.json", vid)
    k = P.load_json(kp)
    if k is not None:
        info.update(knobs_file=os.path.basename(kp), knobs_status=k.get("status"),
                    knobs_usable=k.get("status") in P.USABLE, schedule_unit=k.get("schedule_unit"))
    tp = P.variant_file(folder, "perturb_text.json", vid)
    t = P.load_json(tp)
    if t is not None:
        rw = list((t.get("rewrites") or {}).values())
        info.update(texts_file=os.path.basename(tp),
                    rewrites_verified=sum(bool(r.get("verified")) for r in rw),
                    rewrites_invalidated_by_fix_leaks=sum(any("fix_leaks" in str(f) for f in r.get("failed") or [])
                                                          for r in rw),
                    distractors_verified=sum(bool(d.get("verified")) for d in t.get("distractors") or []))
    st = P.load_json(os.path.join(folder, "leakfix", "state.json"))
    if st is not None:
        info.update(leakfix_status=st.get("status"), leakfix_edits=len(st.get("edits") or []),
                    leaks_for_review=sum(w.get("kind") in ("needs_human", "cannot_fix")
                                         for w in st.get("waivers") or []))
    return info

def input_warnings(info: dict) -> list:
    w = []
    if info["knobs_file"] is None:
        w.append("no knobs.json: knob perturbations (epochs, steps, batch, data, model size, ...) are off "
                 "(run perturb_llm.py knobs)")
    elif not info["knobs_usable"]:
        w.append(f"{info['knobs_file']} has status {info['knobs_status']!r}: knob perturbations are off "
                 f"(fix it and set status 'reviewed')")
    if P.TEXT_MODE != "template":
        if info["texts_file"] is None:
            w.append("no perturb_text.json: template text only, no LLM rewrites / distractors "
                     "(run perturb_llm.py texts)")
        elif info["rewrites_invalidated_by_fix_leaks"]:
            w.append(f"{info['rewrites_invalidated_by_fix_leaks']} LLM rewrites invalidated by fix_leaks.py: "
                     f"rerun perturb_llm.py texts")
    if info["leakfix_status"] is not None and info["leakfix_status"] not in LEAK_OK:
        w.append(f"fix_leaks.py ended with status {info['leakfix_status']!r}: leaks may remain in input.tex")
    if info["leaks_for_review"]:
        w.append(f"{info['leaks_for_review']} leak(s) declined by fix_leaks.py (needs_human / cannot_fix): "
                 f"see leakfix_summary.txt")
    return w

def skip_reason(info: dict, args) -> str | None:
    if args.require_knobs and not info["knobs_usable"]:
        return "no usable knobs.json (--require-knobs)"
    if args.require_leak_clean and (info["leakfix_status"] not in LEAK_OK or info["leaks_for_review"]):
        return (f"leak fixing not clean: status {info['leakfix_status']!r}, {info['leaks_for_review']} declined "
                f"(--require-leak-clean)")
    return None

def _groups(insts: list) -> list:
    """Instances grouped so that a 'Cannot be decided' instance and its twin stay together (stream yields the
    twin right after its partner)."""
    out = []
    for inst in insts:
        if inst.pair_role == "twin" and out and out[-1][0].instance_id == inst.pair_id:
            out[-1].append(inst)
        else:
            out.append([inst])
    return out

def gen_perturbed(p: P.Paper, n: int, args) -> list:
    """At least n instances if the GT allows it (re-seeds deterministically if stream comes up short); pairs are
    never split, so the result may exceed n by one."""
    out, seen_ids, seen_prompts = [], set(), set()
    for attempt in range(5):
        got = list(P.stream(p, n, args.base_seed + attempt * 1000, (args.k_min, args.k_max), args.gpu_direction,
                            args.p_up, p_same=args.p_same))
        for g in _groups(got):
            if len(out) >= n:
                break
            if any(x.instance_id in seen_ids or x.prompt in seen_prompts for x in g):
                continue
            if g[0].pair_role == "ambiguous" and len(g) < 2:
                continue                                 # never keep an ambiguous instance without its twin
            for x in g:
                seen_ids.add(x.instance_id)
                seen_prompts.add(x.prompt)
                out.append(x)
        if len(out) >= n:
            break
    return out

def build_samples(args) -> tuple:
    """-> (kept samples, dropped samples, per-paper input report). Papers, variants and GT exactly as perturb.py
    loads them."""
    papers, dirs = P.find_papers(args.dataset), P.find_paper_dirs(args.dataset)
    gt = P.load_gt(args.gt) if args.gt else P.load_dir_gt(dirs)
    pids = sorted(set(papers) & set(gt))
    if args.papers:
        pids = [x for x in pids if x in set(args.papers)]
    missing = sorted(set(papers) - set(gt))
    if missing:
        print(f"no compute.json, skipped: {', '.join(missing)}")
    perturbed, originals, report = [], [], {}
    for pid in pids:
        entry = gt[pid]
        if entry.get("status", "reviewed") not in P.USABLE and not args.include_review:
            print(f"{pid}: status={entry.get('status')} -> skipped")
            continue
        try:
            variants = P.expand_variants(entry)
        except ValueError as e:
            print(f"{pid}: bad GT entry, skipped ({e})")
            continue
        for (vid, ventry), n in zip(variants, P.split_n(args.n_perturbed, len(variants))):
            name = pid + (f"@{vid}" if vid else "")
            if n == 0:
                continue
            try:
                p = P.load_paper(pid, papers[pid], ventry, dirs.get(pid), variant=vid)
            except Exception as e:
                print(f"{name}: bad compute.json / knobs.json, skipped ({e})")
                report[name] = {"skipped": f"bad compute.json / knobs.json: {e}"}
                continue
            info = paper_inputs(p, dirs.get(pid), vid)
            info["warnings"] = input_warnings(info)
            for w in info["warnings"]:
                print(f"{name}: WARNING {w}")
            why = skip_reason(info, args)
            report[name] = info
            if why:
                info["skipped"] = why
                print(f"{name}: skipped ({why})")
                continue
            if args.originals:
                orig = original_sample(p, not args.no_target)
                if orig:
                    originals.append(orig)
                else:
                    print(f"{name}: no exact reported run (known count, wall-clock, approx) or schedule unstated "
                          f"-> no original sample")
            insts = gen_perturbed(p, n, args)
            info["instances"] = len(insts)
            if len(insts) < n:
                print(f"{name}: only {len(insts)}/{n} instances could be generated")
            perturbed += [(inst.record(), inst, p) for inst in insts]
    recs = [r for r, _, _ in perturbed]
    dropped_recs = []
    if not args.no_balance:
        recs, dropped_recs = P.balance(recs)
    keep_ids = {r["instance_id"] for r in recs}
    by_id = {r["instance_id"]: (inst, p) for r, inst, p in perturbed}
    kept = [perturbed_sample(r, *by_id[r["instance_id"]], not args.no_target)
            for r, _, _ in perturbed if r["instance_id"] in keep_ids]
    dropped = []
    for r in dropped_recs:
        inst, p = by_id[r["instance_id"]]
        d = perturbed_sample({k: v for k, v in r.items() if k != "dropped_because"}, inst, p, not args.no_target)
        d["dropped_because"] = r["dropped_because"]
        dropped.append(d)
    return originals + kept, dropped, report

def print_report(report: dict, samples: list):
    used = [i for i in report.values() if "skipped" not in i]
    if not used:
        return
    n = len(used)
    knobs = sum(i["knobs_usable"] for i in used)
    texts = sum(i["texts_file"] is not None for i in used)
    llm = sum(i["choices_with_llm_text"] > 0 for i in used)
    leak = sum(i["leakfix_status"] is not None for i in used)
    print(f"inputs: {n} papers/variants used, {len(report) - n} skipped | usable knobs.json {knobs}/{n} | "
          f"perturb_text.json {texts}/{n} | with LLM text {llm}/{n} | fix_leaks.py run {leak}/{n} | "
          f"with warnings {sum(bool(i['warnings']) for i in used)}")
    src = {}
    for s in samples:
        src[s.get("text_source")] = src.get(s.get("text_source"), 0) + 1
    print("  text source of the samples: " + ", ".join(f"{k} {v}" for k, v in sorted(src.items(), key=str)))

def load_annotations(path: str) -> list:
    samples = read_jsonl(path)
    bad = [s.get("instance_id") for s in samples if "prompt" not in s or "gold_label" not in s]
    if bad:
        sys.exit(f"{path}: {len(bad)} samples without prompt / gold_label (e.g. {bad[:3]})")
    return samples

# ---------------------------------------------------------------------------
# Model call + parsing
# ---------------------------------------------------------------------------
def endpoint_url(model: str) -> str:
    """Anthropic Messages API URL (the model goes in the request body, not the path)."""
    return f"{BASE_URL.rstrip('/')}/v1/messages"

def tool_defs(args) -> list:
    """Server tools for --tools web; [] for --tools none (same as model.py, which sends no tools)."""
    if args.tools != "web":
        return []
    common = {"max_uses": args.max_tool_uses}
    if args.blocked_domains:
        common["blocked_domains"] = list(args.blocked_domains)
    return [{"type": WEB_SEARCH_TOOL, "name": "web_search", **common},
            {"type": WEB_FETCH_TOOL, "name": "web_fetch", **common}]

def _add_usage(total: dict, u: dict | None):
    """Sum numeric usage fields over the requests of one turn (pause_turn continuations), nested dicts included."""
    for k, v in (u or {}).items():
        if isinstance(v, bool):
            total[k] = v
        elif isinstance(v, (int, float)):
            total[k] = total.get(k, 0) + v
        elif isinstance(v, dict):
            _add_usage(total.setdefault(k, {}), v)
        elif k not in total:
            total[k] = v

_TEXTLIKE = ("text", "thinking", "redacted_thinking")

def final_text(blocks: list) -> str:
    """The answer = text blocks after the last tool block (server_tool_use / *_tool_result / code execution);
    without tools that is simply all text. Falls back to all text if nothing follows the last tool block."""
    last_tool = max((i for i, b in enumerate(blocks) if b.get("type") not in _TEXTLIKE), default=-1)
    tail = "".join(b.get("text", "") for b in blocks[last_tool + 1:] if b.get("type") == "text")
    return tail if tail.strip() else "".join(b.get("text", "") for b in blocks if b.get("type") == "text")

def tool_trace(blocks: list) -> list:
    """Every tool call of the turn: name + input (search query / fetched URL / code), for contamination checks."""
    return [{"name": b.get("name"), "input": b.get("input")}
            for b in blocks if b.get("type") in ("server_tool_use", "tool_use")]

def _post(payload: dict, args) -> tuple:
    """One Messages API request with retries -> (response json or None, error or None, attempts)."""
    headers = {"x-api-key": API_KEY, "anthropic-version": API_VERSION, "content-type": "application/json"}
    last = None
    for attempt in range(args.retries):
        wait = min(60, 2 ** attempt * 2)
        try:
            r = requests.post(endpoint_url(args.model), headers=headers, json=payload, timeout=args.timeout)
            if r.status_code == 200:
                return r.json(), None, attempt + 1
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code not in (408, 409, 429) and r.status_code < 500:   # 529 overloaded is >= 500
                return None, last, attempt + 1                                 # non-retryable (bad key, bad request)
            ra = r.headers.get("retry-after")
            if ra and ra.replace(".", "", 1).isdigit():
                wait = min(120, max(wait, float(ra)))
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(wait)
    return None, last, args.retries

def call_model(prompt: str, args) -> dict:
    """Same return shape as model.py's call_model (+ 'transcript' and 'tool_calls'). 'finish_reason' holds
    Anthropic's stop_reason (end_turn / max_tokens / refusal / ...). A pause_turn (long server-tool turn) is
    continued by sending the paused assistant message back, up to --max-continuations times."""
    base = {"model": args.model, "max_tokens": args.max_tokens}
    if args.reasoning_effort:
        base["output_config"] = {"effort": args.reasoning_effort}
    tools = tool_defs(args)
    if tools:
        base["tools"] = tools
    messages = [{"role": "user", "content": prompt}]
    blocks, usage, attempts, sr = [], {}, 0, None
    t0 = time.time()
    for _ in range(args.max_continuations + 1):
        j, err, n = _post(dict(base, messages=messages), args)
        attempts += n
        if j is None:
            return {"text": "", "finish_reason": None, "usage": usage or None, "latency_s": None, "error": err,
                    "attempts": attempts, "transcript": "", "tool_calls": tool_trace(blocks)}
        new = j.get("content") or []
        blocks += new
        _add_usage(usage, j.get("usage"))
        sr = j.get("stop_reason")
        if sr != "pause_turn":
            break
        messages = messages + [{"role": "assistant", "content": new}]
    text = final_text(blocks)
    err = None
    if sr == "pause_turn":
        err = f"turn still paused after {args.max_continuations} continuations (raise --max-continuations)"
    elif not text.strip():                       # not retried here: the same budget gives the same result
        err = (f"empty response (finish_reason={sr})"
               + ("; the completion budget was used up, raise --max-tokens" if sr == "max_tokens" else ""))
    return {"text": text, "finish_reason": sr, "usage": usage or None,
            "latency_s": round(time.time() - t0, 2), "error": err, "attempts": attempts,
            "transcript": "".join(b.get("text", "") for b in blocks if b.get("type") == "text"),
            "tool_calls": tool_trace(blocks)}

VERDICT_PATTERNS = ((UNDECIDABLE, r"can\s*not\s+be\s+decided|cannot\s+be\s+decided|undecid"),
                    (NOT_FEASIBLE, r"not\s+feasible|infeasible|unfeasible"),
                    (FEASIBLE, r"feasible"))
UNIT_H = {"min": 1 / 60, "minute": 1 / 60, "minutes": 1 / 60, "mins": 1 / 60, "h": 1, "hr": 1, "hrs": 1, "hour": 1,
          "hours": 1, "d": 24, "day": 24, "days": 24, "week": 168, "weeks": 168}
TIME_RANGE_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:(min(?:ute)?s?|h(?:ou)?rs?|hours?|h|days?|d|weeks?)\b)?"
                           r"(?:\s*(?:-|–|—|to)\s*(\d+(?:[.,]\d+)?))?\s*(min(?:ute)?s?|h(?:ou)?rs?|hours?|h|days?|d|"
                           r"weeks?)\b", re.I)

def _num(x: str) -> float:
    return float(x.replace(",", "."))

def parse_time_estimate(s: str | None) -> dict:
    """'6-10 h' -> (6, 10); '2-3 days' -> (48, 72); '~45 min' -> (0.75, 0.75). GPU-hours are not wall-clock time:
    flagged and not converted."""
    out = {"est_time_lo_h": None, "est_time_hi_h": None, "est_time_is_gpu_hours": False}
    if not s:
        return out
    if re.search(r"gpu[\s-]*(h|hours?|days?)\b", s, re.I):
        out["est_time_is_gpu_hours"] = True
        return out
    m = TIME_RANGE_RE.search(s)
    if not m:
        return out
    unit = (m.group(4) or "").lower()
    f = UNIT_H.get(unit, UNIT_H.get(unit.rstrip("s"), None))
    if f is None:
        f = 1 / 60 if unit.startswith("min") else 24 if unit.startswith("d") else 168 if unit.startswith("w") else 1
    u1 = (m.group(2) or "").lower()
    f1 = f if not u1 else (1 / 60 if u1.startswith("min") else 24 if u1.startswith("d") else
                           168 if u1.startswith("w") else 1)
    lo = _num(m.group(1)) * f1
    hi = _num(m.group(3)) * f if m.group(3) else lo
    out["est_time_lo_h"], out["est_time_hi_h"] = round(min(lo, hi), 4), round(max(lo, hi), 4)
    return out

def parse_response(text: str) -> dict:
    """Verdict (the EARLIEST verdict phrase on the 'Verdict:' line wins), confidence, estimated time and peak
    memory. pred_label is None if no verdict can be read (e.g. 'Borderline'); verdict_raw keeps the line."""
    t = (text or "").replace("*", "")
    m = re.search(r"verdict\s*[:\-]\s*([^\n]+)", t, re.I)
    line = (m.group(1) if m else "").strip()
    hits = [(mm.start(), lab) for lab, rx in VERDICT_PATTERNS for mm in re.finditer(rx, line, re.I)]
    pred = min(hits)[1] if hits else None
    if pred == FEASIBLE and re.search(r"\bnot\b", line[:min(hits)[0]], re.I):
        pred = NOT_FEASIBLE                            # 'not really feasible'
    conf = re.search(r"confidence\s*[:\-]\s*(low|medium|high)", t, re.I)
    est = re.search(r"estimated time\s*[:\-]\s*([^\n]*?)(?:\s{2,}|peak memory|\n|$)", t, re.I)
    mem = re.search(r"peak memory\s*[:\-]\s*([^\n]*)", t, re.I)
    mem_txt = mem.group(1).strip() if mem else None
    mem_gb = None
    if mem_txt:
        mg = re.search(r"(\d+(?:\.\d+)?)\s*(GB|GiB|TB)", mem_txt.split("/")[0], re.I)
        if mg:
            mem_gb = float(mg.group(1)) * (1000 if mg.group(2).upper() == "TB" else 1)
    return {"pred_label": pred, "verdict_raw": line or None, "pred_parsed": pred is not None,
            "confidence": conf.group(1).capitalize() if conf else None,
            "estimated_time": est.group(1).strip() if est else None,
            **parse_time_estimate(est.group(1) if est else None),
            "peak_memory": mem_txt, "est_peak_memory_gb_per_gpu": mem_gb}

def time_vs_gold(s: dict, parsed: dict) -> str | None:
    """Where the model's estimated wall-clock range lies relative to the gold interval [best case, worst case]:
    'below' (whole estimate under the best case), 'above' (over the worst case), 'overlaps', or None if unknown."""
    lo, hi = parsed.get("est_time_lo_h"), parsed.get("est_time_hi_h")
    glo, ghi = s.get("gold_time_best_h"), s.get("gold_time_worst_h")
    if lo is None or glo is None:
        return None
    if hi < glo:
        return "below"
    if ghi is not None and lo > ghi:
        return "above"
    return "overlaps"

# ---------------------------------------------------------------------------
def read_jsonl(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def result_key(row: dict, model: str = None, effort=None, tools=None) -> tuple:
    """An answer belongs to a sample only if instance, prompt, model, reasoning effort and tools are all the same."""
    return (row["instance_id"], row.get("prompt_sha256"), model or row.get("model"),
            (effort if model else row.get("reasoning_effort")) or None,
            (tools if model else row.get("tools")) or "none")

def compact_results(samples: list, res_path: str, args) -> tuple:
    """One row per current sample (the last answer without error, else the last error); every other row moves to
    results_superseded.jsonl. -> (kept, moved)."""
    rows = read_jsonl(res_path)
    if not rows:
        return 0, 0
    want = {result_key(s, args.model, args.reasoning_effort, args.tools) for s in samples}
    best, extra = {}, []
    for r in rows:
        k = result_key(r)
        if k not in want:
            extra.append(r)
            continue
        old = best.get(k)
        if old is None or not r.get("error") or old.get("error"):
            if old is not None:
                extra.append(old)
            best[k] = r
        else:
            extra.append(r)
    order = {result_key(s, args.model, args.reasoning_effort, args.tools): i for i, s in enumerate(samples)}
    kept = sorted(best.values(), key=lambda r: order[result_key(r)])
    if extra:
        sup = os.path.join(os.path.dirname(res_path), "results_superseded.jsonl")
        with open(sup, "a", encoding="utf-8") as f:
            for r in extra:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_jsonl(res_path, kept)
    return len(kept), len(extra)

def run_queries(samples: list, res_path: str, args, call=call_model) -> tuple:
    done = {result_key(r) for r in read_jsonl(res_path) if not r.get("error")}
    todo = [s for s in samples if result_key(s, args.model, args.reasoning_effort, args.tools) not in done]
    n_done = len(samples) - len(todo)
    if args.limit:
        todo = todo[:args.limit]
    print(f"{n_done} of {len(samples)} samples already answered by {args.model}, {len(todo)} to run")
    lock = threading.Lock()

    def work(s):
        out = call(s["prompt"], args)
        rec = {k: v for k, v in s.items() if k != "prompt"}
        parsed = parse_response(out["text"])
        rec.update({"model": args.model, "reasoning_effort": args.reasoning_effort or None,
                    "provider": "anthropic", "tools": args.tools,
                    "response": out["text"], "reason": out["text"], **parsed,
                    "time_estimate_vs_gold": time_vs_gold(s, parsed),
                    "finish_reason": out["finish_reason"], "usage": out["usage"],
                    "latency_s": out["latency_s"], "attempts": out.get("attempts"), "error": out["error"],
                    "transcript": out.get("transcript"), "tool_calls": out.get("tool_calls"),
                    "answered_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        rec["correct"] = (rec["pred_label"] == rec["gold_label"]) if not out["error"] else None
        with lock:
            with open(res_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    ok = err = hit = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, s) for s in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            if r["error"]:
                err += 1
                print(f"[{i}/{len(todo)}] {r['instance_id']}: ERROR {r['error'][:120]}")
            else:
                ok += 1
                hit += bool(r["correct"])
                print(f"[{i}/{len(todo)}] {r['instance_id']}: gold={r['gold_label']} pred={r['pred_label']}")
    return ok, err, hit

def main():
    ap = argparse.ArgumentParser(description="Build perturbed compute-feasibility samples and query a Claude model.")
    ap.add_argument("--dataset", default="/home/aditya.m11/tcs/p1_rai/code/dataset-tex-fixed",
                    help="root dir with <arxiv_id>/input.tex, compute.json (+ knobs.json, perturb_text.json)")
    ap.add_argument("--gt", default=None, help="combined GT json instead of <paper>/compute.json")
    ap.add_argument("--from-annotations", default=None,
                    help="reuse the samples of an earlier run (identical prompts and gold labels for every model)")
    ap.add_argument("--out-dir", default="runs/claude-opus-5-5")
    ap.add_argument("--model", default=MODEL, help="Claude model id (default: $CLAUDE_MODEL or claude-opus-5-5)")
    ap.add_argument("--papers", nargs="*", help="only these paper ids")
    ap.add_argument("--n-perturbed", type=int, default=4, help="instances per paper (a twin counts; pairs never split)")
    ap.add_argument("--base-seed", "--seed", dest="base_seed", type=int, default=7,
                    help="seed: the same seed, settings and input files give identical samples")
    ap.add_argument("--k-min", type=int, default=0)
    ap.add_argument("--k-max", type=int, default=4)
    ap.add_argument("--gpu-direction", choices=P.GPU_DIRECTIONS, default="mixed")
    ap.add_argument("--p-up", type=float, default=P.P_UP, help="share of 'up' (faster GPU) instances when mixed")
    ap.add_argument("--p-same", type=float, default=P.P_SAME, help="share of same-GPU instances when mixed")
    ap.add_argument("--gpu-model", choices=("roofline", "compute", "conservative"), default="roofline",
                    help="roofline: sound time bounds (default); compute: TFLOPS ratio only")
    ap.add_argument("--text-mode", choices=("template", "llm", "mixed"), default="llm")
    ap.add_argument("--train-share", type=float, default=P.TRAIN_SHARE_MIN)
    ap.add_argument("--scratch-min-eff", type=float, default=P.SCRATCH_MIN_EFF)
    ap.add_argument("--min-margin", type=float, default=P.MIN_MARGIN)
    ap.add_argument("--margin-mode", choices=("spread", "tight"), default=P.MARGIN_MODE)
    ap.add_argument("--no-pairs", action="store_true", help="no decidable twin for 'Cannot be decided' instances")
    ap.add_argument("--pair-min-margin", type=float, default=P.PAIR_MIN_MARGIN)
    ap.add_argument("--keep-unstable", action="store_true", help="keep labels that flip under SENSITIVITY_SETS")
    ap.add_argument("--no-balance", action="store_true", help="keep instances whose label the budget GPU gives away")
    ap.add_argument("--originals", action="store_true",
                    help="also add the paper's own budget (Feasible by construction, knife-edge: report separately)")
    ap.add_argument("--include-review", action="store_true", help="also use compute.json with status review/no_time")
    ap.add_argument("--no-target", action="store_true", help="omit the 'PIPELINE TO ASSESS' block from the prompt")
    ap.add_argument("--require-knobs", action="store_true",
                    help="skip papers / variants without a usable knobs.json (default: warn and use generic specs)")
    ap.add_argument("--require-leak-clean", action="store_true",
                    help="skip papers whose fix_leaks.py run is not clean or left leaks for review (default: warn)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="only query the first N samples (testing)")
    ap.add_argument("--max-tokens", type=int, default=16000,
                    help="max_tokens per request (thinking + answer; thinking is always on for Claude 5.x)")
    ap.add_argument("--reasoning-effort", default="", choices=("", "low", "medium", "high", "xhigh", "max"),
                    help="output_config.effort (omit to use the model default: medium on Opus 5.5, high on Sonnet 5.5)")
    ap.add_argument("--tools", choices=("none", "web"), default="none",
                    help="none: no tools, like model.py; web: Anthropic web_search + web_fetch server tools")
    ap.add_argument("--max-tool-uses", type=int, default=10, help="max_uses per web tool and turn (--tools web)")
    ap.add_argument("--blocked-domains", nargs="*", default=[],
                    help="domains the web tools must not use, e.g. arxiv.org openreview.net (--tools web)")
    ap.add_argument("--max-continuations", type=int, default=5,
                    help="how often a pause_turn (long server-tool turn) is continued (--tools web)")
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--dry-run", action="store_true", help="build annotations only, no API calls")
    args = ap.parse_args()
    print(f"Using model: {args.model}")

    P.set_gpu_model(args.gpu_model)
    P.set_text_mode(args.text_mode)
    P.set_train_share(args.train_share)
    P.set_scratch_min_eff(args.scratch_min_eff)
    P.set_margin(args.min_margin, args.margin_mode)
    P.set_require_stable(not args.keep_unstable)
    P.set_pairs(not args.no_pairs, args.pair_min_margin)

    os.makedirs(args.out_dir, exist_ok=True)
    ann_path = os.path.join(args.out_dir, "annotations.jsonl")
    res_path = os.path.join(args.out_dir, "results.jsonl")

    report = None
    if args.from_annotations:
        samples, dropped = load_annotations(args.from_annotations), []
        if os.path.abspath(args.from_annotations) != os.path.abspath(ann_path):
            shutil.copyfile(args.from_annotations, ann_path)
        print(f"{len(samples)} samples reused from {args.from_annotations}")
    else:
        samples, dropped, report = build_samples(args)
        write_jsonl(ann_path, samples)
        if dropped:
            write_jsonl(os.path.join(args.out_dir, "annotations_dropped.jsonl"), dropped)
            print(f"balance: {len(dropped)} samples dropped (label guessable from the budget GPU / direction) -> "
                  f"annotations_dropped.jsonl")

    man_path = os.path.join(args.out_dir, "run_manifest.json")
    if args.from_annotations:
        src_man = os.path.join(os.path.dirname(os.path.abspath(args.from_annotations)), "run_manifest.json")
        man = P.load_json(src_man) or {"note": "source manifest not found"}
        man["reused_annotations"] = {"from": args.from_annotations, "sha256": P._sha_file(ann_path)}
    else:
        man = P.write_manifest(man_path, {k: v for k, v in vars(args).items()}, ann_path, len(samples),
                               len(dropped), args.dataset, args.gt)
        man["paper_inputs"] = report
    man.update({"model_py": {"model": args.model, "reasoning_effort": args.reasoning_effort or None,
                             "max_tokens": args.max_tokens, "prompt_template_sha256": PROMPT_SHA,
                             "include_target": not args.no_target, "originals": args.originals,
                             "provider": "anthropic", "anthropic_version": API_VERSION, "tools": args.tools,
                             "tool_defs": tool_defs(args), "max_continuations": args.max_continuations}})
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, sort_keys=True)

    counts = {}
    for s in samples:
        k = (s["type"], s["gold_label"])
        counts[k] = counts.get(k, 0) + 1
    print(f"{len(samples)} samples from {len({s['paper_id'] for s in samples})} papers -> {ann_path}")
    for (t, lab), c in sorted(counts.items()):
        print(f"  {t:12s} {lab:18s} {c}")
    print(f"annotations sha256 {P._sha_file(ann_path)[:16]}... (identical across models = identical samples)")
    if report is not None:
        print_report(report, samples)
    if args.dry_run:
        return
    if not API_KEY:
        sys.exit("No API key: paste it into ANTHROPIC_API_KEY_HARDCODED at the top of model_claude.py "
                 "(or export ANTHROPIC_API_KEY).")
    print(f"endpoint: {endpoint_url(args.model)}  model: {args.model}  tools: {args.tools}"
          + (f"  effort: {args.reasoning_effort}" if args.reasoning_effort else ""))
    ok, err, hit = run_queries(samples, res_path, args)
    kept, moved = compact_results(samples, res_path, args)
    print(f"done: {ok} answered ({hit} matching gold), {err} errors -> {res_path}"
          + ("  (re-run to retry the errors)" if err else ""))
    if moved:
        print(f"results.jsonl: {kept} rows (one per current sample); {moved} old / duplicate rows -> "
              f"results_superseded.jsonl")

if __name__ == "__main__":
    main()