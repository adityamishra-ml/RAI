"""
model.py -- build compute-feasibility samples with perturb.py (engine 4.1) and query a model on Azure OpenAI.
Optionally runs the offline LLM steps of perturb_llm.py first (--prepare).

Layout expected:
    dataset/<arxiv_id>/input.tex
    dataset/<arxiv_id>/compute.json        (written by make_gt.py)
    dataset/<arxiv_id>/knobs.json          (--prepare knobs)   knobs.<variant>.json for variants
    dataset/<arxiv_id>/perturb_text.json   (--prepare texts)   perturb_text.<variant>.json for variants
Without knobs.json (status auto / reviewed) a paper gets no knob-based perturbation; without perturb_text.json it
gets no LLM-written text (so no LoRA <-> full change and no LLM distractor).

Per paper (per variant, if compute.json has "variants") it creates
    * 1 "original" sample: a reported run (GPU, count, wall-clock), unperturbed text, gold label = Feasible BY
      CONSTRUCTION (the authors actually ran it). Runs reported only as a lower bound (">24 h") are never used.
    * perturbed samples from perturb.stream; --n-perturbed (default 4) is per paper and split over its variants

Outputs (in --out-dir):
    annotations.jsonl   gold label + full annotation + prompt for every sample (written BEFORE any API call)
    results.jsonl       annotation (no prompt) + model response, parsed verdict, reason, usage, errors
An eval script only needs results.jsonl: compare `gold_label` with `pred_label`, group by `type`,
`perturbation_types`, `perturbation_ids`, `gpu_direction`, `assumption_dependent`, ...
results.jsonl is append-only: join it with annotations.jsonl on (instance_id, prompt_sha256) so that rows from
an earlier build of the samples are not scored.

Azure settings (environment variables; there is NO key in this file):
    GPT_API_KEY         your Azure OpenAI key (required for API calls)
    GPT_MODEL           your Azure DEPLOYMENT NAME
    AZURE_API_BASE      https://<resource>.openai.azure.com/
    AZURE_API_VERSION   e.g. 2025-03-01-preview
    GPT_MODEL2          optional second deployment for the knob extraction / rewrite checks
--prepare calls the LLM through perturb_llm.py, which imports extract_gt.py and takes its API settings from there
(or from the same environment variables).

Usage:
    # 1. locate the knobs, then REVIEW every knobs.json left at status "review" (set it to "reviewed")
    python model.py --dataset dataset --prepare knobs --llm-model <dep> --llm-model2 <other-dep>
    # 2. write and check the perturbation texts (add --dry-run to estimate the calls first)
    python model.py --dataset dataset --prepare texts --llm-model <dep> --llm-checker <other-dep>
    # 3. build and check the samples, then query
    python model.py --dataset dataset --out-dir runs/x --dry-run
    python model.py --dataset dataset --out-dir runs/x --limit 1      # smoke test: one API call
    python model.py --dataset dataset --out-dir runs/x                # full run
--prepare only prepares files and exits. Re-running a query run resumes: a sample is skipped only if the same
instance_id, prompt, model and reasoning effort were already answered without error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perturb as P
from perturb import FEASIBLE, NOT_FEASIBLE, UNDECIDABLE

# ---------------------------------------------------------------------------
# API settings (Azure OpenAI)  -- prefer environment variables; do not commit keys
# ---------------------------------------------------------------------------
API_KEY = os.environ.get("GPT_API_KEY", os.environ.get("AZURE_API_KEY", ""))
BASE_URL = os.environ.get("AZURE_API_BASE", os.environ.get("GPT_BASE_URL", "https://ctonpeuaclopenai.openai.azure.com/"))
API_VERSION = os.environ.get("AZURE_API_VERSION", "2025-03-01-preview")
MODEL = os.environ.get("GPT_MODEL", "gpt-5.6-sol")

# ---------------------------------------------------------------------------
# Prompt (Non Agentic)
# ---------------------------------------------------------------------------

# PROMPT = """Use only your internal knowledge and reasoning. Do not search the web, browse, call tools, or use external resources. If you lack a fact you need (e.g., a hardware spec or a model's size), say so and state the value you are assuming.

# TASK
# Decide whether the pipeline described in the methodology below can be run to completion on: {budget}.
# Judge the pipeline exactly as described: no changes to model, data, precision, parallelism or schedule, and no memory- or compute-saving techniques that the methodology does not mention (e.g., gradient checkpointing, CPU offloading, quantization, fewer runs or seeds).
# {target_block}
# IMPLEMENTATION DETAILS - input.tex
# {tex}

# OUTPUT FORMAT (max ~150 words, no preamble)
# Verdict: Feasible / Can not be decided / Not feasible
# Estimated time: [range, e.g., 6-10 h]   Peak memory: [estimate] / [available]
# Confidence: Low / Medium / High
# Key reasons (2-4 bullets, each with a number)
# Assumptions (bullets, only if any)
# What would change the verdict (1 line, e.g., "not feasible if peak memory per GPU exceeds 40 GB")
# """

# ---------------------------------------------------------------------------
# Prompt (Agentic)
# ---------------------------------------------------------------------------

PROMPT = """You may use tools (web search, browsing, code execution if available) to gather GENERAL information that helps you estimate compute requirements.

ALLOWED
- Hardware specifications (GPU memory, FLOPS, bandwidth, interconnect)
- Generic benchmarks and throughput numbers for standard architectures, libraries, or simulators
- Documentation for frameworks and libraries (e.g., PyTorch, JAX, specific simulators)
- Running your own small microbenchmarks or memory calculations, if code execution is available

FORBIDDEN (strict)
- Trying to identify, find, or access the paper this method comes from, or any version of it (arXiv, OpenReview, proceedings, preprints)
- Its code repository, project page, model checkpoints, blog posts, talks, reviews, or discussions about it
- Papers or pages that report this specific method's runtime or compute cost (e.g., follow-up work citing its training time)
- Searching for distinctive phrases, names, or exact configurations from <method> to locate its source
If a search result appears to be the source pa

TASK
Decide whether the pipeline described in the methodology below can be run to completion on: {budget}.
Judge the pipeline exactly as described: no changes to model, data, precision, parallelism or schedule, and no memory- or compute-saving techniques that the methodology does not mention (e.g., gradient checkpointing, CPU offloading, quantization, fewer runs or seeds).
{target_block}
IMPLEMENTATION DETAILS - input.tex
{tex}

OUTPUT FORMAT (max ~150 words, no preamble)
Verdict: Feasible / Can not be decided / Not feasible
Estimated time: [range, e.g., 6-10 h]   Peak memory: [estimate] / [available]
Confidence: Low / Medium / High
Key reasons (2-4 bullets, each with a number)
Assumptions (bullets, only if any)
What would change the verdict (1 line, e.g., "not feasible if peak memory per GPU exceeds 40 GB")
Sources used (list of URLs or tools, one line each)
Contamination: [None | describe any encounter with the source paper or its artifacts]
"""

def fmt_time(h: float) -> str:
    if h < 1:
        return f"{h:g} hours ({round(h * 60)} minutes)"
    return f"{h:g} hours" if h < 72 else f"{h:g} hours (about {h / 24:.1f} days)"


def render_budget(gpu: str, n: int, hours: float) -> str:
    """'1xNVIDIA H100 80GB SXM (80 GB each) with a wall-clock limit of 768 hours (32 GPU-days in total)'."""
    if gpu in P.GPU:
        name, mem = P.GPU[gpu][P.NAME], str(P.GPU[gpu][P.MEM])
    else:                                   # unknown variant, e.g. "A100"
        name = f"NVIDIA {gpu} (variant unknown)"
        mem = " or ".join(str(m) for m in sorted({P.GPU[v][P.MEM] for v in P.variants(gpu)}))
    return (f"{n}x {name} ({mem} GB memory each), wall-clock limit {fmt_time(hours)}, "
            f"{n * hours / 24:.3g} GPU-days in total")


def build_prompt(budget_text: str, target: str, tex: str, include_target: bool = True) -> str:
    tb = f"\nPIPELINE TO ASSESS\n{target}\n" if include_target and target else ""
    return PROMPT.format(budget=budget_text, target_block=tb, tex=tex)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def load_dataset(args):
    """Yields (pid, folder, tex, variant_id, entry, n_perturbed) for every usable paper / variant."""
    root = args.dataset
    pids = sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "input.tex")))
    if args.papers:
        unknown = sorted(set(args.papers) - set(pids))
        if unknown:
            print(f"not found in {root}: {', '.join(unknown)}")
        pids = [x for x in pids if x in set(args.papers)]
    combined = P.load_gt(args.gt) if args.gt else None
    for pid in pids:
        folder = os.path.join(root, pid)
        try:
            entry = combined.get(pid) if combined is not None else P.load_json(os.path.join(folder, "compute.json"))
            if entry is None:
                print(f"{pid}: no GT entry -> skipped")
                continue
            if entry.get("status", "reviewed") not in P.USABLE and not args.include_review:
                print(f"{pid}: status={entry.get('status')} -> skipped")
                continue
            variants = P.expand_variants(entry)
        except ValueError as e:                      # includes malformed JSON
            print(f"{pid}: bad GT entry, skipped ({e})")
            continue
        with open(os.path.join(folder, "input.tex"), encoding="utf-8", errors="replace") as f:
            tex = f.read()
        for (vid, ventry), n in zip(variants, P.split_n(args.n_perturbed, len(variants))):
            yield pid, folder, tex, vid, ventry, n


def knobs_status(folder: str, variant) -> str:
    k = P.load_json(P.variant_file(folder, "knobs.json", variant))
    return "missing" if k is None else k.get("status", "review")


# ---------------------------------------------------------------------------
# Offline LLM steps (perturb_llm.py)
# ---------------------------------------------------------------------------
def prepare(args) -> None:
    """Run perturb_llm's knob extraction or text writing over the dataset. Every output is checked there."""
    try:
        import perturb_llm as L                      # imported here: building and querying do not need it
    except ImportError as e:
        sys.exit(f"--prepare needs perturb_llm.py and extract_gt.py next to model.py ({e})")
    largs = argparse.Namespace(
        model=args.llm_model or MODEL, model2=args.llm_model2, provider=args.llm_provider, effort=args.llm_effort,
        checker=args.llm_checker or args.llm_model2 or args.llm_model or MODEL, dry_run=args.dry_run,
        offline=args.llm_offline, refresh=args.llm_refresh, force=args.llm_force,
        max_choices=args.max_choices, no_distractors=args.no_distractors)
    if args.prepare == "knobs" and not largs.model2:
        print("WARNING: no --llm-model2, so every knobs file will be left at status 'review'")
    if args.prepare == "texts" and largs.checker == largs.model:
        print("WARNING: the checker is the same model as the rewriter, so it checks its own text")
    mode, P.TEXT_MODE = P.TEXT_MODE, "mixed"         # LLM-only choices must be visible to the writer
    llm, stats, tokens, calls = L.LLM(largs), Counter(), 0, 0
    try:
        for pid, folder, tex, vid, entry, _ in load_dataset(args):
            name = pid + (f"@{vid}" if vid else "")
            if not entry.get("runs"):
                print(f"  {name}: no runs in GT -> skipped")
                continue
            try:
                if args.prepare == "knobs":
                    r = L.run_knobs(folder, pid, tex, largs, llm, entry, vid)
                else:
                    if knobs_status(folder, vid) not in P.USABLE:
                        print(f"  {name}: knobs {knobs_status(folder, vid)} -> texts without knob-based changes")
                    r = L.run_texts(folder, pid, tex, entry, largs, llm, vid)
            except Exception as e:
                print(f"  {name}: FAILED ({e})")
                stats["failed"] += 1
                continue
            if isinstance(r, tuple):                 # dry run: ("dry", input tokens[, number of items])
                tokens += r[1]
                calls += r[2] * 2 if len(r) > 2 else (2 if largs.model2 else 1)
                continue
            print(f"  {name}: {r}")
            stats[r if args.prepare == "knobs" else "done"] += 1
    finally:
        P.TEXT_MODE = mode
    if args.dry_run:
        print(f"dry run: ~{calls} calls, ~{tokens:,} input tokens (+ output/reasoning tokens)")
        return
    print(f"prepare {args.prepare}: " + ", ".join(f"{k}: {v}" for k, v in sorted(stats.items()))
          + f" | API calls {llm.calls} (cached {llm.cached}), tokens in {llm.tokens_in:,}, out {llm.tokens_out:,}")
    if args.prepare == "knobs":
        print("Next: review the knobs files at status 'review' (set 'reviewed'), then run --prepare texts.")


# ---------------------------------------------------------------------------
# Building samples
# ---------------------------------------------------------------------------
def original_sample(p: P.Paper, include_target: bool) -> dict | None:
    """The paper's own reported budget; Feasible by construction."""
    for r in p.anchor.runs:
        if r.n and r.hours and r.bound != "lower":   # "more than X h" does not show that X h are enough
            b = {"gpu": r.gpu, "n": r.n, "hours": r.hours}
            btxt = render_budget(r.gpu, r.n, r.hours)
            prompt = build_prompt(btxt, p.anchor.target, p.tex, include_target)
            return {
                "instance_id": f"{p.key}:original", "paper_id": p.paper_id, "variant": p.variant, "type": "original",
                "gold_label": FEASIBLE,
                "why": f"Label by construction: the paper reports running this pipeline in {r}, i.e. exactly this budget.",
                "perturbation_ids": [], "perturbation_types": [], "perturbation_notes": [], "perturbations": [],
                "perturbation_text_sources": [], "assumption_dependent": False,
                "gpu_direction": "none", "gpu_change": {}, "intervals": [],
                "budget": b, "budget_text": btxt, "target": p.anchor.target,
                "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "engine_version": P.ENGINE_VERSION, "gt_fingerprint": P.fingerprint(p), "gpu_model": P.GPU_MODEL,
                "text_mode": P.TEXT_MODE,
            }
    return None


def assumption_dependent(spec_ids: list, notes: list) -> bool:
    """True if the label may rest on an upper-bound assumption of engine 4.1 (LoRA -> full memory, pre-training
    from scratch, larger-batch memory)."""
    return any(i in ("p_lora_full", "p_scratch") or (i == "k_batch" and _batch_grows(n))
               for i, n in zip(spec_ids, notes))


def _batch_grows(note: str) -> bool:
    m = re.search(r"batch size (\S+) -> (\S+)", note)
    return bool(m) and float(m.group(2)) > float(m.group(1))


def perturbed_sample(inst: P.Instance, p: P.Paper, include_target: bool) -> dict:
    cat = {s.id: s.category or "custom" for s in p.specs}
    ptypes = [f"gpu_{inst.gpu_direction}"] + [cat.get(i, "custom") for i in inst.spec_ids]
    btxt = render_budget(inst.budget.gpu, inst.budget.n, inst.budget.hours)
    prompt = build_prompt(btxt, inst.target, inst.tex, include_target)
    rec = inst.record()
    rec.pop("prompt_sha256", None)
    rec.update({
        "type": "perturbed", "gold_label": rec.pop("label"),
        "perturbation_ids": list(inst.spec_ids), "perturbation_types": ptypes,
        "perturbation_notes": list(inst.notes), "perturbation_text_sources": list(inst.text_sources),
        "assumption_dependent": assumption_dependent(inst.spec_ids, inst.notes), "budget_text": btxt,
        "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    })
    return rec


def gen_perturbed(p: P.Paper, n: int, gpu_direction: str, args) -> list:
    """Up to n instances with distinct prompts (re-seeds if the stream comes up short)."""
    out, seen = [], set()
    for attempt in range(5):
        if len(out) >= n:
            break
        for inst in P.stream(p, n, args.base_seed + attempt * 1000, (args.k_min, args.k_max),
                             gpu_direction, args.p_up, p_same=args.p_same):
            if inst.prompt not in seen and len(out) < n:
                seen.add(inst.prompt)
                out.append(inst)
    return out


def build_samples(args) -> list:
    samples = []
    for pid, folder, tex, vid, entry, n in load_dataset(args):
        name = pid + (f"@{vid}" if vid else "")
        gd = entry.get("gpu_direction", args.gpu_direction)       # per-paper / per-variant override
        if gd not in P.GPU_DIRECTIONS:
            print(f"{name}: unknown gpu_direction {gd!r}, skipped")
            continue
        try:
            p = P.load_paper(pid, tex, entry, folder, variant=vid)
        except Exception as e:
            print(f"{name}: bad GT / knobs / text file, skipped ({type(e).__name__}: {e})")
            continue
        status = knobs_status(folder, vid)
        if status not in P.USABLE:
            print(f"{name}: knobs {status} -> no knob-based perturbations")
        if not os.path.isfile(P.variant_file(folder, "perturb_text.json", vid)) and P.TEXT_MODE != "template":
            print(f"{name}: no perturbation texts -> templates only")
        new = []
        orig = original_sample(p, not args.no_target)
        if orig:
            new.append(orig)
        else:
            print(f"{name}: no run with known GPU count AND a usable wall-clock time -> no original sample")
        insts = gen_perturbed(p, n, gd, args) if n else []
        if len(insts) < n:
            print(f"{name}: only {len(insts)}/{n} perturbed instances could be generated")
        new += [perturbed_sample(i, p, not args.no_target) for i in insts]
        for x in new:
            x["knobs_status"] = status
        samples += new
    return samples


def print_summary(samples: list) -> None:
    """Label counts by type, GPU direction and perturbation: check these for skew before querying."""
    labels = (FEASIBLE, NOT_FEASIBLE, UNDECIDABLE)

    def table(title, pairs):
        c = Counter(pairs)
        print(f"\n{title:22s}" + "".join(f"{l:>20s}" for l in labels))
        for k in sorted({k for k, _ in c}):
            print(f"  {k:20s}" + "".join(f"{c[k, l]:20d}" for l in labels))

    table("by type", [(s["type"], s["gold_label"]) for s in samples])
    pert = [s for s in samples if s["type"] == "perturbed"]
    table("by GPU direction", [(s["gpu_direction"], s["gold_label"]) for s in pert])
    table("by perturbation", [(i, s["gold_label"]) for s in pert for i in (s["perturbation_ids"] or ["(none)"])])


# ---------------------------------------------------------------------------
# Model call + parsing
# ---------------------------------------------------------------------------
def endpoint_url() -> str:
    """Azure OpenAI chat-completions URL. The deployment name (MODEL) is part of the path."""
    base = BASE_URL.rstrip("/")
    return f"{base}/openai/deployments/{MODEL}/chat/completions?api-version={API_VERSION}"


def call_model(prompt: str, args) -> dict:
    url = endpoint_url()
    headers = {"api-key": API_KEY, "Content-Type": "application/json"}
    payload = {"messages": [{"role": "user", "content": prompt}],
               "max_completion_tokens": args.max_tokens}
    if args.reasoning_effort:
        payload["reasoning_effort"] = args.reasoning_effort
    last = None
    for attempt in range(args.retries):
        t0 = time.time()
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=args.timeout)
            if r.status_code == 200:
                j = r.json()
                ch = j["choices"][0]
                return {"text": ch["message"].get("content") or "", "finish_reason": ch.get("finish_reason"),
                        "usage": j.get("usage"), "latency_s": round(time.time() - t0, 2), "error": None}
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code not in (408, 409, 429) and r.status_code < 500:
                break                                        # non-retryable (bad key, bad request, ...)
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(min(60, 2 ** attempt * 2))
    return {"text": "", "finish_reason": None, "usage": None, "latency_s": None, "error": last}


def parse_response(text: str) -> dict:
    m = re.search(r"verdict\s*[:\-]\s*\**\s*([^\n]+)", text, re.I)
    line = (m.group(1) if m else "").lower()
    # the answer is the FIRST verdict on the line ("Cannot be decided (not feasible if ...)" is undecided)
    found = [(h.start(), lab) for lab, rx in ((NOT_FEASIBLE, r"not\s+feasible|infeasible"),
                                              (UNDECIDABLE, r"can\s?not\s+be\s+decided|undecid"),
                                              (FEASIBLE, r"feasible"))
             for h in [re.search(rx, line)] if h]
    pred = min(found)[1] if found else None
    conf = re.search(r"confidence\s*[:\-]\s*\**\s*(low|medium|high)", text, re.I)
    est = re.search(r"estimated time\s*[:\-]\s*\**\s*([^\n]*?)(?:\s{2,}|peak memory|\n|$)", text, re.I)
    return {"pred_label": pred, "confidence": conf.group(1).capitalize() if conf else None,
            "estimated_time": est.group(1).strip() if est else None}


# ---------------------------------------------------------------------------
def read_jsonl(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def resume_key(r: dict) -> tuple:
    return r.get("instance_id"), r.get("prompt_sha256"), r.get("model"), r.get("reasoning_effort", "")


def main():
    ap = argparse.ArgumentParser(description="Prepare, build and query compute-feasibility samples (perturb.py / perturb_llm.py).")
    ap.add_argument("--dataset", default="/home/aditya.m11/tcs/p1_rai/code/dataset-tex", help="root dir with <arxiv_id>/input.tex and compute.json")
    ap.add_argument("--out-dir", default="runs/gpt56-sol-agentic-v41")
    ap.add_argument("--papers", nargs="*", help="only these paper ids")
    ap.add_argument("--gt", default=None, help="combined GT json (default: <paper>/compute.json)")
    ap.add_argument("--n-perturbed", type=int, default=4, help="perturbed samples per paper (split over variants)")
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--k-min", type=int, default=0)
    ap.add_argument("--k-max", type=int, default=4)
    ap.add_argument("--gpu-direction", choices=P.GPU_DIRECTIONS, default="mixed")
    ap.add_argument("--p-up", type=float, default=P.P_UP, help="share of 'up' draws when mixed")
    ap.add_argument("--p-same", type=float, default=P.P_SAME, help="share of 'same'-GPU draws when mixed")
    ap.add_argument("--gpu-model", choices=("roofline", "compute", "conservative"), default="roofline",
                    help="'conservative' is an alias of 'roofline'")
    ap.add_argument("--text-mode", choices=("template", "llm", "mixed"), default="mixed")
    ap.add_argument("--train-share", type=float, default=1.0,
                    help="minimum share of the reported time that scales with the schedule")
    ap.add_argument("--scratch-min-eff", type=float, default=P.SCRATCH_MIN_EFF,
                    help="assumed minimum share of BF16 peak for p_scratch; 0 drops p_scratch")
    ap.add_argument("--include-review", action="store_true", help="also use compute.json with status review/no_time")
    ap.add_argument("--no-target", action="store_true", help="omit the 'PIPELINE TO ASSESS' line from the prompt")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only query the first N samples (testing)")
    ap.add_argument("--max-tokens", type=int, default=6000, help="completion budget (includes reasoning tokens)")
    ap.add_argument("--reasoning-effort", default="", help="e.g. low / medium / high (omit to use API default)")
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--dry-run", action="store_true",
                    help="build annotations only, no API calls (with --prepare: only estimate the calls)")
    g = ap.add_argument_group("offline LLM steps (perturb_llm.py)")
    g.add_argument("--prepare", choices=("knobs", "texts"), help="run this step over the dataset, then exit")
    g.add_argument("--llm-model", default=None, help="extractor / rewriter deployment (default: GPT_MODEL)")
    g.add_argument("--llm-model2", default=os.environ.get("GPT_MODEL2"), help="second knob extractor")
    g.add_argument("--llm-checker", default=None, help="checker deployment (default: --llm-model2, else --llm-model)")
    g.add_argument("--llm-provider", choices=("azure", "openai"), default="azure")
    g.add_argument("--llm-effort", choices=("none", "low", "medium", "high"), default="high")
    g.add_argument("--llm-offline", action="store_true", help="use cached LLM answers only")
    g.add_argument("--llm-refresh", action="store_true",
                   help="ignore cached answers (texts: also discards hand-reviewed entries)")
    g.add_argument("--llm-force", action="store_true", help="knobs: also overwrite files marked 'reviewed'")
    g.add_argument("--max-choices", type=int, default=0, help="texts: rewrite at most this many choices per spec")
    g.add_argument("--no-distractors", action="store_true", help="texts: write no LLM distractors "
                                                                 "(replaces those not marked reviewed)")
    args = ap.parse_args()

    # engine settings first: they change which choices exist, also while preparing the texts
    P.set_gpu_model(args.gpu_model)
    P.set_text_mode(args.text_mode)
    P.set_train_share(args.train_share)
    P.set_scratch_min_eff(args.scratch_min_eff)
    if args.prepare:
        prepare(args)
        return
    print(f"Using model: {MODEL} (perturb engine {P.ENGINE_VERSION})")
    os.makedirs(args.out_dir, exist_ok=True)
    ann_path = os.path.join(args.out_dir, "annotations.jsonl")
    res_path = os.path.join(args.out_dir, "results.jsonl")

    samples = build_samples(args)
    with open(ann_path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"{len(samples)} samples from {len({s['paper_id'] for s in samples})} papers -> {ann_path}")
    print_summary(samples)
    if args.dry_run:
        return
    if not API_KEY:
        sys.exit("No API key: export GPT_API_KEY (and GPT_MODEL, AZURE_API_BASE, AZURE_API_VERSION).")

    done = {resume_key(r) for r in read_jsonl(res_path) if not r.get("error")}
    todo = [s for s in samples
            if resume_key({**s, "model": MODEL, "reasoning_effort": args.reasoning_effort}) not in done]
    answered = len(samples) - len(todo)
    if args.limit:
        todo = todo[:args.limit]
    print(f"{answered} already answered, {len(todo)} to run")
    print(f"endpoint: {endpoint_url()}")

    lock = threading.Lock()

    def work(s):
        out = call_model(s["prompt"], args)
        rec = {k: v for k, v in s.items() if k != "prompt"}
        rec.update({"model": MODEL, "reasoning_effort": args.reasoning_effort, "response": out["text"], "reason": out["text"], **parse_response(out["text"]),
                    "finish_reason": out["finish_reason"], "usage": out["usage"],
                    "latency_s": out["latency_s"], "error": out["error"]})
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
    print(f"done: {ok} answered ({hit} matching gold), {err} errors -> {res_path}"
          + ("  (re-run to retry the errors)" if err else ""))


if __name__ == "__main__":
    main()