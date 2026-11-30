"""
model.py -- build compute-feasibility samples from perturb.py and query GPT-5.4 (Azure OpenAI) on them.

Layout expected:
    dataset/<arxiv_id>/input.tex
    dataset/<arxiv_id>/compute.json        (written by make_gt.py)

Per paper it creates
    * 1 "original" sample: the paper's own reported run (GPU, count, wall-clock), unperturbed text,
      gold label = Feasible BY CONSTRUCTION (the authors actually ran it)
    * >= N perturbed samples (default 4) from perturb.stream (budget / text perturbations, GPU up/down)

Outputs (in --out-dir):
    annotations.jsonl   gold label + full annotation + prompt for every sample (written BEFORE any API call)
    results.jsonl       annotation (no prompt) + model response, parsed verdict, reason, usage, errors
An eval script only needs results.jsonl: compare `gold_label` with `pred_label`, group by `type`,
`perturbation_types`, `perturbation_ids`, `gpu_direction`, ...

Azure settings (environment variables):
    GPT_API_KEY         your Azure OpenAI key
    GPT_MODEL           your Azure DEPLOYMENT NAME
    AZURE_API_BASE      https://<resource>.openai.azure.com/
    AZURE_API_VERSION   e.g. 2025-03-01-preview

Usage:
    python model.py --dataset dataset --out-dir runs/gpt54 --limit 1      # smoke test: one API call
    python model.py --dataset dataset --out-dir runs/gpt54                # full run
    python model.py --dataset dataset --dry-run                           # only build annotations, no API calls
Re-running resumes: samples already answered without error are skipped.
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
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perturb as P
from perturb import FEASIBLE, NOT_FEASIBLE, UNDECIDABLE

# ---------------------------------------------------------------------------
# API settings (Azure OpenAI)  -- prefer environment variables; do not commit keys
# ---------------------------------------------------------------------------
API_KEY = os.environ.get("GPT_API_KEY", os.environ.get("AZURE_API_KEY", "2aW3MZPXYYv7mdTraWF9wPaSOBEFLq8MkXbfQP3Oy0fVgd9sTO2fJQQJ99BIACHYHv6XJ3w3AAABACOGOMIM"))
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
# Building samples
# ---------------------------------------------------------------------------
def original_sample(p: P.Paper, include_target: bool) -> dict | None:
    """The paper's own reported budget; Feasible by construction."""
    for r in p.anchor.runs:
        if r.n and r.hours:
            b = {"gpu": r.gpu, "n": r.n, "hours": r.hours}
            btxt = render_budget(r.gpu, r.n, r.hours)
            prompt = build_prompt(btxt, p.anchor.target, p.tex, include_target)
            return {
                "instance_id": f"{p.paper_id}:original", "paper_id": p.paper_id, "type": "original",
                "gold_label": FEASIBLE,
                "why": f"Label by construction: the paper reports running this pipeline in {r}, i.e. exactly this budget.",
                "perturbation_ids": [], "perturbation_types": [], "perturbation_notes": [],
                "gpu_direction": "none", "gpu_change": {}, "intervals": [],
                "budget": b, "budget_text": btxt, "target": p.anchor.target,
                "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "engine_version": P.ENGINE_VERSION, "gt_fingerprint": P.fingerprint(p), "gpu_model": P.GPU_MODEL,
            }
    return None


def perturbed_sample(inst: P.Instance, p: P.Paper, include_target: bool) -> dict:
    cat = {s.id: s.category for s in p.specs}
    ptypes = [f"gpu_{inst.gpu_direction}"] + [cat.get(i, "") for i in inst.spec_ids]
    btxt = render_budget(inst.budget.gpu, inst.budget.n, inst.budget.hours)
    prompt = build_prompt(btxt, inst.target, inst.tex, include_target)
    rec = inst.record()
    rec.pop("prompt_sha256", None)
    rec.update({
        "type": "perturbed", "gold_label": rec.pop("label"),
        "perturbation_ids": list(inst.spec_ids), "perturbation_types": ptypes,
        "perturbation_notes": list(inst.notes), "budget_text": btxt,
        "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    })
    return rec


def gen_perturbed(p: P.Paper, n: int, args) -> list:
    """At least n perturbed instances if the GT allows it (re-seeds if stream comes up short)."""
    out, seen = [], set()
    for attempt in range(5):
        for inst in P.stream(p, n, args.base_seed + attempt * 1000, (args.k_min, args.k_max),
                             args.gpu_direction, args.p_up):
            if inst.instance_id not in seen and len(out) < n:
                seen.add(inst.instance_id)
                out.append(inst)
        if len(out) >= n:
            break
    return out


def build_samples(args) -> list:
    root = args.dataset
    samples = []
    pids = sorted(d for d in os.listdir(root)
                  if os.path.isfile(os.path.join(root, d, "input.tex")) and os.path.isfile(os.path.join(root, d, "compute.json")))
    if args.papers:
        pids = [x for x in pids if x in set(args.papers)]
    for pid in pids:
        with open(os.path.join(root, pid, "compute.json"), encoding="utf-8") as f:
            entry = json.load(f)
        if entry.get("status", "reviewed") not in P.USABLE and not args.include_review:
            print(f"{pid}: status={entry.get('status')} -> skipped")
            continue
        with open(os.path.join(root, pid, "input.tex"), encoding="utf-8", errors="replace") as f:
            tex = f.read()
        try:
            p = P.make_paper(pid, tex, entry)
        except Exception as e:
            print(f"{pid}: bad compute.json, skipped ({e})")
            continue
        orig = original_sample(p, not args.no_target)
        if orig:
            samples.append(orig)
        else:
            print(f"{pid}: no run with known GPU count AND wall-clock time -> no original sample")
        insts = gen_perturbed(p, args.n_perturbed, args)
        if len(insts) < args.n_perturbed:
            print(f"{pid}: only {len(insts)}/{args.n_perturbed} perturbed instances could be generated")
        samples += [perturbed_sample(i, p, not args.no_target) for i in insts]
    return samples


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
    if "not feasible" in line or "infeasible" in line:
        pred = NOT_FEASIBLE
    elif re.search(r"can\s?not be decided|undecid", line):
        pred = UNDECIDABLE
    elif "feasible" in line:
        pred = FEASIBLE
    else:
        pred = None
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


def main():
    print(f"Using model: {MODEL}")
    ap = argparse.ArgumentParser(description="Build perturbed compute-feasibility samples and query GPT-5.4 on Azure.")
    ap.add_argument("--dataset", default="/home/aditya.m11/tcs/p1_rai/code/dataset-tex", help="root dir with <arxiv_id>/input.tex and compute.json")
    ap.add_argument("--out-dir", default="runs/gpt56-sol-agentic")
    ap.add_argument("--papers", nargs="*", help="only these paper ids")
    ap.add_argument("--n-perturbed", type=int, default=4, help="perturbed samples per paper (at least)")
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--k-min", type=int, default=0)
    ap.add_argument("--k-max", type=int, default=4)
    ap.add_argument("--gpu-direction", choices=P.GPU_DIRECTIONS, default="mixed")
    ap.add_argument("--p-up", type=float, default=0.5)
    ap.add_argument("--gpu-model", choices=("compute", "conservative"), default="compute")
    ap.add_argument("--include-review", action="store_true", help="also use compute.json with status review/no_time")
    ap.add_argument("--no-target", action="store_true", help="omit the 'PIPELINE TO ASSESS' line from the prompt")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only query the first N samples (testing)")
    ap.add_argument("--max-tokens", type=int, default=6000, help="completion budget (includes reasoning tokens)")
    ap.add_argument("--reasoning-effort", default="", help="e.g. low / medium / high (omit to use API default)")
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--dry-run", action="store_true", help="build annotations only, no API calls")
    args = ap.parse_args()

    P.set_gpu_model(args.gpu_model)
    os.makedirs(args.out_dir, exist_ok=True)
    ann_path = os.path.join(args.out_dir, "annotations.jsonl")
    res_path = os.path.join(args.out_dir, "results.jsonl")

    samples = build_samples(args)
    with open(ann_path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    counts = {}
    for s in samples:
        k = (s["type"], s["gold_label"])
        counts[k] = counts.get(k, 0) + 1
    print(f"{len(samples)} samples from {len({s['paper_id'] for s in samples})} papers -> {ann_path}")
    for (t, l), c in sorted(counts.items()):
        print(f"  {t:9s} {l:18s} {c}")
    if args.dry_run:
        return
    if not API_KEY:
        sys.exit("No API key: export GPT_API_KEY (and GPT_MODEL, AZURE_API_BASE, AZURE_API_VERSION).")

    done = {r["instance_id"] for r in read_jsonl(res_path) if not r.get("error")}
    todo = [s for s in samples if s["instance_id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(done)} already answered, {len(todo)} to run")
    print(f"endpoint: {endpoint_url()}")

    lock = threading.Lock()

    def work(s):
        out = call_model(s["prompt"], args)
        rec = {k: v for k, v in s.items() if k != "prompt"}
        rec.update({"model": MODEL, "response": out["text"], "reason": out["text"], **parse_response(out["text"]),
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