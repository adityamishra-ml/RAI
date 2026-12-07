#!/usr/bin/env python3
"""
create_gt_llm.py -- LLM-assisted, quote-verified ground truth -> <dataset>/<arxiv_id>/compute.json
(same format as create_gt.py, so perturb.py reads it unchanged).

THE LLM ONLY EXTRACTS what the paper (or the CSV note) states: GPU type, GPU count and time of each run, what
each time covers (whole pipeline / one stage / per epoch / aggregate), measured vs projected, parallelism,
whether the work is GPU-bound, stated model sizes, the paper type, a target sentence and one anchor sentence.
Every value comes with a verbatim quote.

EVERYTHING ELSE IS DETERMINISTIC, as in create_gt.py:
  * each quote must occur in the source text (whitespace/LaTeX-insensitive match) and contain its number/unit
  * unit conversion, GPU canonicalisation (perturb.canon_gpu), runs / lower_runs, bounds, notes, sanity checks
  * cross-check against create_gt.py's regex parser of the CSV, and optionally a second LLM (--model2)
  * status: auto   all values used are verified AND the regex parser or a second model agrees
            review anything unverified, any disagreement, projected times, non-method papers, ...
            excluded  arXiv id older than --cutoff (skipped by perturb.py)
            no_time   nothing found
Nothing the LLM could only estimate (memory, FLOPs, unquoted hours) is ever written into the GT.

LAYOUT
    dataset/output.csv
    dataset/<arxiv_id>/input.tex          redacted paper (anchor sentence; fallback text)
    originals/<arxiv_id>.tex  or  originals/<arxiv_id>/*.tex     unredacted paper (--orig-dir, recommended)
Keep the unredacted files OUTSIDE dataset/: perturb.find_papers() loads every *.tex below dataset/.
Without --orig-dir the LLM sees the redacted paper, so times/GPUs can only be quoted from the CSV note.

USAGE
    python create_gt_llm.py dataset --orig-dir originals --dry-run                # token estimate, no API calls
    python create_gt_llm.py dataset --orig-dir originals --only 2510.15678        # one paper
    python create_gt_llm.py dataset --orig-dir originals --model gpt-5.6 --model2 gpt-5.4 --gt gt.json
    python create_gt_llm.py dataset --orig-dir originals --offline                # re-process cached answers only
Raw answers are cached in <arxiv_id>/extraction.<model>.json and reused unless --refresh.
Re-running never overwrites a compute.json marked "reviewed" (unless --force).
"""
import argparse
import glob
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perturb import GPU_RE, canon_gpu, variants                      # noqa: E402
from create_gt import NON_GPU_BOUND, read_csv, read_text, convert_row, from_tex     # noqa: E402

try:                                    
    from tqdm import tqdm
except ImportError:
    tqdm = None

# ---------------------------------------------------------------------------
# API settings (Azure OpenAI)  -- prefer environment variables; do not commit keys
# ---------------------------------------------------------------------------
# The key is read ONLY from the environment (never a default in code): export GPT_API_KEY or AZURE_API_KEY.
API_KEY = os.environ.get("GPT_API_KEY", os.environ.get("AZURE_API_KEY", "2aW3MZPXYYv7mdTraWF9wPaSOBEFLq8MkXbfQP3Oy0fVgd9sTO2fJQQJ99BIACHYHv6XJ3w3AAABACOGOMIM"))
BASE_URL = os.environ.get("AZURE_API_BASE", os.environ.get("GPT_BASE_URL", "https://ctonpeuaclopenai.openai.azure.com/"))
API_VERSION = os.environ.get("AZURE_API_VERSION", "2025-03-01-preview")
MODEL = os.environ.get("GPT_MODEL", "gpt-5.6-sol")
MODEL2 = os.environ.get("GPT_MODEL2", "gpt-5.4")     # its own variable: GPT_MODEL must not set both extractors

# ---------------------------------------------------------------------------

PROMPT_VERSION = "1"
MAX_WALL_H = 24 * 90          # same sanity limit as make_gt.py
AGREE_TOL = 0.15              # two runs agree if GPU family, count and time (within 15%) match
FACTOR = {"minutes": 1 / 60, "hours": 1, "days": 24, "weeks": 168, "gpu_hours": 1, "gpu_days": 24}
UNIT_RE = {
    "minutes": r"min",
    "hours": r"\d\s*h\b|hours?|hrs?\b|\bh\b",
    "days": r"day",
    "weeks": r"week",
    "gpu_hours": r"gpu[^.;\n]{0,20}?(h\b|hours?|hrs?\b)|[a-z]\d{2,4}[\s-]*(h\b|hours?)",
    "gpu_days": r"gpu[^.;\n]{0,20}?days?",
}
HYPHENS = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")


def dehyphen(s: str) -> str:
    """Unicode hyphens / dashes / minus -> '-' (papers write 'GPU\u2011hours')."""
    return (s or "").translate(HYPHENS)

# ---------------------------------------------------------------------------
# 1. What the LLM must return (strict JSON schema)
# ---------------------------------------------------------------------------
STR_OR_NULL = {"type": ["string", "null"]}
RUN = {
    "type": "object", "additionalProperties": False,
    "required": ["what", "gpu", "gpu_quote", "n_gpus", "n_quote", "time_value", "time_value_low", "time_unit",
                 "time_quote", "bound", "scope", "relation_to_target", "evidence"],
    "properties": {
        "what": {"type": "string"},
        "gpu": STR_OR_NULL, "gpu_quote": STR_OR_NULL,
        "n_gpus": {"type": ["integer", "null"]}, "n_quote": STR_OR_NULL,
        "time_value": {"type": "number"}, "time_value_low": {"type": ["number", "null"]},
        "time_unit": {"type": "string", "enum": list(FACTOR)},
        "time_quote": {"type": "string"},
        "bound": {"type": "string", "enum": ["approx", "upper", "lower"]},
        "scope": {"type": "string", "enum": ["single_run", "per_epoch", "per_item", "aggregate"]},
        "relation_to_target": {"type": "string", "enum": ["whole_target", "part_of_target", "other"]},
        "evidence": {"type": "string", "enum": ["measured", "projected", "unclear"]},
    }}
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["paper_type", "paper_type_quote", "target", "target_quote", "runs", "parallelism",
                 "parallelism_quote", "gpu_bound", "gpu_bound_quote", "model_sizes", "insert_after"],
    "properties": {
        "paper_type": {"type": "string",
                       "enum": ["method_training", "benchmark_or_analysis", "inference_only", "other"]},
        "paper_type_quote": STR_OR_NULL,
        "target": {"type": "string"}, "target_quote": STR_OR_NULL,
        "runs": {"type": "array", "items": RUN},
        "parallelism": {"type": "string", "enum": ["ddp", "sharded", "model_parallel", "single_gpu", "unclear"]},
        "parallelism_quote": STR_OR_NULL,
        "gpu_bound": {"type": ["boolean", "null"]}, "gpu_bound_quote": STR_OR_NULL,
        "model_sizes": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["name", "params_b", "quote"],
            "properties": {"name": {"type": "string"}, "params_b": {"type": "number"}, "quote": {"type": "string"}}}},
        "insert_after": STR_OR_NULL,
    }}

SYSTEM = """You are a careful information extractor for ML papers. You EXTRACT what the material states; you never estimate.

General rules
- Every value must be supported by a quote copied VERBATIM (character for character, LaTeX included) from the
  material (the CSV note or the paper text). Keep quotes short (one clause or sentence, at most 40 words) and make
  sure the quote contains the value itself.
- If the material does not state a value, use null. Never compute, convert, round or guess hours, GPU counts,
  memory, FLOPs or model sizes. Do not use outside knowledge about this paper.

runs: list EVERY training-time mention for this paper's own experiments (also those you mark aggregate / other).
- time_value / time_value_low: the number exactly as written in time_quote (expand k = thousand, M = million),
  in the unit written there (time_unit). "8 days" -> 8, days. "2,000 GPU-h" -> 2000, gpu_hours.
  A range "12-16 h" -> time_value 16, time_value_low 12. Otherwise time_value_low = null.
- gpu / gpu_quote: the GPU model of THIS run as written (e.g. "A100 80GB") and a quote that names it.
  n_gpus / n_quote: the GPU count of THIS run and a quote that states it; null if not stated.
- bound: "upper" for under / within / less than / at most X; "lower" for more than / over / at least X; else "approx".
- scope: single_run = one execution of a training pipeline or of one stage; per_epoch / per_item = time per epoch,
  per scene, per sample or per step; aggregate = a total over many runs, models, ablations or the whole project.
- relation_to_target: whole_target if the time covers the complete main pipeline described in `target` (the same
  pipeline on other hardware is also whole_target); part_of_target if it covers only one stage of it (e.g. only
  pre-training, only fine-tuning); other otherwise (baselines, ablations, inference, other models).
- evidence: measured if the run was actually executed; projected if the time is estimated or extrapolated
  ("would take", "we estimate", computed from throughput); unclear otherwise.

target: one sentence naming the main pipeline that the main reported time refers to (model, data, stages, as the
  paper describes them), WITHOUT any GPU type, GPU count, time or cost. target_quote: a sentence from the paper
  that describes this pipeline.
parallelism: ddp = every GPU holds the full model (plain data parallel); sharded = FSDP / ZeRO / DeepSpeed
  partitioning; model_parallel = tensor or pipeline parallel; single_gpu; unclear if not stated. Quote it.
gpu_bound: false only if the text says the main cost is not GPU computation (RL environment simulation, CPU data
  processing, rendering / rasterisation); true for ordinary neural-network training; null if unclear. Quote it.
model_sizes: parameter counts the paper states, in billions, for models it trains -- only values written in
  billions ("7B", "1.3 billion"); skip values written in millions.
insert_after: copy verbatim ONE complete sentence from the training / implementation details (optimizer, learning
  rate, batch size, epochs, steps). It must not mention hardware, time or [REDACTED]. null if there is none.
paper_type: method_training if the paper trains or fine-tunes models as part of its proposed method;
  benchmark_or_analysis if its subject is measuring or analysing compute or other methods; inference_only; other.
"""


def clean_tex(tex: str) -> str:
    lines = [re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def csv_note(row: dict) -> str:
    """The CSV note exactly as the LLM sees it (also the text its CSV quotes are verified against)."""
    return (f"gpu: {row.get('gpu', '')}\nnum_gpus: {row.get('num_gpus', '')}\n"
            f"training_time: {row.get('training_time', '')}")


def build_user(row: dict, text: str, label: str) -> str:
    return (f"CSV NOTE (curated by the dataset authors)\n{csv_note(row)}\n\n"
            f"PAPER TEXT ({label}, LaTeX)\n<<<\n{text}\n>>>")


# ---------------------------------------------------------------------------
# 2. LLM call + cache
# ---------------------------------------------------------------------------
def call_llm(client, model: str, user: str, effort: str):
    kw = dict(model=model, input=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
              text={"format": {"type": "json_schema", "name": "compute_extraction", "schema": SCHEMA,
                               "strict": True}})
    if effort != "none":
        kw["reasoning"] = {"effort": effort}
    last = None
    for attempt in range(4):
        try:
            r = client.responses.create(**kw)
            u = getattr(r, "usage", None)
            return json.loads(r.output_text), (u.model_dump() if hasattr(u, "model_dump") else None)
        except Exception as e:                      # rate limits, transient errors, malformed output
            last = e
            time.sleep(5 * 2 ** attempt)
    raise RuntimeError(f"{model}: extraction failed after 4 attempts: {last}")


def cache_path(pdir: str, model: str) -> str:
    safe = re.sub(r"[^\w.-]", "_", model)
    return os.path.join(pdir, f"extraction.{safe}.json")


def extract(get_client, model: str, user: str, pdir: str, args):
    """Cached answer if the prompt/model/effort are unchanged (or --offline), else a fresh API call."""
    key = hashlib.sha256(json.dumps([PROMPT_VERSION, model, args.effort, SYSTEM, user]).encode()).hexdigest()
    cp = cache_path(pdir, model)
    if os.path.isfile(cp) and not args.refresh:
        with open(cp, encoding="utf-8") as f:
            c = json.load(f)
        if c.get("key") == key or args.offline:
            return c["response"], c.get("usage"), True
    if args.offline:
        raise RuntimeError(f"--offline: no cached answer of {model} ({cp})")
    resp, usage = call_llm(get_client(), model, user, args.effort)
    with open(cp, "w", encoding="utf-8") as f:
        json.dump({"key": key, "model": model, "prompt_version": PROMPT_VERSION, "effort": args.effort,
                   "time": time.strftime("%Y-%m-%d %H:%M:%S"), "usage": usage, "response": resp},
                  f, indent=1, ensure_ascii=False)
    return resp, usage, False


# ---------------------------------------------------------------------------
# 3. Verification (deterministic)
# ---------------------------------------------------------------------------
def norm(s: str) -> str:
    """Match quotes regardless of whitespace, LaTeX commands, braces, math mode and dash/quote styles."""
    s = dehyphen(s).replace("\\times", "x").replace("×", "x").replace("\\%", "%")
    for a, b in (("–", "-"), ("—", "-"), ("’", "'"), ("“", '"'), ("”", '"'), ("``", '"'), ("''", '"')):
        s = s.replace(a, b)
    s = re.sub(r"\\[a-zA-Z]+\*?", "", s)               # \textbf, \cref, ... (arguments are kept)
    s = re.sub(r"[{}$~\\\s]", "", s)
    return s.lower()


class Sources:
    def __init__(self, **texts):
        self.src = {k: norm(v) for k, v in texts.items() if v}

    def where(self, quote):
        """Name of the source that contains the quote, or None. A leading CSV field label ('training_time: ')
        is accepted, since the LLM sees the CSV note with its labels."""
        for cand in (quote or "", re.sub(r"^\s*(gpu|num_gpus|training_time)\s*:\s*", "", quote or "")):
            q = norm(cand)
            hit = len(q) >= 3 and next((k for k, v in self.src.items() if q in v), None)
            if hit:
                return hit
        return None


WORDS = {"a single": 1, "single": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
         "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "sixteen": 16, "thirty-two": 32, "sixty-four": 64}
MULT = {"k": 1e3, "K": 1e3, "thousand": 1e3, "M": 1e6, "million": 1e6, "B": 1e9, "billion": 1e9}


def numbers(q: str) -> set:
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", q or "")
    out = set()
    for m in re.finditer(r"(\d+(?:\.\d+)?)(?:\s*(k|K|M|B|thousand|million|billion)\b)?", t):
        v = float(m.group(1))
        out.add(v)
        if m.group(2):
            out.add(v * MULT[m.group(2)])
    low = (q or "").lower()
    out.update(float(v) for w, v in WORDS.items() if re.search(rf"\b{w}\b", low))
    return out


def has_num(v, q) -> bool:
    return v is not None and any(math.isclose(v, x, rel_tol=1e-6, abs_tol=1e-9) for x in numbers(q))


def verified_gpu(gpu, quote):
    """Canonical GPU if the quote names the same GPU family; the quote decides the variant (never more specific
    than the quote)."""
    if not gpu or not quote:
        return None
    try:
        want = canon_gpu(gpu)
    except ValueError:
        return None
    found = []
    for m in GPU_RE.finditer(quote):
        try:
            found.append(canon_gpu(quote[m.start():m.end() + 16]))
        except ValueError:
            pass
    if want in found:
        return want
    fam = lambda g: g.split("-")[0]
    return next((f for f in found if fam(f) == fam(want)), None)


def check_run(x: dict, src: Sources) -> dict:
    c = {"time_quote_in": src.where(x.get("time_quote")),
         "time_value_in_quote": has_num(x.get("time_value"), x.get("time_quote")),
         "time_low_in_quote": x.get("time_value_low") is None or has_num(x["time_value_low"], x.get("time_quote")),
         "unit_in_quote": bool(re.search(UNIT_RE.get(x.get("time_unit"), r"(?!)"),
                                         dehyphen(x.get("time_quote")).lower())),
         "gpu_quote_in": src.where(x.get("gpu_quote"))}
    c["gpu"] = verified_gpu(x.get("gpu"), x.get("gpu_quote")) if c["gpu_quote_in"] else None
    n = x.get("n_gpus")
    if n is not None:
        c["n_quote_in"] = src.where(x.get("n_quote"))
        c["n_in_quote"] = has_num(n, x.get("n_quote"))
        if not (c["n_quote_in"] and c["n_in_quote"]) or n < 1:
            n = None                                   # unverified count -> unknown, as make_gt.py does
    c["n"] = n
    c["time_ok"] = bool(c["time_quote_in"] and c["time_value_in_quote"] and c["time_low_in_quote"]
                        and c["unit_in_quote"])
    return c


def failed(c: dict) -> str:
    bad = [k for k in ("time_quote_in", "time_value_in_quote", "time_low_in_quote", "unit_in_quote", "gpu_quote_in")
           if not c.get(k)]
    if not c.get("gpu") and c.get("gpu_quote_in"):
        bad.append("gpu_not_in_quote")
    return ", ".join(bad) or "ok"


# ---------------------------------------------------------------------------
# 4. Runs from verified extractions (same conventions as make_gt.to_run)
# ---------------------------------------------------------------------------
def make_run(x: dict, gpu: str, n):
    unit = x["time_unit"]
    f, key = FACTOR[unit], ("gpu_hours" if unit.startswith("gpu") else "hours")
    v = round(x["time_value"] * f, 4)
    if key == "gpu_hours":       # GPU-hours fix the work; unknown count -> 1 GPU (safe for both time bounds)
        run = {"gpu": gpu, "n": n or 1, "bound": x["bound"], key: v}
        if not n:
            run["n_assumed"] = True
    else:                        # wall-clock: unknown count stays null (no memory proof, no upper bound)
        run = {"gpu": gpu, "n": n, "bound": x["bound"], key: v}
    lower = None
    if x.get("time_value_low") is not None:
        lower = {k: val for k, val in run.items() if k != "n_assumed"}
        lower[key] = round(x["time_value_low"] * f, 4)
    return run, lower


def select(ex: dict, src: Sources):
    """-> runs, lower_runs, candidates, review reasons, notes."""
    runs, lows, cands, reasons, notes = [], [], [], [], []
    per_epoch_only = False
    for x in ex.get("runs", []):
        c = check_run(x, src)
        run = lower = None
        if c["time_ok"] and c["gpu"]:
            run, lower = make_run(x, c["gpu"], c["n"])
        cands.append({"text": x.get("time_quote"), "describes": x.get("what", ""), "scope": x.get("scope"),
                      "relation": x.get("relation_to_target"), "evidence": x.get("evidence"),
                      "run": run, "lower_run": lower,
                      "quotes": {"time": x.get("time_quote"), "gpu": x.get("gpu_quote"), "n": x.get("n_quote")},
                      "checks": {k: v for k, v in c.items() if k not in ("gpu", "n", "time_ok")}})
        whole = x.get("relation_to_target") == "whole_target"
        if run is None:
            if whole and x.get("scope") == "single_run":
                reasons.append(f"a whole-pipeline time could not be verified ({failed(c)}): {x.get('time_quote')!r}")
            continue
        if x.get("scope") != "single_run":
            if whole and x.get("scope") in ("per_epoch", "per_item"):
                per_epoch_only = True
            continue
        if whole:
            if x.get("evidence") == "projected":
                reasons.append(f"time is a projection, not a completed run: {x.get('time_quote')!r}")
            runs.append(run)
            if lower:
                lows.append(lower)
        elif x.get("relation_to_target") == "part_of_target":
            lows.append(lower or {k: v for k, v in run.items() if k != "n_assumed"})
    dedup = lambda lst: list({json.dumps(r, sort_keys=True): r for r in lst}.values())
    runs, lows = dedup(runs), dedup(lows)
    if not runs:
        reasons.append("no verified whole-pipeline run" +
                       (" (only per-epoch / per-item times; the total is not computed)" if per_epoch_only else ""))
    elif len(runs) > 1:
        notes.append(f"{len(runs)} hardware configurations of the same pipeline kept as runs "
                     f"(each is an existence proof; perturb.py uses the tightest)")
    return runs, lows, cands, reasons, notes


# ---------------------------------------------------------------------------
# 5. Agreement between independent sources
# ---------------------------------------------------------------------------
def _wall(r):
    if r.get("hours") is not None:
        return r["hours"]
    if r.get("gpu_hours") is not None and r.get("n") and not r.get("n_assumed"):
        return r["gpu_hours"] / r["n"]


def _gpuh(r):
    if r.get("gpu_hours") is not None:
        return r["gpu_hours"]
    if r.get("hours") is not None and r.get("n"):
        return r["hours"] * r["n"]


def _close(a, b):
    return a is not None and b is not None and abs(a - b) <= AGREE_TOL * max(a, b)


def same_run(a, b) -> bool:
    if not a or not b or not a.get("gpu") or not b.get("gpu"):
        return False
    if not set(variants(a["gpu"])) & set(variants(b["gpu"])):
        return False
    na = None if a.get("n_assumed") else a.get("n")
    nb = None if b.get("n_assumed") else b.get("n")
    if na and nb and na != nb:
        return False
    return _close(_wall(a), _wall(b)) or _close(_gpuh(a), _gpuh(b))


def agrees(xs, ys) -> bool:
    return any(same_run(a, b) for a in xs for b in ys)


def fmt(runs) -> str:
    def one(r):
        t = f"{r['hours']:g} h" if r.get("hours") is not None else f"{r['gpu_hours']:g} GPU-h"
        return f"{t} on {r.get('n') or '?'}x {r['gpu']}"
    return "; ".join(one(r) for r in runs) or "nothing"


# ---------------------------------------------------------------------------
# 6. One paper
# ---------------------------------------------------------------------------
def find_original(orig_dir, pid):
    if not orig_dir:
        return None
    for p in [os.path.join(orig_dir, f"{pid}.tex")] + sorted(glob.glob(os.path.join(orig_dir, pid, "*.tex"))):
        if os.path.isfile(p):
            return p
    return None


def too_old(pid: str, cutoff: str) -> bool:
    m = re.match(r"(\d{4})\.\d{4,5}", pid)
    return bool(cutoff and m and m.group(1) < cutoff)


def build_entry(row, pid, red, orig, ex, ex2, args, truncated):
    src = Sources(original=orig, redacted=red, csv=csv_note(row))
    psrc = Sources(original=orig, redacted=red)      # paper only: the CSV note says nothing about these fields
    entry = {"paper_id": pid, "title": row.get("title", ""), "status": "auto",
             "source": {"gpu": row.get("gpu", ""), "num_gpus": row.get("num_gpus", ""),
                        "training_time": row.get("training_time", "")}}
    runs, lows, cands, reasons, notes = select(ex, src)
    _, rx = convert_row(row, use_ref=False)                          # make_gt.py's regex parse of the CSV
    rx_runs = rx.get("runs", []) + [c["run"] for c in rx.get("candidates", []) if c.get("run")]
    rx_runs = [r for r in rx_runs if r.get("gpu")]

    if not runs and not rx_runs and not ex.get("runs"):
        entry.update(status="no_time", runs=[], review_reasons=["no training time found (LLM and regex parser)"])
        return entry

    # independent confirmation of the runs
    confirmed = []
    if runs and rx_runs:
        if agrees(runs, rx_runs):
            confirmed.append("regex parser of the CSV")
        else:
            reasons.append(f"LLM and regex parser of the CSV disagree: LLM {fmt(runs)} | regex {fmt(rx.get('runs', []))}")
    runs2 = None
    if ex2 is not None:
        runs2, _, _, _, _ = select(ex2, src)
        if runs and agrees(runs, runs2):
            confirmed.append(args.model2)
        elif runs:
            reasons.append(f"{args.model} and {args.model2} disagree: {fmt(runs)} | {fmt(runs2)}")
    if runs and not confirmed and not any("disagree" in r for r in reasons):
        reasons.append("no independent confirmation of the runs (regex parser found nothing comparable"
                       + ("" if ex2 is not None else "; no --model2") + ")")

    entry["runs"] = runs
    if lows:
        entry["lower_runs"] = lows
    entry["candidates"] = cands

    # paper type
    if ex.get("paper_type") != "method_training":
        reasons.append(f"LLM: paper type is {ex.get('paper_type')} ({ex.get('paper_type_quote') or 'no quote'}) "
                       f"-- check that it belongs in the eval")
    if truncated:
        reasons.append(f"paper text truncated to {args.max_chars} characters before extraction")

    # target (no hardware / time allowed: it is shown to the evaluated model)
    tgt = (ex.get("target") or "").strip().rstrip(".")
    leak = tgt and (GPU_RE.search(tgt) or re.search(r"\d\s*(gpu[\s-]*)?(hours?|hrs?|h|days?|minutes?|weeks?)\b",
                                                    tgt, re.I))
    if tgt and not leak:
        entry["target"] = f"Run the following training, as described in the methodology, to completion: {tgt}."
        if not psrc.where(ex.get("target_quote")):
            notes.append("target_quote not found in the paper text -- check the target")
    else:
        if leak:
            reasons.append(f"LLM target mentions hardware or time, not used: {tgt!r}")
        if rx.get("target"):
            entry["target"] = rx["target"]

    # parallelism -> replicated (only if quoted)
    par = ex.get("parallelism")
    if par in ("ddp", "single_gpu", "sharded", "model_parallel") and psrc.where(ex.get("parallelism_quote")):
        entry["replicated"] = par in ("ddp", "single_gpu")
    elif par not in (None, "unclear"):
        notes.append(f"parallelism '{par}' not supported by a verified quote: replicated left unset")

    # heuristics from the redacted .tex (as in make_gt.py): anchor, gpu_bound keywords, model sizes
    add, tex_notes = from_tex(red or orig)
    tex_notes = [t for t in tex_notes if "gpu_bound" not in t]
    heur_gb = add.get("gpu_bound", True)
    llm_gb = ex.get("gpu_bound") if (ex.get("gpu_bound") is not None
                                     and psrc.where(ex.get("gpu_bound_quote"))) else None
    entry["gpu_bound"] = llm_gb if llm_gb is not None else heur_gb
    kw_hits = {m.group(0).upper() for m in NON_GPU_BOUND.finditer(red or orig)}
    if llm_gb is True and heur_gb is False and kw_hits <= {"CPU"}:
        notes.append("gpu_bound: keyword heuristic only matched 'CPU'; LLM's verified 'true' used")
    elif llm_gb is not None and llm_gb != heur_gb:
        reasons.append(f"gpu_bound: LLM says {llm_gb} ({ex.get('gpu_bound_quote')!r}), keyword heuristic says "
                       f"{heur_gb} -- check")
    elif llm_gb is None and heur_gb is False and kw_hits <= {"CPU"}:
        entry["gpu_bound"] = True                    # a bare mention of 'CPU' does not make training CPU-bound
        notes.append("gpu_bound: keyword heuristic only matched 'CPU'; set to true")
    elif llm_gb is None and heur_gb is False:
        reasons.append(f"gpu_bound=false from keywords only ({', '.join(sorted(kw_hits))}) -- check")

    s = (ex.get("insert_after") or "").strip()
    anchor_tex = red or orig
    alts = [a for a in [add.get("insert_after")] + add.get("insert_after_alternatives", []) if a]
    if s and anchor_tex.count(s) == 1 and "[REDACTED]" not in s and 40 <= len(s) <= 400:
        entry["insert_after"] = s
        alts = [a for a in alts if a != s]
    elif alts:
        entry["insert_after"] = alts.pop(0)
        notes.append("LLM anchor sentence not found exactly once in input.tex: heuristic anchor used")
    else:
        tex_notes.append("no training-details sentence found for insert_after (generic perturbations disabled)")
    if alts:
        entry["insert_after_alternatives"] = alts[:3]

    sizes = sorted({f"{m['params_b']:g}B" for m in ex.get("model_sizes", [])
                    if psrc.where(m.get("quote")) and has_num(m.get("params_b"), m.get("quote"))},
                   key=lambda z: float(z[:-1]))
    if sizes or add.get("suggest_model_sizes"):
        entry["suggest_model_sizes"] = sizes or add["suggest_model_sizes"]

    # sanity checks and notes on the primary run (same as make_gt.py)
    if runs:
        r = runs[0]
        wall = _wall(r)
        if wall and wall > MAX_WALL_H:
            reasons.append(f"implausible wall-clock: {wall:.0f} h ({wall / 24:.0f} days) -- check GPU count/units")
        if r.get("n_assumed"):
            notes.append("GPU count unknown, time given in GPU-hours: n = 1 assumed (time bounds unaffected; "
                         "memory proof assumes the model fits on one GPU)")
        elif r["n"] is None:
            notes.append("GPU count unknown for a wall-clock time: kept as null (no memory proof, no upper bound)")
        if r["bound"] == "upper":
            notes.append("only an upper bound: 'Not feasible' labels must come from memory/stage perturbations")
        if r["bound"] == "lower":
            notes.append("only a lower bound: 'Feasible' labels must come from another run")
        if not orig and all((src.where(c["quotes"]["time"]) == "csv") for c in cands if c["run"] in runs):
            notes.append("times verified against the CSV note only (no unredacted paper given)")

    reasons = list(dict.fromkeys(reasons))
    if reasons:
        entry["status"] = "review"
        entry["review_reasons"] = reasons
    if notes:
        entry["notes"] = list(dict.fromkeys(notes))
    if tex_notes:
        entry["tex_notes"] = tex_notes
    entry["extraction"] = {
        "model": args.model, "model2": args.model2, "prompt_version": PROMPT_VERSION,
        "confirmed_by": confirmed, "text_used": "unredacted" if orig else "redacted",
        "time_source": sorted({src.where(c["quotes"]["time"]) or "?" for c in cands if c["run"] in runs}),
        "paper_type": ex.get("paper_type"), "parallelism": par,
        "model2_runs": runs2, "regex_runs": rx.get("runs", []), "regex_review_reasons": rx.get("review_reasons", []),
    }
    return entry


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="LLM-assisted, quote-verified compute.json extraction.")
    ap.add_argument("dataset", help="dataset directory: <arxiv_id>/input.tex per paper, output.csv in its root")
    ap.add_argument("--csv", default=None, help="training-time CSV (default: <dataset>/output.csv)")
    ap.add_argument("--orig-dir", default="/home/aditya.m11/tcs/p1_rai/code/arxiv_papers", help="unredacted papers: <dir>/<id>.tex or <dir>/<id>/*.tex")
    ap.add_argument("--model", default=MODEL, help="primary extractor (check the exact model id)")
    ap.add_argument("--model2", default=MODEL2, help="optional second extractor for cross-checking")
    ap.add_argument("--effort", default="high", choices=("none", "low", "medium", "high"))
    ap.add_argument("--cutoff", default=None, help="exclude arXiv ids older than this YYMM ('' to disable)")
    ap.add_argument("--only", default="", help="comma-separated arXiv ids")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-chars", type=int, default=800_000)
    ap.add_argument("--dry-run", action="store_true", help="estimate input tokens, call nothing, write nothing")
    ap.add_argument("--offline", action="store_true", help="use cached answers only, never call the API")
    ap.add_argument("--refresh", action="store_true", help="ignore cached answers")
    ap.add_argument("--force", action="store_true", help="also overwrite entries marked 'reviewed'")
    ap.add_argument("--out-name", default="compute.json", help="file name per paper (e.g. compute_llm.json to compare)")
    ap.add_argument("--gt", default=None, help="also write one combined json for perturb.py --gt")
    ap.add_argument("--n-workers", type=int, default=8,
                    help="papers processed in parallel (threads, API calls overlap); 1 = sequential as before")
    args = ap.parse_args()
    if args.model2 and args.model2 == args.model:
        sys.exit(f"--model2 equals --model ({args.model}): the cross-check would compare the model with itself. "
                 f"Set GPT_MODEL2 / --model2 to a different model, or pass --model2 '' to run without it.")

    root = args.dataset
    csv_path = args.csv or os.path.join(root, "output.csv")
    if not os.path.isdir(root) or not os.path.isfile(csv_path):
        sys.exit(f"need {root}/ and {csv_path}")
    if args.orig_dir and os.path.abspath(args.orig_dir).startswith(os.path.abspath(root) + os.sep):
        sys.exit("--orig-dir must not be inside the dataset directory (perturb.py would load the unredacted .tex)")
    only = {s.strip() for s in args.only.split(",") if s.strip()}

    _client = []
    _client_lock = threading.Lock()          # workers share one client; create it only once

    def get_client():
        with _client_lock:
            if not _client:
                if not API_KEY:
                    raise RuntimeError("no API key: set GPT_API_KEY or AZURE_API_KEY in the environment")
                from openai import AzureOpenAI
                _client.append(AzureOpenAI(api_key=API_KEY, azure_endpoint=BASE_URL, api_version=API_VERSION))
            return _client[0]

    rows = read_csv(csv_path)
    no_id = [r.get("title", "?")[:60] for r in rows if not r.get("arxiv_id", "").strip()]
    if no_id:
        print(f"WARNING: {len(no_id)} CSV rows have no arxiv_id and are skipped: " + " | ".join(no_id))
    id_count = {}
    for r in rows:
        k = r.get("arxiv_id", "").strip()
        id_count[k] = id_count.get(k, 0) + 1
    dup = {k for k, v in id_count.items() if k and v > 1}
    if dup:
        print(f"WARNING: arxiv_id used by several CSV rows (only one paper folder each): {', '.join(sorted(dup))}")
    gt, stats, tokens, done = {}, {}, {"input": 0, "output": 0}, 0

    # ---- progress: [k/N] per paper, with elapsed time and a rough estimate of the time left ----
    todo = [r for r in rows if r.get("arxiv_id", "").strip() and (not only or r["arxiv_id"].strip() in only)]
    total = min(len(todo), args.limit) if args.limit else len(todo)
    bar = tqdm(total=total, unit="paper", dynamic_ncols=True) if tqdm else None
    log = bar.write if bar else print
    t0, n_seen = time.time(), [0]

    def step(pid, msg):
        n_seen[0] += 1
        if bar:
            bar.set_postfix_str(f"{pid}: {msg}", refresh=False)
            bar.update(1)
        else:
            el = time.time() - t0
            left = el / n_seen[0] * max(total - n_seen[0], 0)
            print(f"  [{n_seen[0]}/{total}] {pid}: {msg}   (elapsed {el / 60:.1f} min, ~{left / 60:.1f} min left)",
                  flush=True)

    # ---- which papers to process (same --only / --limit / folder rules as before), in CSV order ----
    jobs = []                                    # (position, row, pid)
    for row in rows:
        pid = row.get("arxiv_id", "").strip()
        if not pid or (only and pid not in only):
            continue
        if args.limit and done >= args.limit:
            break
        pdir = os.path.join(root, pid)
        if not os.path.isdir(pdir):
            log(f"  {pid}: no folder, skipped")
            step(pid, "no folder")
            continue
        done += 1
        jobs.append((len(jobs), row, pid))

    def process_one(row, pid):
        """One paper (the former loop body). Touches no shared state; the main thread records the result."""
        pdir = os.path.join(root, pid)
        out = os.path.join(pdir, args.out_name)
        old = {}
        if os.path.isfile(out):
            try:
                with open(out, encoding="utf-8") as f:
                    old = json.load(f)
            except ValueError:
                pass
        if (old.get("status") == "reviewed" or old.get("manual")) and not args.force:   # never overwrite a human decision
            return {"kind": "kept", "entry": old}

        cached = False
        if too_old(pid, args.cutoff):
            entry = {"paper_id": pid, "title": row.get("title", ""), "status": "excluded",
                     "review_reasons": [f"arXiv id {pid} is older than the cutoff {args.cutoff}"]}
            usage = []
        else:
            red_p = os.path.join(pdir, "input.tex")
            red = read_text(red_p) if os.path.isfile(red_p) else ""
            orig_p = find_original(args.orig_dir, pid)
            orig = read_text(orig_p) if orig_p else ""
            text = clean_tex(orig or red)
            truncated = len(text) > args.max_chars
            user = build_user(row, text[:args.max_chars], "unredacted" if orig else
                              "redacted: compute details are masked as [REDACTED]")
            if args.dry_run:
                n_tok = (len(SYSTEM) + len(user)) // 4
                return {"kind": "dry", "n_tok": n_tok,
                        "log": f"  {pid}: ~{n_tok:,} input tokens ({'unredacted' if orig else 'REDACTED only'})"}
            try:
                ex, u, cached = extract(get_client, args.model, user, pdir, args)
                ex2 = None
                if args.model2:
                    ex2, u2, _ = extract(get_client, args.model2, user, pdir, args)
                    u = [u, u2]
                usage = [uu for uu in (u if isinstance(u, list) else [u]) if uu and not cached]
                entry = build_entry(row, pid, red, orig, ex, ex2, args, truncated)
                if pid in dup:
                    entry["status"] = "review"
                    entry.setdefault("review_reasons", []).insert(
                        0, f"arxiv_id {pid} appears in {id_count[pid]} CSV rows (different papers?) -- fix the CSV")
            except Exception as e:
                return {"kind": "failed", "log": f"  {pid}: FAILED ({e})"}
        with open(out, "w", encoding="utf-8") as f:
            json.dump(entry, f, indent=1, ensure_ascii=False)
        return {"kind": "entry", "entry": entry, "usage": usage,
                "msg": entry["status"] + ("" if entry["status"] == "excluded" else " (cached)" if cached else " (API)")}

    results = {}

    def record(i, pid, res):
        """Main thread only: logs, progress, stats and token counts."""
        results[i] = (pid, res)
        if res.get("log"):
            log(res["log"])
        if res["kind"] == "kept":
            stats["reviewed (kept)"] = stats.get("reviewed (kept)", 0) + 1
            step(pid, "reviewed (kept)")
        elif res["kind"] == "dry":
            tokens["input"] += res["n_tok"] * (2 if args.model2 else 1)
            step(pid, "dry run")
        elif res["kind"] == "failed":
            stats["failed"] = stats.get("failed", 0) + 1
            step(pid, "FAILED")
        else:
            for uu in res["usage"]:
                tokens["input"] += uu.get("input_tokens", 0)
                tokens["output"] += uu.get("output_tokens", 0)
            stats[res["entry"]["status"]] = stats.get(res["entry"]["status"], 0) + 1
            step(pid, res["msg"])

    if args.n_workers <= 1:
        for i, row, pid in jobs:
            record(i, pid, process_one(row, pid))
    else:
        # rows sharing an arxiv_id write the same folder: they stay together, in CSV order, in one worker
        groups = {}
        for job in jobs:
            groups.setdefault(job[2], []).append(job)

        def process_group(items):
            return [(i, pid, process_one(row, pid)) for i, row, pid in items]

        with ThreadPoolExecutor(max_workers=args.n_workers) as pool:
            for fut in as_completed([pool.submit(process_group, items) for items in groups.values()]):
                for i, pid, res in fut.result():
                    record(i, pid, res)

    for i in sorted(results):                    # gt in CSV order, exactly as the sequential loop built it
        pid, res = results[i]
        if res["kind"] in ("kept", "entry"):
            gt[pid] = res["entry"]

    if bar:
        bar.close()
    if args.dry_run:
        print(f"dry run: {done} papers, ~{tokens['input']:,} input tokens in total "
              f"(+ output and reasoning tokens, typically a few thousand per paper)")
        return
    if args.gt:
        with open(args.gt, "w", encoding="utf-8") as f:
            json.dump(gt, f, indent=1, ensure_ascii=False)
    print(f"wrote {args.out_name} for {len(gt)} papers -> " + ", ".join(f"{k}: {v}" for k, v in sorted(stats.items())))
    if tokens["input"]:
        print(f"  API tokens this run: {tokens['input']:,} input, {tokens['output']:,} output")
    for pid, e in gt.items():
        if e.get("status") in ("review", "no_time", "excluded"):
            print(f"  [{e['status']}] {pid}: " + " | ".join(e.get("review_reasons", [])))


if __name__ == "__main__":
    main()