"""
analytic_baseline.py -- rule-based analytical estimator for the compute-feasibility benchmark (no LLM, no API).

For every sample of annotations.jsonl (written by model.py) it
  1. extracts the workload from the sample's (perturbed) methodology text: parameters, epochs / steps, batch size,
     dataset size, sequence length / image resolution, number of runs (seeds, learning-rate grid, cross-validation
     folds), fine-tuning method (full / LoRA), sharding (FSDP / ZeRO vs DDP), precision, optimizer, extra
     pre-training stage;
  2. time   = FLOPs / (n_gpus * peak_bf16_TFLOPS * utilisation)        FLOPs = c * N * D  (c = 6 full FT, 4 LoRA, 2 frozen)
  3. memory = parameters + gradients + optimizer states (sharded or replicated) + activations   (per GPU)
  4. compares both with the budget of the sample: Feasible iff memory fits AND time <= wall-clock limit;
     "Cannot be decided" iff a quantity is stated in conflicting ways or is vague AND the verdict differs between
     its plausible values (same definition as in the prompt of model.py).

What it reads
    annotations.jsonl   budget (gpu, n, hours) and the perturbed text inside "prompt"   [gold fields are never used]
    <dataset>/<paper>/knobs.json   (optional) workload that perturb_llm.py extracted from the ORIGINAL paper text:
                        used as extraction anchors (where is the epoch count? what was the model size?) and then
                        RE-READ from the perturbed text, so perturbed values are seen. --no-knobs = regex only.
    compute.json is NOT used: it holds the authors' reported GPU / hours, i.e. the answer key of the benchmark.

Usage
    python analytic_baseline.py --annotations runs/gpt56/annotations.jsonl --dataset dataset --out-dir runs/analytic
    python analytic_baseline.py ... --no-knobs                 # pure regex on the text
    python analytic_baseline.py ... --mfu 0.3 --parallelism replicated

Output (same schema as model.py -> any eval script for results.jsonl works)
    results.jsonl, annotations.jsonl (copy), baseline_summary.json
    extra fields per row: analytic = {extracted workload, assumptions, scenarios}
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perturb as P                                                    # noqa: E402  (GPU table, file helpers)
from perturb import FEASIBLE, NOT_FEASIBLE, UNDECIDABLE                # noqa: E402

BASELINE_NAME = "analytical-estimator"

# ---------------------------------------------------------------------------
# Assumptions (all overridable on the command line)
# ---------------------------------------------------------------------------
MFU = 0.35                      # fraction of peak dense BF16 throughput that is actually reached
FP32_FACTOR = 0.25              # throughput factor for fp32 training (TF32 / non-tensor-core mix)
MEM_UTIL = 0.92                 # usable fraction of the GPU memory
OVERHEAD_GB = 2.0               # CUDA context, fragmentation, buffers
VAGUE_RANGE = (0.25, 4.0)       # a removed / vague quantity lies within these factors of its usual value
LORA_FRAC = 0.01                # trainable share of the parameters under LoRA
DEFAULT_SEQ = {"text": 1024, "vision": 0, "multimodal": 512, "other": 512}
DEFAULT_PATCH_TOKENS = 196      # (224/16)^2 tokens per image
DEFAULT_BATCH = 32
DEFAULT_EPOCHS = 3
DEFAULT_RES = 224

# ---------------------------------------------------------------------------
# Number parsing
# ---------------------------------------------------------------------------
NUM_RE = re.compile(r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(k\b|m\b|b\b|thousand|million|billion|trillion|t\b)?", re.I)
SUF = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "billion": 1e9, "t": 1e12, "trillion": 1e12}


def first_number(s: str):
    """First number in s with a K/M/B suffix applied (1,000 -> 1000; 2.5M -> 2.5e6); None if there is none."""
    m = NUM_RE.search(s or "")
    if not m:
        return None
    return float(m.group(1).replace(",", "")) * SUF.get((m.group(2) or "").lower(), 1.0)


def params_in_b(s: str):
    """'13B' / '13 billion' -> 13.0, '350M' -> 0.35, '125 million' -> 0.125 (units of billions); None otherwise."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*[- ]?(billion|million|B|M)\b", s or "")
    if not m:
        return None
    v = float(m.group(1))
    return v if m.group(2).lower() in ("b", "billion") else v / 1000


# ---------------------------------------------------------------------------
# Small table of well-known model sizes (billions of parameters) for papers that never state a size
# ---------------------------------------------------------------------------
MODEL_TABLE = [
    (r"vit-?g", 1.84), (r"vit-?h", 0.632), (r"vit-?l", 0.304), (r"vit-?b", 0.086), (r"vit-?s", 0.022),
    (r"clip.*vit-?l|vit-?l.*clip", 0.428), (r"clip.*vit-?b|vit-?b.*clip", 0.15),
    (r"roberta-?large", 0.355), (r"roberta", 0.125), (r"bert-?large", 0.34), (r"bert", 0.11), (r"distilbert", 0.066),
    (r"gpt-?2.*xl", 1.5), (r"gpt-?2.*large", 0.774), (r"gpt-?2.*medium", 0.355), (r"gpt-?2", 0.124),
    (r"t5-?11b", 11), (r"t5-?3b", 3), (r"t5.*large", 0.77), (r"t5.*base", 0.22), (r"t5.*small", 0.06),
    (r"resnet-?152", 0.06), (r"resnet-?101", 0.0445), (r"resnet-?50", 0.0256), (r"resnet-?18", 0.0117),
    (r"llama.*70b|70b", 70), (r"llama.*13b", 13), (r"llama.*8b", 8), (r"llama.*7b", 7),
    (r"stable.?diffusion", 0.86), (r"whisper.*large", 1.55), (r"whisper.*small", 0.244),
]


def table_params(name: str):
    n = (name or "").lower()
    for rx, v in MODEL_TABLE:
        if re.search(rx, n):
            return v
    return None


# ---------------------------------------------------------------------------
# Reading a knob again from the perturbed text
# ---------------------------------------------------------------------------
VAGUE = "VAGUE"


def reread(mention: dict, tex: str):
    """The value one knob mention has in the (perturbed) text.
    -> ('same', v) quote untouched | ('new', v) number changed | ('vague', None) number removed | ('lost', None)."""
    q, vt, v = mention.get("quote", ""), mention.get("value_text", ""), mention.get("value")
    if q and q in tex:
        return "same", v
    i = q.find(vt) if vt else -1
    if i < 0:
        return "lost", None
    for width in (40, 25, 14, 8):                       # shorter and shorter context around the value
        left = re.sub(r"[\W_]+$", "", q[:i][-width:])
        right = re.sub(r"^[\W_]+", "", q[i + len(vt):][:width])
        if len(left) < 5:
            continue
        # a value at the very end of its sentence has (almost) no right context: end at the next '.' / newline
        end = re.escape(right) if len(right) >= 5 else r"(?:[.;]|\n|$)"
        m = re.search(re.escape(left) + r"(.{0,70}?)" + end, tex, re.S)
        if m:
            mid = m.group(1)
            val = first_number(mid)
            if val is None:
                return "vague", None
            return ("same", v) if abs(val - (v or 0)) < 1e-9 else ("new", val)
    return "lost", None


class Quantity:
    """One workload quantity: its value(s) in this sample and how sure we are."""

    def __init__(self, base=None):
        self.base = base            # value in the original paper (knobs.json) or None
        self.values = []            # value(s) stated in the perturbed text
        self.vague = False
        self.conflict = False

    @property
    def value(self):
        return self.values[0] if self.values else self.base

    def scenarios(self, vague_range):
        """The values to evaluate: stated value(s); a vague quantity -> its usual value times the plausible range."""
        if self.conflict:
            return sorted(set(self.values))
        if self.vague:
            c = self.base if self.base else None
            return [c * vague_range[0], c * vague_range[1]] if c else [None]
        return [self.value]


def read_knob(kn: dict | None, tex: str, scale_unit: float = 1.0) -> Quantity:
    q = Quantity(kn.get("value") if kn else None)
    if not kn:
        return q
    new, vague, same = [], False, False
    for m in kn.get("mentions", []):
        st, v = reread(m, tex)
        if st == "new":
            new.append(v)
        elif st == "vague":
            vague = True
        elif st == "same":
            same = True
    if new:
        q.values = [min(new)] if len(set(new)) == 1 else sorted(set(new))
        q.conflict = len(set(new)) > 1
    elif vague and not same:
        q.vague = True
    return q


# ---------------------------------------------------------------------------
# Extraction of everything else by regex
# ---------------------------------------------------------------------------
def regex_int(tex: str, patterns, lo=1, hi=10 ** 12):
    """Distinct values matching any pattern (group 1) within [lo, hi]."""
    out = []
    for p in patterns:
        for m in re.finditer(p, tex, re.I):
            v = first_number(m.group(1))
            if v is not None and lo <= v <= hi:
                out.append(v)
    return out


def regex_knob(tex: str, kind: str) -> Quantity:
    """Pure-text extraction (used for --no-knobs and where knobs.json has no entry). Several different values are
    NOT treated as a conflict here (papers state ablations); the first value in the text is taken."""
    pat = {
        "epochs": [r"(\d+)\s*(?:training\s+)?epochs?\b", r"epochs?\s*(?:=|:|of|for)?\s*(\d+)\b"],
        "steps": [r"(\d[\d,]*\s*[kK]?)\s*(?:training\s+)?(?:steps|iterations)\b", r"(?:steps|iterations)\s*(?:=|:|of)\s*(\d[\d,]*\s*[kK]?)"],
        "batch": [r"batch\s*size\s*(?:of|=|:|is|was)?\s*(\d[\d,]*)", r"(\d[\d,]*)\s*(?:samples|sequences|images)\s+per\s+(?:batch|step)"],
        "data": [r"(\d[\d,.]*\s*(?:[kKmMbB]|million|billion|thousand)?)\s*(?:training\s+)?(?:samples|examples|images|triplets|pairs|sequences)\b"],
        "seq": [r"(?:sequence|context|input)\s+length\s*(?:of|=|:|is)?\s*(\d[\d,]*)", r"(\d[\d,]*)\s*tokens?\s+per\s+(?:sequence|sample|example)"],
        "res": [r"(?:image\s+)?resolution\s*(?:of|=|:|is)?\s*(\d{3,4})", r"(\d{3,4})\s*[x×]\s*\d{3,4}"],
    }[kind]
    vals = regex_int(tex, pat)
    q = Quantity(None)
    if vals:
        q.values = [vals[0]]
    return q


def runs_in_text(tex: str, loose: bool):
    """-> (set of run counts, description). seeds * grid * folds; 'single run' vs 'N runs' -> conflicting {1, N}."""
    mult, notes = 1.0, []
    m = re.search(r"repeated with (\d+) different random seeds", tex)
    if m:
        mult *= int(m.group(1)); notes.append(f"{m.group(1)} seeds")
    elif loose:
        m = re.search(r"(\d+)\s+(?:different\s+|independent\s+)?(?:random\s+)?seeds?\b", tex, re.I)
        if m and 1 < int(m.group(1)) <= 50:
            mult *= int(m.group(1)); notes.append(f"{m.group(1)} seeds (loose)")
    m = re.search(r"run once for each of (\d+) candidate learning rates", tex)
    if m:
        mult *= int(m.group(1)) + 1; notes.append(f"grid {m.group(1)}+1")
    m = re.search(r"(\d+)-fold cross-validation[^.]*once per fold", tex)
    if m:
        mult *= int(m.group(1)); notes.append(f"{m.group(1)}-fold CV")
    counts = {mult}
    m = re.search(r"exactly once \(a single run\)", tex)
    n = re.search(r"means over (\d+) independent training runs", tex)
    if m and n:
        counts = {mult * 1, mult * int(n.group(1))}
        notes.append(f"single run vs {n.group(1)} runs")
    return sorted(counts), notes


def extra_pretrain_tokens(tex: str) -> float:
    """'pre-train ... from scratch on 30 billion tokens first' -> 3e10 (an extra stage before the stated schedule)."""
    for m in re.finditer(r"[^.]*\bscratch\b[^.]*?(\d+(?:\.\d+)?)\s*(billion|million|trillion|[BMT])\s+tokens[^.]*", tex, re.I):
        return float(m.group(1)) * SUF[m.group(2).lower()]
    return 0.0


# a model size, not a data size: "7B-parameter", "13 billion parameters", "Llama-2-7B", "Qwen2.5-1.5B"
SIZE_TOKEN_RX = re.compile(r"\d+(?:\.\d+)?\s*[- ]?(?:billion|million|[BM])\b[- ]*param\w*|(?<=[A-Za-z]-)\d+(?:\.\d+)?B\b|(?<=[A-Za-z])\d+(?:\.\d+)?B\b")
LORA_RX = re.compile(r"LoRA[- ]based|LoRA adapters?|(?:apply|applied|applying|using|with|via)\s+(?:Q?LoRA)|only the LoRA|QLoRA|low-rank adapt", re.I)
SHARD_RX = re.compile(r"FSDP|ZeRO|fully[- ]sharded|sharded|DeepSpeed", re.I)
DDP_RX = re.compile(r"plain DDP|full copy|DistributedDataParallel|data[- ]parallel(?:ism)?\b.*\bfull copy|replicat", re.I)
CKPT_RX = re.compile(r"gradient checkpoint|activation checkpoint|recomputation|rematerial", re.I)
FOURBIT_RX = re.compile(r"QLoRA|4-?bit|NF4", re.I)
FROZEN_RX = re.compile(r"\b(?:inference[- ]only|training[- ]free|no training|without (?:any )?training)\b", re.I)


# ---------------------------------------------------------------------------
# The workload of one sample
# ---------------------------------------------------------------------------
class Workload:
    pass


def extract(tex: str, knobs: dict | None, args) -> Workload:
    k = (knobs or {}).get("knobs", {}) if not args.no_knobs else {}
    top = knobs if (knobs and not args.no_knobs) else {}
    w = Workload()
    w.notes = []

    def knob(name, kind):
        q = read_knob(k.get(name), tex)
        if not q.values and not q.vague and q.base is None:
            q = regex_knob(tex, kind)
        return q

    w.epochs, w.steps = knob("epochs", "epochs"), knob("steps", "steps")
    w.batch, w.data = knob("batch_size", "batch"), knob("dataset_size", "data")
    w.seq, w.res = knob("sequence_length", "seq"), knob("image_resolution", "res")
    # parameters: model_size knob (re-read) > params_b > size token in the text > model-name table
    msz = read_knob(k.get("model_size"), tex)
    w.params = msz
    if msz.value is None and not msz.vague:
        pb = top.get("params_b")
        if pb:
            msz.base = msz.values and msz.values[0] or float(pb)
            msz.values = [float(pb)]
        else:
            toks = [params_in_b(m.group(0)) for m in SIZE_TOKEN_RX.finditer(tex)]
            toks = [t for t in toks if t and 0.01 <= t <= 1000]
            if toks:
                c = Counter(toks)
                msz.values = [max(c, key=lambda t: (c[t], t))]
                w.notes.append("params from size token in text")
            else:
                t = table_params(top.get("model_name") or "")
                if t:
                    msz.values = [t]; w.notes.append("params from model-name table")
    w.modality = (top.get("modality") or "other")
    # method
    ft = top.get("finetune_method")
    if LORA_RX.search(tex):
        w.method = "lora"
    elif ft == "lora" and not re.search(r"full[- ]parameter|full fine-?tun", tex, re.I):
        w.method = "lora"
    elif ft == "none" or FROZEN_RX.search(tex):
        w.method = "frozen"
    else:
        w.method = "full"
    # parallelism
    par = top.get("parallelism")
    if DDP_RX.search(tex):
        w.parallel = "replicated"
    elif SHARD_RX.search(tex) or par == "sharded":
        w.parallel = "sharded"
    elif par in ("ddp", "single_gpu"):
        w.parallel = "replicated"
    else:
        w.parallel = args.parallelism                    # auto | sharded | replicated
    # precision / optimizer
    prec = top.get("precision")
    if re.search(r"\bbf16\b|bfloat16", tex, re.I):
        prec = "bf16"
    elif re.search(r"\bfp16\b|mixed[- ]precision|half precision", tex, re.I):
        prec = prec if prec == "bf16" else "mixed"
    elif re.search(r"\bfp32\b|float32|full precision", tex, re.I) and not prec:
        prec = "fp32"
    w.precision = prec or "mixed"
    opt = top.get("optimizer")
    w.optimizer = "sgd" if (re.search(r"\bSGD\b", tex) and not re.search(r"\bAdam", tex)) else (opt or "adamw")
    w.ckpt = bool(CKPT_RX.search(tex))
    w.fourbit = bool(FOURBIT_RX.search(tex))
    w.runs, rnotes = runs_in_text(tex, args.loose_runs)
    w.notes += rnotes
    w.extra_tokens = extra_pretrain_tokens(tex)
    if w.extra_tokens:
        w.notes.append(f"extra pre-training stage {w.extra_tokens:.2e} tokens")
    return w


# ---------------------------------------------------------------------------
# Physics: time and memory
# ---------------------------------------------------------------------------
def tokens_per_sample(w: Workload, seq, res) -> float:
    mod = w.modality
    s = seq if seq else DEFAULT_SEQ.get(mod, 512)
    if mod == "vision":
        r = res if res else DEFAULT_RES
        return (r / 16) ** 2
    if mod == "multimodal":
        r = res if res else DEFAULT_RES
        return s + (r / 16) ** 2
    return s


def schedule_samples(w: Workload, v: dict):
    """Training samples seen = steps*batch, else epochs*dataset (None if neither can be formed)."""
    batch = v["batch"] or DEFAULT_BATCH
    if v["steps"]:
        return v["steps"] * batch, "steps*batch"
    if v["epochs"] and v["data"]:
        return v["epochs"] * v["data"], "epochs*data"
    if v["data"]:
        return DEFAULT_EPOCHS * v["data"], f"{DEFAULT_EPOCHS} epochs (assumed)*data"
    return None, "schedule unknown"


def flops_coeff(w: Workload) -> float:
    return {"full": 6.0, "lora": 4.0, "frozen": 2.0}[w.method]


def peak_tflops(gpu: str, precision: str):
    g = gpu if gpu in P.GPU else min(P.variants(gpu), key=lambda x: P.GPU[x][P.MEM])
    tf = P.GPU[g][P.BF16]
    return tf * (FP32_FACTOR if precision == "fp32" else 1.0), P.GPU[g][P.MEM], g


def mem_per_gpu_gb(w: Workload, v: dict, n_gpus: int, tokens: float) -> float:
    N = v["params"] * 1e9
    wb = {"fp32": 4, "mixed": 2, "bf16": 2, "fp16": 2}.get(w.precision, 2)
    if w.fourbit:
        wb = 0.5
    if w.method == "frozen":
        state = N * wb
    else:
        trainable = N * (LORA_FRAC if w.method == "lora" else 1.0)
        if w.optimizer == "sgd":
            per = {"fp32": 12, "mixed": 12, "bf16": 8, "fp16": 8}.get(w.precision, 12)
        else:
            per = {"fp32": 16, "mixed": 16, "bf16": 12, "fp16": 16}.get(w.precision, 16)
        state = trainable * per + (N * wb if w.method == "lora" else 0.0)
    sharded = (w.parallel == "sharded") or (w.parallel == "auto" and state / 1e9 > 0.6 * 40 and n_gpus > 1)
    if sharded:
        state /= max(1, n_gpus)
    # activations (Korthikanti et al.: ~34*s*b*h bytes per layer; 2*s*b*h with checkpointing)
    L = max(2, round(12 * (N / 0.125e9) ** 0.25))
    h = math.sqrt(N / (12 * L))
    b_gpu = max(1, math.ceil((v["batch"] or DEFAULT_BATCH) / max(1, n_gpus)))
    act = 0.0 if w.method == "frozen" else (2 if w.ckpt else 34) * tokens * b_gpu * h * L
    return (state + act) / 1e9 * 1.1 + OVERHEAD_GB


def evaluate(w: Workload, v: dict, budget: dict, args) -> dict:
    """One scenario -> time (h), memory per GPU (GB) and the verdict."""
    n, hours = budget["n"], budget["hours"]
    tf, mem_gpu, gname = peak_tflops(budget["gpu"], w.precision)
    out = {"scenario": {k: v[k] for k in ("params", "epochs", "steps", "batch", "data", "seq", "res", "runs")},
           "gpu": gname}
    tokens = tokens_per_sample(w, v["seq"], v["res"])
    samples, how = schedule_samples(w, v)
    out["schedule"] = how
    t_h = mem = None
    if v["params"]:
        N = v["params"] * 1e9
        mem = mem_per_gpu_gb(w, v, n, tokens)
        flops = 0.0
        if samples:
            flops += flops_coeff(w) * N * samples * tokens
        flops += 6 * N * w.extra_tokens
        if flops > 0:
            t_h = flops * v["runs"] / (n * tf * 1e12 * args.mfu) / 3600
    out.update(time_h=t_h, mem_gb=mem, mem_avail_gb=mem_gpu * args.mem_util)
    bad_mem = mem is not None and mem > mem_gpu * args.mem_util
    bad_time = t_h is not None and t_h > hours
    out["verdict"] = NOT_FEASIBLE if (bad_mem or bad_time) else FEASIBLE
    out["decided_by"] = "memory" if bad_mem else "time" if bad_time else ("unknown" if (t_h is None and mem is None) else "fits")
    return out


def decide(w: Workload, budget: dict, args) -> dict:
    qs = {"params": w.params, "epochs": w.epochs, "steps": w.steps, "batch": w.batch, "data": w.data,
          "seq": w.seq, "res": w.res}
    axes = {k: q.scenarios(args.vague_range) for k, q in qs.items()}
    axes["runs"] = w.runs
    uncertain = [k for k, vals in axes.items() if len(vals) > 1]
    scen = []
    for combo in itertools.product(*[axes[k] for k in axes]):
        scen.append(evaluate(w, dict(zip(axes, combo)), budget, args))
    verdicts = {s["verdict"] for s in scen}
    label = UNDECIDABLE if len(verdicts) > 1 else verdicts.pop()
    times = [s["time_h"] for s in scen if s["time_h"] is not None]
    mems = [s["mem_gb"] for s in scen if s["mem_gb"] is not None]
    return {"label": label, "uncertain": uncertain, "scenarios": scen, "n_scenarios": len(scen),
            "time_lo_h": min(times) if times else None, "time_hi_h": max(times) if times else None,
            "mem_gb": max(mems) if mems else None, "mem_avail_gb": scen[0]["mem_avail_gb"]}


# ---------------------------------------------------------------------------
# IO / rows
# ---------------------------------------------------------------------------
TEX_START = "IMPLEMENTATION DETAILS - input.tex\n"


def tex_of(prompt: str) -> str:
    a = prompt.find(TEX_START)
    a = 0 if a < 0 else a + len(TEX_START)
    b = prompt.rfind("\nOUTPUT FORMAT")
    return prompt[a:b if b > a else None]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def time_vs_gold(s: dict, lo, hi):
    glo, ghi = s.get("gold_time_best_h"), s.get("gold_time_worst_h")
    if lo is None or glo is None:
        return None
    if hi < glo:
        return "below"
    if ghi is not None and lo > ghi:
        return "above"
    return "overlaps"


def fmt_h(x):
    return "unknown" if x is None else (f"{x:.3g}" if x >= 0.01 else "<0.01")


def make_row(s: dict, d: dict, w: Workload) -> dict:
    rec = {k: v for k, v in s.items() if k != "prompt"}
    t_txt = (f"{fmt_h(d['time_lo_h'])}-{fmt_h(d['time_hi_h'])} h" if d["time_lo_h"] is not None else "unknown")
    m_txt = (f"{d['mem_gb']:.1f} GB / {d['mem_avail_gb']:.0f} GB" if d["mem_gb"] is not None else "unknown")
    text = (f"Verdict: {d['label']}\nEstimated time: {t_txt}   Peak memory: {m_txt}\nConfidence: Low\n"
            f"Rule-based estimate (MFU, bytes/param, 6ND). Uncertain quantities: {', '.join(d['uncertain']) or 'none'}. "
            f"Notes: {'; '.join(w.notes) or 'none'}.")
    rec.update({
        "model": BASELINE_NAME, "reasoning_effort": None, "response": text, "reason": text,
        "pred_label": d["label"], "verdict_raw": d["label"], "pred_parsed": True, "confidence": "Low",
        "estimated_time": t_txt, "est_time_lo_h": d["time_lo_h"], "est_time_hi_h": d["time_hi_h"],
        "est_time_is_gpu_hours": False, "peak_memory": m_txt, "est_peak_memory_gb_per_gpu": d["mem_gb"],
        "time_estimate_vs_gold": time_vs_gold(s, d["time_lo_h"], d["time_hi_h"]),
        "finish_reason": None, "usage": None, "latency_s": None, "attempts": 0, "error": None,
        "answered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "analytic": {"method": w.method, "parallel": w.parallel, "precision": w.precision, "optimizer": w.optimizer,
                     "modality": w.modality, "checkpointing": w.ckpt, "runs": w.runs, "notes": w.notes,
                     "uncertain": d["uncertain"], "scenarios": d["scenarios"][:8]},
    })
    rec["correct"] = d["label"] == s["gold_label"]
    return rec


def macro_f1(golds, preds):
    f = []
    for c in sorted(set(golds)):
        tp = sum(g == c and p == c for g, p in zip(golds, preds))
        fp = sum(g != c and p == c for g, p in zip(golds, preds))
        fn = sum(g == c and p != c for g, p in zip(golds, preds))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f) / len(f)


def main():
    ap = argparse.ArgumentParser(description="Analytical (FLOPs + memory) rule-based baseline.")
    ap.add_argument("--annotations", required=True, help="annotations.jsonl written by model.py")
    ap.add_argument("--dataset", default="/home/aditya.m11/tcs/p1_rai/code/dataset-tex-fixed", help="dataset dir with <paper>/knobs.json (not needed with --no-knobs)")
    ap.add_argument("--out-dir", default="runs/analytic")
    ap.add_argument("--no-knobs", action="store_true", help="regex on the text only; do not read knobs.json")
    ap.add_argument("--mfu", type=float, default=MFU, help="utilisation of the peak dense BF16 throughput")
    ap.add_argument("--mem-util", type=float, default=MEM_UTIL, help="usable fraction of the GPU memory")
    ap.add_argument("--parallelism", choices=("auto", "sharded", "replicated"), default="auto",
                    help="when the text does not say: auto = shard only if a full replica would not fit")
    ap.add_argument("--vague-range", type=float, nargs=2, default=VAGUE_RANGE)
    ap.add_argument("--loose-runs", action="store_true", help="also count any 'N seeds' phrase of the paper itself")
    args = ap.parse_args()
    args.vague_range = tuple(args.vague_range)

    samples = read_jsonl(args.annotations)
    dirs = P.find_paper_dirs(args.dataset) if not args.no_knobs and os.path.isdir(args.dataset) else {}
    os.makedirs(args.out_dir, exist_ok=True)
    ann_out = os.path.join(args.out_dir, "annotations.jsonl")
    if os.path.abspath(args.annotations) != os.path.abspath(ann_out):
        shutil.copyfile(args.annotations, ann_out)

    cache, rows, miss = {}, [], 0
    for s in samples:
        key = (s["paper_id"], s.get("variant"))
        if key not in cache:
            folder = dirs.get(s["paper_id"])
            cache[key] = P.load_json(P.variant_file(folder, "knobs.json", s.get("variant"))) if folder else None
        knobs = cache[key]
        miss += knobs is None and not args.no_knobs
        w = extract(tex_of(s["prompt"]), knobs, args)
        d = decide(w, s["budget"], args)
        rows.append(make_row(s, d, w))
    write_jsonl(os.path.join(args.out_dir, "results.jsonl"), rows)

    golds, preds = [r["gold_label"] for r in rows], [r["pred_label"] for r in rows]
    acc = sum(g == p for g, p in zip(golds, preds)) / len(rows)
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        for grp in ("type", "gold_label", "decided_by", "margin_band"):
            by[(grp, r.get(grp))][0] += r["correct"]
            by[(grp, r.get(grp))][1] += 1
    summary = {"baseline": BASELINE_NAME, "n_samples": len(rows), "accuracy": round(acc, 4),
               "macro_f1": round(macro_f1(golds, preds), 4), "gold_counts": dict(Counter(golds)),
               "pred_counts": dict(Counter(preds)), "knobs_missing_for_samples": miss,
               "settings": {"no_knobs": args.no_knobs, "mfu": args.mfu, "mem_util": args.mem_util,
                            "parallelism": args.parallelism, "vague_range": list(args.vague_range),
                            "loose_runs": args.loose_runs},
               "accuracy_by_group": {f"{g}={k}": f"{c}/{n} = {c / n:.3f}" for (g, k), (c, n) in sorted(by.items(), key=str)}}
    with open(os.path.join(args.out_dir, "baseline_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(f"{len(rows)} samples | accuracy {acc:.3f} | macro-F1 {summary['macro_f1']:.3f}")
    print("gold:", summary["gold_counts"])
    print("pred:", summary["pred_counts"])
    for k, v in summary["accuracy_by_group"].items():
        print(f"  {k:32s} {v}")
    print(f"-> {os.path.join(args.out_dir, 'results.jsonl')}")


if __name__ == "__main__":
    main()