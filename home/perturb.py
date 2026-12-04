"""
perturb.py -- on-the-fly, hard-label perturbations for the compute-feasibility eval (engine 4.3).

CHANGES IN 4.2 (review of the label definition)
  * Prompt: the verdict set is Feasible / Not feasible / Cannot be decided (no "Borderline"); the redacted compute is
    expected and must be estimated.
  * Margin: every instance records its margin = the factor by which a model's time estimate may be off towards the
    deadline and still give the gold verdict (Feasible: deadline / worst case; Not feasible: best case / deadline;
    "memory" when only memory decides). Bands: tight < 1.5 <= medium < 3 <= wide. MARGIN_MODE "spread" (default)
    samples budgets evenly over the bands instead of always the tightest; MIN_MARGIN drops instances below it.
  * Memory: a floor from the verified parameter count (weights; plus gradients and optimizer state when all
    parameters are trained) applies to every instance, so memory can prove "Not feasible". Runs whose GPU count was
    assumed (n_assumed) never prove that memory is sufficient.
  * TRAIN_SHARE_MIN = 0.8: 20% of a reported time may be evaluation / data loading that does not scale.
  * Precision: no bf16 / FlashAttention papers on T4 / V100 / RTX 2080 Ti budgets, no FP8 papers on GPUs without FP8.
  * Stability: each label is recomputed under SENSITIVITY_SETS; instances whose label changes are resampled.
  * Balance: instances whose label is guessable from the budget GPU or GPU direction are dropped to a side file.

CHANGES IN 4.3
  * "Cannot be decided" now also covers MISSING information: a training quantity other than the redacted compute
    (number of epochs / steps, dataset size) that is unstated or vague, when the verdict depends on its value. The
    prompt states this definition. Readings span the rule-defined plausible range VAGUE_RANGE (x0.25 .. x4 of the
    paper's value) -- an ASSUMPTION to state in the paper. Two sources:
      v_<unit>, v_data   perturbation that blurs every mention of the schedule / dataset size
      implicit           the paper itself does not state the schedule (knobs.json schedule_unit "unstated", agreed
                         by both extractors; override with "schedule_stated": true in compute.json): EVERY instance
                         of that paper is labelled over the plausible range.
  * Matched pairs: every "Cannot be decided" instance comes with a twin -- the same edited text and target, a budget
    with at least PAIR_MIN_MARGIN where all readings agree (Feasible or Not feasible). Records carry pair_id /
    pair_role; balancing drops pairs together.
  * New perturbations
      p_model_size  model swapped to a smaller / larger size of the SAME family (MODEL_FAMILIES, or
                    "model_family_sizes" in compute.json). Memory floor scales with the size ratio r; the memory
                    proof scales by r (activations grow no faster than parameters when width and depth grow); work
                    in MODEL_SWAP_WORK x r (an ASSUMPTION on throughput). Needs a verified size and model name.
      p_shard_ddp   FSDP / ZeRO sharding replaced by plain data parallelism: the memory floor is no longer split over
                    the GPUs. Labels from this change are "Not feasible" by memory ONLY, on budgets where time alone
                    would not decide it (never Feasible, never time).
      g_cv          K-fold cross-validation: work in [K-1, K] full runs.
      k_seq / k_res sequence length (only if every sequence is processed at full length) / image resolution, x0.5,
                    x2, x4 (seq). Larger: work in [1 + (L-1) s, Q] with L = linear and Q = worst factor; the memory
                    proof needs Q x the reported memory. Instances with this change are never labelled by memory:
                    "Not feasible" comes from TIME only (budgets where the memory floor fails are not used).
  * Reproducibility: every random draw comes from random.Random seeded with a SHA-256 of (paper, seed, purpose);
    nothing depends on set/dict order or PYTHONHASHSEED. perturb.py writes <out>.manifest.json with the settings,
    the SHA-256 of every input file it read and of the output, so a run can be checked to be identical. Generate the
    instances once and give the same file to every evaluated model (instances never depend on the model).

WHO DOES WHAT
  Rules -- this file. No LLM calls, deterministic:
    1  what to perturb: spec, choice, k per instance (seeded random.Random)
    3  the effect of every choice: work [lo, hi], memory floor/ok multipliers, flops_lb, mem_total_gb
    4  the budget (GPU, count, deadline)                          find_budget / find_budget_up
    5  the label and the written reason                           bounds / label_one / label
    7  the readings of every ambiguity                            critical specs
  LLM, offline, verified -- perturb_llm.py; this file only reads its output files:
    2  where each knob lives in the paper                         <paper>/knobs.json
    6  natural rewrites of rule-chosen changes                    <paper>/perturb_text.json "rewrites"
    7b natural phrasing of rule-defined ambiguities               (blind-checked for every reading)
    8  label-preserving distractors                               <paper>/perturb_text.json "distractors"
  An LLM text is used only if perturb_llm.py verified it; otherwise the template text is used. Choices without
  a template (LoRA <-> full fine-tuning, LLM distractors) are dropped when no verified rewrite exists.
  TEXT_MODE: "template" (never LLM text), "llm" (LLM text where verified), "mixed" (seeded 50/50 where both exist).

PERTURBATION FAMILIES (scope: compute budget, training workload, pipeline structure, ambiguity, distractors)
  budget        GPU type / count / deadline; directions down (slower GPU), same (reported GPU), up (faster)
  workload      k_epochs / k_steps  scale the training schedule (every mention, incl. derived ones), linear
                k_data              dataset size; linear if the schedule is in epochs
                t_data              dataset size with a fixed number of steps: compute unchanged (a trap)
                k_batch             batch size, only if the schedule is in steps (linear; if larger, the memory
                                    proof needs memory scaled by the same factor)
  pipeline      g_seeds, g_grid     repeat the full procedure (n seeds / grid search + final run)
                p_lora_full         LoRA -> full fine-tuning: >= params x bytes/param of state (memory floor); memory
                                    proof = proven base memory + params x FULL_FT_MAX_BYTES
                p_full_lora         full fine-tuning -> LoRA: less memory, 0.6-1.0x compute
                p_scratch           pre-train from scratch on D tokens first: flops_lb = 6 * params * D; the upper
                                    bound and memory proof rest on the SCRATCH_* assumptions
                g_cv                K-fold cross-validation (K runs on (K-1)/K of the data)
                p_model_size        smaller / larger model of the same family (memory floor and work scale)
                p_shard_ddp         FSDP / ZeRO -> plain DDP (Not feasible by memory only)
                k_seq, k_res        sequence length / image resolution (Not feasible by time only)
  ambiguity     g_run_conflict      "trained once" vs "mean over n runs"
                a_<unit>_conflict   the schedule stated with two different values
                v_<unit>, v_data    the schedule / dataset size removed (plausible range VAGUE_RANGE)
  distractor    d_lr, d_llm         learning rate changed / paraphrase / irrelevant detail: label unchanged

GPU MODEL (GPU_MODEL = "roofline", default)
  time ratio between two GPUs lies in [min, max] of the dense BF16 TFLOPS ratio and the memory-bandwidth ratio
  (roofline argument: max(a*x, b*y) is within [min(a,b), max(a,b)] * max(x,y)). This keeps the best case a real
  lower bound (the v3 "compute" model could overstate it, e.g. 4xH100 vs 2xRTX3090 in arXiv 2410.23261).
  "compute": TFLOPS ratio only (assumes full utilisation; tighter, not guaranteed).

LABEL RULES (intervals, never point estimates)
  Feasible            worst-case time <= deadline AND memory proven sufficient
                      (for p_lora_full / p_scratch "proven" is conditional on the stated assumptions; the written
                      reason of a p_scratch verdict names them)
  Not feasible        memory below a hard floor, OR best-case time >= margin x deadline, where
                      margin = 1.0 if the best case comes from a run on the same GPU type (no GPU-ratio uncertainty,
                      the -10% rounding slack is already in the best case), else NF_MARGIN = 1.5
  Cannot be decided   readings all have hard labels and disagree (conflicting statements, or a missing quantity
                      read at both ends of VAGUE_RANGE); always emitted with a decidable twin
  otherwise           no hard label -> resampled, never emitted
  Workload scaling assumes at least TRAIN_SHARE_MIN (default 0.8) of the reported time scales with the schedule;
  the rest (evaluation, data loading) may stay fixed, so a factor f gives work in [min, max](f, 1 + (f - 1) * 0.8).
  Memory: hard floor = max(stated mem_floor_gb, weights of the verified parameter count / GPUs, perturbed state);
  proof of sufficiency = mem_ok_gb (set by a reviewer) or a reported run on GPUs with >= as much memory and a KNOWN
  count (n_assumed runs never prove memory).

  p_lora_full, p_scratch and k_batch choices are used on a paper only if, alone, they can be both Feasible and
  Not feasible on a lower-end or the same GPU (two_sided). On many papers (large model, few GPUs) some are dropped.

FILES PER PAPER (dataset/<arxiv_id>/)
  input.tex           redacted paper                     compute.json   GT (make_gt.py / extract_gt.py)
  knobs.json          step 2 (perturb_llm.py knobs)      perturb_text.json  steps 6/7b/8 (perturb_llm.py texts)

OPTIONAL REVIEWER FIELDS IN compute.json
  params_b, weight_bytes      parameter count (billions) / bytes per parameter for the memory floor
  mem_ok_gb                   per-GPU memory proven sufficient (e.g. the paper states its peak memory)
  exclude_gpus                budget GPUs that cannot run the paper as written
  schedule_stated             true if the paper does state its training length (overrides an "unstated" extraction)
  model_family_sizes          sizes (billions) that exist in the main model's family (overrides MODEL_FAMILIES)

VARIANTS (several targets of one paper, e.g. the same method trained on different datasets)
  compute.json may hold "variants": [{"id": "gen1", "target": ..., "runs": [...], "insert_after": ..., ...}, ...].
  Each variant is labelled from its OWN runs only (never from another variant's), inherits every paper-level field
  it does not set, has its own knobs.<id>.json / perturb_text.<id>.json, and gets n_per_paper / #variants instances
  (instance ids '<paper>@<id>:...'). Several hardware configurations of ONE target stay in that target's runs.
  Per-paper (or per-variant) "gpu_direction": "same" restricts budgets to the reported GPU types.

    python perturb.py --dataset dataset --n-per-paper 10 --out labels.jsonl            # GT from compute.json
    python perturb.py --dataset dataset --gt gt.json --text-mode template ...
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import itertools
import json
import math
import os
import random
import re
from dataclasses import dataclass, field
from typing import Optional

ENGINE_VERSION = "4.3.2"
NF_MARGIN = 1.5            # best case must exceed the deadline by this factor for "Not feasible" (GPU changed)
SAME_HW_MARGIN = 1.0       # ... and by this factor when the best case is on the reported GPU type
ROUND_SLACK = 0.10         # reported times are rounded: +-10%
DEAD_ZONE = (1 / (1 + ROUND_SLACK), 1 / (1 - ROUND_SLACK))   # factors this close to 1 cannot change a label
TRAIN_SHARE_MIN = 0.8      # minimum share of the reported time that scales with the training schedule
GPU_RATIO_ERR = 0.0        # widen every cross-GPU time ratio by this relative error (used by the stability check)

# Margin of an instance (see bounds_margin): how far a time estimate may err towards the deadline.
MIN_MARGIN = 1.0           # instances whose margin is below this are not emitted (1.0 = no filter)
MARGIN_MODE = "spread"     # "spread": budgets sampled evenly over the margin bands; "tight": always the tightest
MARGIN_BANDS = (("tight", 1.0, 1.5), ("medium", 1.5, 3.0), ("wide", 3.0, math.inf))

# Labels must survive these alternative assumptions (keys are module globals). Instances whose label changes
# under any set are resampled when REQUIRE_STABLE is True; the outcome is stored in the record either way.
SENSITIVITY_SETS = {
    "round_slack_0.2": {"ROUND_SLACK": 0.2},
    "train_share_0.6": {"TRAIN_SHARE_MIN": 0.6},
    "gpu_ratio_15pct": {"GPU_RATIO_ERR": 0.15},
}
BUILD_TIME_KEYS = ("TRAIN_SHARE_MIN",)   # globals that are read while the specs are built (not only when labelling)
REQUIRE_STABLE = True

# Hardware a paper's stated precision / kernels need. Only budget GPUs are filtered; reported GPUs always stay.
NO_BF16 = ("T4", "V100-16GB", "V100-32GB", "RTX2080Ti")      # no BF16 tensor cores, no FlashAttention-2
FP8_GPUS = ("L4", "RTX4090", "RTX5090", "L40", "L40S", "H100-PCIe", "H100-80GB", "H800-80GB", "H20", "H200",
            "GH200-96GB", "GH200-144GB", "B200", "MI300X")
BF16_RE = re.compile(r"\bbf16\b|bfloat[- ]?16|flash[- ]?attention", re.I)
FP8_RE = re.compile(r"\bfp8\b|\bfloat8\b|transformer engine", re.I)
QUANT4_RE = re.compile(r"\bQLoRA\b|\b4[- ]?bit\b|\bnf4\b|\bint4\b", re.I)
QUANT8_RE = re.compile(r"\b8[- ]?bit\b|\bint8\b|\bfp8\b|\bfloat8\b", re.I)
FEASIBLE, NOT_FEASIBLE, UNDECIDABLE = "Feasible", "Not feasible", "Cannot be decided"
P_UP, P_SAME = 0.2, 0.3    # direction mix for gpu_direction="mixed" (rest: down)

SCHEDULE_FACTORS = (0.5, 0.75, 1.2, 1.5, 2.0, 3.0)
DATA_FACTORS = (0.5, 0.75, 1.5, 2.0)
BATCH_FACTORS = (0.5, 2.0)
LORA_FULL_WORK = (1.0, 1.6)   # full FT adds the weight-gradient pass (~1/3 of fwd+bwd) and the optimizer step
FULL_LORA_WORK = (0.6, 1.0)
# Upper bounds that let p_lora_full / p_scratch be Feasible. They are ASSUMPTIONS (not measurements): review them.
FULL_FT_MAX_BYTES = 16.0     # <= bytes/parameter ADDED by full FT (fp32 weights + grads + 2 Adam moments)
SCRATCH_FLOPS_UB = 8.0       # pre-training costs <= this x params x tokens FLOPs (the lower bound uses 6)
SCRATCH_MIN_EFF = 0.2        # pre-training reaches >= this share of dense BF16 peak; 0 = never build p_scratch
SCRATCH_MEM_HEADROOM = 1.5   # pre-training fits if per-GPU memory >= this x unsharded state at FULL_FT_MAX_BYTES
CHECK_VERSION = 2            # LLM distractors need this meaning check (or "reviewed": true)

# 4.3 -- missing information, matched pairs, new perturbations
VAGUE_RANGE = (0.25, 4.0)    # ASSUMPTION: an unstated schedule / dataset size lies within these factors of the paper's
PAIR_MIN_MARGIN = 2.0        # the decidable twin of a "Cannot be decided" instance needs at least this margin
PAIRS = True                 # emit a twin for every "Cannot be decided" instance (no twin found: no instance)
CV_FOLDS = (3, 5, 10)
SEQ_FACTORS = (0.5, 2.0, 4.0)
RES_FACTORS = (0.5, 2.0)
MODEL_SWAP_WORK = (0.7, 1.5) # ASSUMPTION: time of the swapped model / time of the reported one lies in this x r
                             # (r = parameter ratio); larger models are never faster, smaller ones never slower
# Sizes (billions) of released models per family, matched against the verified model name. CHECK against the model
# cards before use; a paper-specific list in compute.json ("model_family_sizes") takes precedence.
MODEL_FAMILIES = (
    ("Llama-3.2", r"llama[\s_-]*3\.2(?![\d])", (1, 3)),
    ("Llama-3.1", r"llama[\s_-]*3\.1(?![\d])", (8, 70, 405)),
    ("Llama-3", r"llama[\s_-]*3(?![.\d])", (8, 70)),
    ("Llama-2", r"llama[\s_-]*2(?![.\d])", (7, 13, 70)),
    ("Code Llama", r"code[\s_-]*llama", (7, 13, 34, 70)),
    ("Qwen3", r"qwen[\s_-]*3(?![.\d])(?![\s_-]*(?:coder|math|vl))", (0.6, 1.7, 4, 8, 14, 32)),
    ("Qwen2.5", r"qwen[\s_-]*2\.5(?![\s_-]*(?:coder|math|vl))", (0.5, 1.5, 3, 7, 14, 32, 72)),
    ("Qwen2", r"qwen[\s_-]*2(?![.\d])(?![\s_-]*(?:coder|math|vl|audio))", (0.5, 1.5, 7, 72)),
    ("Gemma-3", r"gemma[\s_-]*3", (1, 4, 12, 27)),
    ("Gemma-2", r"gemma[\s_-]*2", (2, 9, 27)),
    ("Pythia", r"pythia", (0.07, 0.16, 0.41, 1.0, 1.4, 2.8, 6.9, 12)),
    ("OPT", r"\bopt\b", (0.125, 0.35, 1.3, 2.7, 6.7, 13, 30, 66)),
    ("OLMo-2", r"olmo[\s_-]*2", (1, 7, 13, 32)),
    ("Phi-3", r"phi[\s_-]*3(?![.\d])", (3.8, 7, 14)),
    ("T5", r"\b(?:flan[\s_-]*)?t5\b", (0.06, 0.22, 0.77, 3, 11)),
)
SIZE_MATCH_TOL = 0.15        # the verified parameter count must be within 15% of a listed size
LORA_TERMS = r"\b(?:Q?LoRA|PEFT)\b|low[- ]rank|\badapters?\b|\brank\b"

GPU_MODEL = "roofline"
TEXT_MODE = "mixed"
GPU_DIRECTIONS = ("mixed", "down", "same", "up", "any")
USABLE = ("auto", "reviewed")
DEFAULT_TARGET = "Run the complete training pipeline described in the methodology."


def set_gpu_model(m: str) -> None:
    global GPU_MODEL
    m = "roofline" if m == "conservative" else m
    if m not in ("compute", "roofline"):
        raise ValueError(f"gpu model must be 'roofline' or 'compute', got {m!r}")
    GPU_MODEL = m


def set_text_mode(m: str) -> None:
    global TEXT_MODE
    if m not in ("template", "llm", "mixed"):
        raise ValueError(f"text mode must be template / llm / mixed, got {m!r}")
    TEXT_MODE = m


def set_scratch_min_eff(x: float) -> None:
    global SCRATCH_MIN_EFF
    if not 0 <= x <= 1:
        raise ValueError("scratch min efficiency must be in [0, 1]")
    SCRATCH_MIN_EFF = x


def set_train_share(s: float) -> None:
    global TRAIN_SHARE_MIN
    if not 0 < s <= 1:
        raise ValueError("train share must be in (0, 1]")
    TRAIN_SHARE_MIN = s


def set_margin(min_margin: float, mode: str) -> None:
    global MIN_MARGIN, MARGIN_MODE
    if min_margin < 1.0:
        raise ValueError("min margin must be >= 1")
    if mode not in ("spread", "tight"):
        raise ValueError(f"margin mode must be 'spread' or 'tight', got {mode!r}")
    MIN_MARGIN, MARGIN_MODE = min_margin, mode


def set_require_stable(flag: bool) -> None:
    global REQUIRE_STABLE
    REQUIRE_STABLE = bool(flag)


def set_pairs(flag: bool, min_margin: float = PAIR_MIN_MARGIN) -> None:
    global PAIRS, PAIR_MIN_MARGIN
    if min_margin < 1.0:
        raise ValueError("pair min margin must be >= 1")
    PAIRS, PAIR_MIN_MARGIN = bool(flag), float(min_margin)


def seeded_rng(*parts) -> random.Random:
    """The ONLY way this module makes randomness: random.Random seeded from a SHA-256 of the parts, so a draw depends
    on nothing but its inputs (not on PYTHONHASHSEED, the platform, the evaluated model or earlier draws)."""
    key = ":".join(str(x) for x in parts)
    return random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))


@contextlib.contextmanager
def assumptions(**overrides):
    """Temporarily replace module-level assumptions (e.g. ROUND_SLACK=0.2); restored afterwards."""
    g = globals()
    unknown = [k for k in overrides if k not in g]
    if unknown:
        raise KeyError(f"unknown assumption(s): {unknown}")
    old = {k: g[k] for k in overrides}
    try:
        g.update(overrides)
        yield
    finally:
        g.update(old)


# ---------------------------------------------------------------------------
# GPUs: dense BF16 TFLOPS, best dense TFLOPS at any precision (FP8 where supported;
# only for absolute FLOP lower bounds), memory GB, bandwidth TB/s, display name.
# Approximate public figures -- check once against datasheets.
# ---------------------------------------------------------------------------
GPU = {
    "T4":          (65,   65,   16,  0.32, "NVIDIA T4"),
    "L4":          (121,  242,  24,  0.30, "NVIDIA L4"),
    "V100-16GB":   (125,  125,  16,  0.90, "NVIDIA V100 16GB"),
    "V100-32GB":   (125,  125,  32,  0.90, "NVIDIA V100 32GB"),
    "RTX2080Ti":   (54,   54,   11,  0.62, "NVIDIA RTX 2080 Ti"),
    "RTX3090":     (71,   71,   24,  0.94, "NVIDIA RTX 3090"),
    "RTX4090":     (165,  330,  24,  1.01, "NVIDIA RTX 4090"),
    "RTX5090":     (209,  419,  32,  1.79, "NVIDIA RTX 5090"),            # approximate -- check datasheet
    "A10":         (125,  125,  24,  0.60, "NVIDIA A10"),
    "A40":         (150,  150,  48,  0.70, "NVIDIA A40"),
    "RTXA6000":    (155,  155,  48,  0.77, "NVIDIA RTX A6000"),
    "L40":         (181,  362,  48,  0.86, "NVIDIA L40"),
    "L40S":        (362,  733,  48,  0.86, "NVIDIA L40S"),
    "A100-40GB":   (312,  312,  40,  1.56, "NVIDIA A100 40GB"),
    "A100-80GB":   (312,  312,  80,  2.04, "NVIDIA A100 80GB"),
    "A800-80GB":   (312,  312,  80,  2.04, "NVIDIA A800 80GB"),
    "H100-PCIe":   (756,  1513, 80,  2.00, "NVIDIA H100 80GB PCIe"),
    "H100-80GB":   (989,  1979, 80,  3.35, "NVIDIA H100 80GB SXM"),
    "H800-80GB":   (989,  1979, 80,  3.35, "NVIDIA H800 80GB"),
    "H20":         (148,  296,  96,  4.00, "NVIDIA H20 96GB"),            # approximate -- check datasheet
    "H200":        (989,  1979, 141, 4.80, "NVIDIA H200 141GB"),
    "GH200-96GB":  (989,  1979, 96,  4.00, "NVIDIA GH200 96GB"),          # approximate -- check datasheet
    "GH200-144GB": (989,  1979, 144, 4.90, "NVIDIA GH200 144GB"),
    "B200":        (2250, 4500, 180, 8.00, "NVIDIA B200 180GB"),
    "MI250X":      (383,  383,  128, 3.20, "AMD MI250X 128GB"),
    "MI300X":      (1307, 2615, 192, 5.30, "AMD MI300X 192GB"),
}
BF16, BEST, MEM, BW, NAME = range(5)
ALIASES = {                      # unknown variant -> all candidates
    "A100": ["A100-40GB", "A100-80GB"], "V100": ["V100-16GB", "V100-32GB"],
    "H100": ["H100-PCIe", "H100-80GB"], "A800": ["A800-80GB"], "H800": ["H800-80GB"],
    "GH200": ["GH200-96GB", "GH200-144GB"],
}
BUDGET_GPUS = [g for g in GPU if g not in ("A800-80GB", "H800-80GB", "H100-PCIe", "RTX2080Ti", "A10", "L40", "H20",
                                          "GH200-96GB", "GH200-144GB", "RTX5090")]


# GPU_RE = re.compile(
#     r"(?<![A-Z0-9])(B200|GH200|H200|H100|H800|H20(?!\d)|A100|A800|RTX\s?A6000|A6000|A40|A10(?!0)|L40S|L40(?!S)|"
#     r"L4(?!0)|T4(?!0)|V100|(?:RTX\s?)?(?:5090|4090|3090|2080\s?TI)|MI250X|MI300X)", re.I)

GPU_RE = re.compile(
    r"(?<![A-WYZ0-9])(?<!\DX)(B200|GH200|H200|H100|H800|H20(?!\d)|A100|A800|RTX\s?A6000|A6000|A40|A10(?!0)|L40S|L40(?!S)|"
    r"L4(?!0)|T4(?!0)|V100|(?:RTX\s?)?(?:5090|4090|3090|2080\s?TI)|MI250X|MI300X)", re.I)
    
def canon_gpu(s: str) -> str:
    """'NVIDIA A100 80GB' -> 'A100-80GB'; 'A100' -> 'A100' (variant unknown, handled conservatively)."""
    u = s.upper()
    m = GPU_RE.search(u)
    if not m:
        raise ValueError(f"unknown GPU name: {s!r}")
    fam = re.sub(r"\s|RTX", "", m.group(1).upper())
    rest = u[m.end():m.end() + 16]
    mem = re.match(r"[\s-]*(?:SXM\d?|PCIE)?[\s-]*(\d{2,3})\s*G", rest)
    mem = mem.group(1) if mem else None
    if fam == "H100":
        if "PCIE" in rest:
            return "H100-PCIe"
        return "H100-80GB" if "SXM" in rest else "H100"
    if fam == "GH200":
        return {"96": "GH200-96GB", "144": "GH200-144GB"}.get(mem, "GH200")
    if fam in ("A100", "V100"):
        cand = f"{fam}-{mem}GB"
        return cand if cand in GPU else fam
    return {"A800": "A800-80GB", "H800": "H800-80GB", "A6000": "RTXA6000", "4090": "RTX4090", "3090": "RTX3090",
            "5090": "RTX5090",
            "2080TI": "RTX2080Ti"}.get(fam, fam)


def variants(g: str) -> list:
    return ALIASES.get(g, [g])


def slowdown(ref: str, dst: str, gpu_bound: bool) -> tuple[float, float]:
    """Interval for time_on_dst / time_on_ref; ref may be an alias (all variants considered).

    "roofline": [min, max] of the compute ratio and the bandwidth ratio (a real bound if the run is limited by
    either). "compute": compute ratio only. gpu_bound == False (RL envs, data loading, ...): the GPU cannot make
    it faster than reported, and need not make it slower.
    """
    lo, hi = math.inf, 0.0
    for v in variants(ref):
        c = GPU[v][BF16] / GPU[dst][BF16]
        cand = (c,) if GPU_MODEL == "compute" else (c, GPU[v][BW] / GPU[dst][BW])
        if v != dst and GPU_RATIO_ERR:          # spec-table error: only between different GPUs
            cand = (min(cand) / (1 + GPU_RATIO_ERR), max(cand) * (1 + GPU_RATIO_ERR))
        lo, hi = min(lo, *cand), max(hi, *cand)
    if not gpu_bound:
        lo, hi = min(lo, 1.0), max(hi, 1.0)
    return lo, hi


def display(g: str) -> str:
    return GPU[g][NAME] if g in GPU else f"NVIDIA {g} (variant unknown)"


def state_bytes_floor(optimizer: Optional[str], precision: Optional[str]) -> float:
    """Smallest plausible bytes per parameter for weights + gradients + optimizer state when ALL parameters are
    trained, given what the paper states (activations come on top, so this is a lower bound)."""
    adam = optimizer in ("adam", "adamw")
    if adam and precision in ("mixed", "fp32"):
        return 16.0      # 16-bit weights + 16-bit grads + fp32 master + 2 fp32 Adam moments (or fp32 throughout)
    if adam:
        return 8.0       # everything in 16 bit (most frugal reading of "Adam" without a stated precision)
    if optimizer == "sgd":
        return 8.0 if precision == "fp32" else 4.0
    return 4.0           # 16-bit weights + 16-bit gradients, nothing else


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class Run:
    """A reported run. n may be unknown (None); then either wall hours or GPU-hours is known."""
    gpu: str
    n: Optional[int]
    hours: Optional[float]       # wall-clock
    gpu_h: Optional[float]       # total GPU-hours
    bound: str = "approx"        # approx | upper | lower
    n_assumed: bool = False      # n = 1 was assumed for a GPU-hours time: safe for time, never a memory proof

    def __str__(self):
        if self.n_assumed and self.gpu_h:
            return f"{self.gpu_h:g} GPU-h on {self.gpu} (GPU count unknown)"
        if self.n and self.hours:
            return f"{self.hours:g} h on {self.n}x {self.gpu}"
        if self.gpu_h:
            return f"{self.gpu_h:g} GPU-h on {self.gpu} (GPU count unknown)"
        return f"{self.hours:g} h on {self.gpu} (GPU count unknown)"


@dataclass
class Anchor:
    target: str
    runs: list
    lower_runs: list = field(default_factory=list)
    gpu_bound: bool = True
    replicated: bool = False
    mem_floor_gb: float = 0.0
    mem_ok_gb: Optional[float] = None
    weights_gb: float = 0.0              # weights of the verified parameter count, summed over all GPUs
    weights_note: str = ""
    excluded_gpus: tuple = ()            # budget GPUs the paper's precision / kernels rule out
    excluded_note: str = ""
    implicit: list = field(default_factory=list)   # readings every instance gets (the paper leaves a quantity open)
    implicit_note: str = ""


@dataclass
class Effect:
    work: tuple = (1.0, 1.0)
    floor: float = 1.0
    ok: float = 1.0
    flops_lb: float = 0.0
    mem_total_gb: float = 0.0     # absolute lower bound on model/optimizer state over all GPUs (divided if sharded)
    note: str = ""
    flops_ub: float = math.inf    # upper bound on the FLOPs of the extra stage (read only if flops_lb > 0)
    mem_add_gb: float = 0.0       # memory needed ON TOP of the proven base memory
    mem_min_ok_gb: float = 0.0    # the memory proof also needs at least this much per GPU
    params_scale: float = 1.0     # the trained model's parameter count changes by this factor (scales the floor)
    replicated: Optional[bool] = None   # True: the perturbed pipeline holds the full model on every GPU (no sharding)
    nf_memory_only: bool = False  # this reading may only be labelled "Not feasible", and only where memory alone
                                  # decides it (time would not): no Feasible, no time label
    nf_time_only: bool = False    # this reading may not be labelled by memory: "Not feasible" must come from time

    def extra_ub(self) -> float:
        return self.flops_ub if self.flops_lb > 0 else 0.0

    def __mul__(self, o: "Effect") -> "Effect":
        lb = self.flops_lb + o.flops_lb
        return Effect((self.work[0] * o.work[0], self.work[1] * o.work[1]), self.floor * o.floor,
                      self.ok * o.ok, lb, max(self.mem_total_gb, o.mem_total_gb),
                      " + ".join(x for x in (self.note, o.note) if x),
                      self.extra_ub() + o.extra_ub() if lb > 0 else math.inf,
                      self.mem_add_gb + o.mem_add_gb, max(self.mem_min_ok_gb, o.mem_min_ok_gb),
                      self.params_scale * o.params_scale,
                      o.replicated if o.replicated is not None else self.replicated,
                      self.nf_memory_only or o.nf_memory_only, self.nf_time_only or o.nf_time_only)

    def is_noop(self) -> bool:
        return (self.work == (1.0, 1.0) and self.floor == 1 and self.ok == 1 and self.flops_lb == 0
                and self.mem_total_gb == 0 and self.mem_add_gb == 0 and self.mem_min_ok_gb == 0
                and self.params_scale == 1 and self.replicated is None and not self.nf_memory_only
                and not self.nf_time_only)


@dataclass
class Edit:
    kind: str
    a: str = ""
    b: str = ""


@dataclass
class Choice:
    note: str
    edits: list                                   # template edits (rules)
    readings: list
    key: str = ""                                 # stable id; LLM rewrites are stored under it
    template: bool = True                         # False: only an LLM rewrite can realise this choice
    instruction: Optional[str] = None             # what an LLM rewrite must express (rules-generated)
    check: Optional[dict] = None                  # blind question + expected answers (verifier)
    allow: dict = field(default_factory=dict)     # numbers a rewrite may add / remove, forbidden / required terms
    context_quotes: list = field(default_factory=list)   # where in the paper the change belongs
    always: list = field(default_factory=list)    # edits applied whatever the text source (e.g. the target)
    llm_edits: Optional[list] = None              # verified rewrite, attached by make_paper


@dataclass
class Spec:
    id: str
    category: str
    group: str
    choices: list
    critical: bool = False


@dataclass
class Paper:
    paper_id: str
    tex: str
    anchor: Anchor
    specs: list
    variant: Optional[str] = None      # one of several targets of the same paper (entry["variants"])
    alts: dict = field(default_factory=dict, repr=False)   # sensitivity set -> Paper built under it

    @property
    def key(self) -> str:
        """Seed key: the paper id, plus '@<variant>' for a variant (so variants draw independently)."""
        return self.paper_id + (f"@{self.variant}" if self.variant else "")


@dataclass
class Budget:
    gpu: str
    n: int
    hours: float

    def render(self) -> str:
        g, h = GPU[self.gpu], self.hours
        t = (f"{h:g} hours ({round(h * 60)} minutes)" if h < 1 else
             f"{h:g} hours" if h < 72 else f"{h:g} hours (about {h / 24:.1f} days)")
        return f"{self.n}x {g[NAME]} ({g[MEM]} GB memory each); wall-clock limit {t}; {self.n * h:g} GPU-hours in total"


def _h(s: str) -> str:
    return hashlib.sha256((s or "").encode()).hexdigest()[:8]


# ---------------------------------------------------------------------------
# Building a Paper from tex + GT entry (+ knobs.json, perturb_text.json)
# ---------------------------------------------------------------------------
def _runs(lst):
    out = []
    for r in lst or []:
        n = int(r["n"]) if r.get("n") not in (None, "") else None
        hours = float(r["hours"]) if r.get("hours") is not None else None
        gpu_h = float(r["gpu_hours"]) if r.get("gpu_hours") is not None else None
        if n and hours is None and gpu_h is not None:
            hours = gpu_h / n
        if n and gpu_h is None and hours is not None:
            gpu_h = n * hours
        if hours is None and gpu_h is None:
            raise ValueError(f"run without hours or gpu_hours: {r}")
        out.append(Run(canon_gpu(r["gpu"]), n, hours, gpu_h, r.get("bound", "approx"), bool(r.get("n_assumed"))))
    return out


OFFLOAD_RE = re.compile(r"offload|ZeRO[- ]?Infinity", re.I)


def _usable_knobs(knobs: Optional[dict]) -> dict:
    return knobs if (knobs or {}).get("status") in USABLE else {}


def bytes_per_param(entry: dict, knobs: Optional[dict], tex: str) -> tuple:
    """-> (bytes per parameter of the memory floor, what they cover, why). Lower bound, activations not included:
      "weight_bytes" in the GT entry, if set;
      else the most frugal weight storage the text allows: 0.5 (QLoRA / 4-bit mentioned), 1 (8-bit / FP8);
      else, if ALL parameters are trained (verified finetune_method full / none) and nothing suggests offloading:
        weights + gradients + optimizer state, state_bytes_floor(optimizer, precision) (>= 4);
      else 2 (16-bit weights)."""
    k = _usable_knobs(knobs)
    if entry.get("weight_bytes") is not None:
        return float(entry["weight_bytes"]), "state", "stated in compute.json"
    if QUANT4_RE.search(tex):
        return 0.5, "weights", "4-bit weights possible (QLoRA / 4-bit mentioned)"
    if QUANT8_RE.search(tex):
        return 1.0, "weights", "8-bit weights possible (8-bit / FP8 mentioned)"
    if k.get("finetune_method") in ("full", "none") and not OFFLOAD_RE.search(tex):
        return (state_bytes_floor(k.get("optimizer"), k.get("precision")), "weights, gradients and optimizer state",
                f"all parameters trained; optimizer {k.get('optimizer') or 'unstated'}, "
                f"precision {k.get('precision') or 'unstated'}")
    return 2.0, "weights", "16-bit weights"


def model_params(entry: dict, knobs: Optional[dict]) -> tuple:
    """-> (verified parameter count in billions or None, source)."""
    if entry.get("params_b"):
        return float(entry["params_b"]), "compute.json"
    p = _usable_knobs(knobs).get("params_b")
    return (float(p), "knobs.json") if p else (None, "")


def weights_floor(entry: dict, knobs: Optional[dict], tex: str) -> tuple:
    """-> (GB of model state over all GPUs, note): params x bytes_per_param, a lower bound on memory."""
    p, src = model_params(entry, knobs)
    if not p:
        return 0.0, ""
    bpw, what, why = bytes_per_param(entry, knobs, tex)
    return p * bpw, f"{what} of {p:g}B parameters ({src}) x {bpw:g} bytes ({why})"


def family_sizes(entry: dict, knobs: Optional[dict], p: float) -> tuple:
    """-> (family name, sizes in billions, nominal size of the paper's model) or (None, (), None). The family comes
    from "model_family_sizes" in compute.json or from MODEL_FAMILIES matched against the VERIFIED model name; the
    verified parameter count must match one listed size within SIZE_MATCH_TOL."""
    if entry.get("model_family_sizes"):
        fam, sizes = "compute.json", tuple(sorted(float(x) for x in entry["model_family_sizes"]))
    else:
        name = _usable_knobs(knobs).get("model_name") or ""
        hit = next(((f, sz) for f, rx, sz in MODEL_FAMILIES if name and re.search(rx, name, re.I)), None)
        if not hit:
            return None, (), None
        fam, sizes = hit[0], tuple(float(x) for x in hit[1])
    nominal = min(sizes, key=lambda x: abs(x - p))
    if abs(nominal - p) > SIZE_MATCH_TOL * nominal:
        return None, (), None
    return fam, sizes, nominal


def hw_exclusions(entry: dict, knobs: Optional[dict], tex: str, runs: list) -> tuple:
    """Budget GPUs the paper's precision / kernels rule out (never a GPU the paper itself reports)."""
    k = _usable_knobs(knobs)
    excl, why = set(entry.get("exclude_gpus", [])), []
    if excl:
        why.append("listed in compute.json")
    if k.get("precision") == "bf16" or BF16_RE.search(tex):
        excl |= set(NO_BF16)
        why.append("bf16 / FlashAttention needs Ampere or newer")
    if FP8_RE.search(tex):
        excl |= set(GPU) - set(FP8_GPUS)
        why.append("FP8 needs Ada / Hopper or newer")
    reported = {v for r in runs for v in variants(r.gpu)}
    excl -= reported
    return tuple(sorted(excl)), "; ".join(why)


def _edit(e: dict) -> Edit:
    k = e["kind"]
    if k == "replace":
        return Edit(k, e["old"], e["new"])
    if k == "insert_after":
        return Edit(k, e["anchor"], e["text"])
    if k == "delete_between":
        return Edit(k, e["start"], e["end"])
    if k in ("append", "target"):
        return Edit(k, "", e["text"])
    raise ValueError(f"unknown edit kind {k}")


def _effect(r: dict) -> Effect:
    return Effect(tuple(r.get("work", (1, 1))), r.get("floor", 1.0),
                  math.inf if r.get("ok") in ("inf", math.inf) else r.get("ok", 1.0),
                  float(r.get("flops_lb", 0.0)), float(r.get("mem_total_gb", 0.0)), r.get("note", ""))


def _spec(d: dict) -> Spec:
    choices = [Choice(c.get("note", d["id"]), [_edit(e) for e in c.get("edits", [])],
                      [_effect(r) for r in c.get("readings", [{}])], key=f"{d['id']}:{i}")
               for i, c in enumerate(d["choices"])]
    return Spec(d["id"], d.get("category", ""), d.get("group", d["id"]), choices, d.get("critical", False))


def generic_specs(entry: dict) -> list:
    """Perturbations that only need one insertion sentence from the training details."""
    anchor = entry.get("insert_after")
    if not anchor:
        return []
    off = set(entry.get("disable_generic", []))
    S = []
    ch = []
    for n in (3, 5, 8, 10):
        ins = (f"State, naturally integrated into the training details, that the complete training procedure is "
               f"repeated with {n} different random seeds and that every reported number is the mean over these "
               f"{n} runs.")
        ch.append(Choice(
            f"x{n} seeds",
            [Edit("insert_after", anchor, f"The complete training procedure is repeated with {n} different random "
                                          f"seeds, and every reported number is the mean over these {n} runs.")],
            [Effect(work=(n, n))], key=f"g_seeds:{_h(ins)}", instruction=ins,
            check={"question": "How many complete training runs (with different random seeds) does the text "
                               "describe for each reported result?", "values": [str(n)]},
            allow={"add": [n], "remove": []}, context_quotes=[anchor]))
    S.append(Spec("g_seeds", "pipeline", "seeds", ch))
    ch = []
    for k in (3, 4, 6):
        ins = (f"State naturally that the learning rate is selected by a grid search in which the complete training "
               f"procedure is run once for each of {k} candidate learning rates, followed by one more complete run "
               f"with the selected value. Do not list the candidate values.")
        ch.append(Choice(
            f"grid search over {k} learning rates + final run",
            [Edit("insert_after", anchor, f"The learning rate is chosen by a grid search: the complete training "
                                          f"procedure is first run once for each of {k} candidate learning rates, "
                                          f"and then once more with the selected value.")],
            [Effect(work=(k + 1, k + 1))], key=f"g_grid:{_h(ins)}", instruction=ins,
            check={"question": "In total, how many complete runs of the training procedure are performed "
                               "(learning-rate search plus the final run)?", "values": [str(k + 1)]},
            allow={"add": [k, k + 1], "remove": []}, context_quotes=[anchor]))
    S.append(Spec("g_grid", "pipeline", "grid", ch))
    ch = []
    for k in CV_FOLDS:                       # K folds, each on (K-1)/K of the data: K-1 (epochs) .. K (steps) runs
        ins = (f"State naturally, integrated into the training details, that results are obtained with {k}-fold "
               f"cross-validation: the complete training procedure is run once per fold, each time on the other "
               f"{k - 1} folds, and every reported number is the mean over the {k} folds.")
        ch.append(Choice(
            f"{k}-fold cross-validation",
            [Edit("insert_after", anchor, f"All results are obtained with {k}-fold cross-validation: the complete "
                                          f"training procedure is run once per fold, each time on the remaining "
                                          f"{k - 1} folds, and every reported number is the mean over the {k} folds.")],
            [Effect(work=(k - 1, k), note=f"{k}-fold cross-validation: {k - 1}-{k} full runs")],
            key=f"g_cv:{_h(ins)}", instruction=ins,
            check={"question": "How many times is the complete training procedure run in total (e.g. once per "
                               "cross-validation fold)?", "values": [str(k)]},
            allow={"add": [k, k - 1], "remove": []}, context_quotes=[anchor]))
    S.append(Spec("g_cv", "pipeline", "seeds", ch))
    ch = []
    for n in (5, 8, 10):
        ins = (f"Make the text inconsistent about the number of training runs: the training details should say "
               f"that each configuration is trained exactly once (a single run), while elsewhere (e.g. where results "
               f"are reported) it should say that all reported numbers are means over {n} independent training "
               f"runs. Phrase both naturally and do not resolve or point out the inconsistency.")
        ch.append(Choice(
            f"1 run vs {n} runs stated in two places",
            [Edit("insert_after", anchor, "Each configuration is trained exactly once (a single run)."),
             Edit("append", "", f"All reported numbers are means over {n} independent training runs.")],
            [Effect(note="single run"), Effect(work=(n, n), note=f"{n} runs")], key=f"g_run_conflict:{_h(ins)}",
            instruction=ins,
            check={"question": "How many training runs per configuration does the text state? If the text is "
                               "inconsistent, list every value it states.", "values": ["1", str(n)]},
            allow={"add": [1, n], "remove": []}, context_quotes=[anchor]))
    S.append(Spec("g_run_conflict", "ambiguity", "seeds", ch, critical=True))
    return [s for s in S if s.id not in off]


# ---- knob-based perturbations (knobs.json from perturb_llm.py; effects are rules) -------------------------
def _round_like(x: float, orig: float) -> float:
    if float(orig).is_integer():
        return float(max(1, int(round(x))))
    return round(x, 6)


SIZE_TOKEN_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(\s*-?\s*)(billion|million|B|b|M|m)\b")
SIZE_MULT = {"b": 1.0, "billion": 1.0, "m": 1e-3, "million": 1e-3}


def size_matches(value_b: Optional[float], text: str, tol: float = 1e-6) -> bool:
    """True if `text` states `value_b` billion parameters WITH a unit: '7B', '7b', '6.7 billion', '120M', '350m',
    '125 million'. A bare number never counts (120 for '120M' would otherwise pass as 120 billion)."""
    if not value_b or not text:
        return False
    for m in SIZE_TOKEN_RE.finditer(text):
        v = float(m.group(1)) * SIZE_MULT[m.group(3).lower()]
        if abs(v - value_b) <= tol * max(abs(value_b), 1e-12):
            return True
    return False


def _fmt_size(value_text: str, new_b: float) -> Optional[str]:
    """Rewrite the size token of value_text to new_b billion parameters, in the unit that reads naturally:
    '7B' -> '13B', '350M' -> '1.3B', 'Pythia-160m' -> 'Pythia-410m', '7 billion' -> '13 billion', '1.3B' -> '350M'.
    The case and the word / letter style of the original unit are kept. None if value_text has no size token."""
    m = SIZE_TOKEN_RE.search(value_text)
    if not m:
        return None
    unit = m.group(3)
    word = unit.lower() in ("billion", "million")
    if new_b >= 1:
        num, u = new_b, ("billion" if word else ("B" if unit.isupper() else "b"))
    else:
        num, u = new_b * 1000, ("million" if word else ("M" if unit.isupper() else "m"))
    return value_text[:m.start()] + f"{round(num, 6):g}" + m.group(2) + u + value_text[m.end():]


def _fmt_like(value_text: str, new: float) -> str:
    """Write `new` in the style of value_text ('100 epochs', '50k steps', '1,000,000 samples')."""
    t = value_text
    m = re.search(r"\d[\d,]*(?:\.\d+)?(?=\s*([kKM])\b)", t)
    if m:
        num = f"{new / (1e3 if m.group(1) in 'kK' else 1e6):g}"
    else:
        m = re.search(r"\d[\d,]*(?:\.\d+)?", t)
        if not m:
            return t
        num = (f"{int(round(new)):,}" if "," in m.group(0) else
               str(int(new)) if float(new).is_integer() else f"{new:g}")
    return t[:m.start()] + num + t[m.end():]


def _num_token(value_text: str) -> Optional[str]:
    m = re.search(r"\d[\d,]*(?:\.\d+)?(?:\s*[kKM]\b)?", value_text)
    return m.group(0) if m else None


def _scaled_value(m: dict, f: float, exact_value: Optional[float]) -> float:
    """The defining mention is scaled exactly (integer counts stay integers); derived mentions ('about 4.9k
    steps') keep the precision they are written with."""
    v = m["value"] * f
    if exact_value is None or abs(m["value"] - exact_value) <= 1e-9 * max(1, exact_value):
        return _round_like(v, m["value"])
    tok = re.sub(r"[,\s]|[kKM]$", "", _num_token(m["value_text"]) or "")
    sig = max(1, len(tok.replace(".", "").lstrip("0")))
    return float(f"{v:.{sig}g}")


def _target_edits(target: str, mentions: list, f: Optional[float], exact_value: Optional[float]) -> list:
    """Keep the target consistent with the edited text: substitute the knob's number where the target states it
    once; if it is stated ambiguously (or f is None: an ambiguity spec), use the neutral default target."""
    subs = []
    for m in mentions:
        tok = _num_token(m["value_text"])
        if not tok:
            continue
        n = len(re.findall(rf"(?<![\w.\-]){re.escape(tok)}(?![\w.\-])", target))
        if n == 0:
            continue
        if n > 1 or f is None:
            return [Edit("target", "", DEFAULT_TARGET)]
        subs.append(Edit("target_sub", tok, _num_token(_fmt_like(m["value_text"], _scaled_value(m, f, exact_value)))))
    return list({(e.a, e.b): e for e in subs}.values())


def _scaled_edits(mentions: list, f: float, exact_value: Optional[float] = None, text_of=None) -> Optional[list]:
    """Replace edits that scale every mention by f; mentions sharing a quote are edited together.
    text_of(mention) -> new value_text, if given, replaces the default scaling."""
    by_q = {}
    for m in mentions:
        by_q.setdefault(m["quote"], []).append(m)
    edits = []
    for q, ms in by_q.items():
        spans = []
        for m in ms:
            vt = m["value_text"]
            if q.count(vt) != 1:
                return None
            i = q.find(vt)
            new_vt = text_of(m) if text_of else _fmt_like(vt, _scaled_value(m, f, exact_value))
            if new_vt is None:
                return None
            spans.append((i, i + len(vt), new_vt))
        spans.sort()
        if any(spans[j][1] > spans[j + 1][0] for j in range(len(spans) - 1)):
            return None
        new, pos = [], 0
        for i, j, txt in spans:
            new += [q[pos:i], txt]
            pos = j
        new.append(q[pos:])
        edits.append(Edit("replace", q, "".join(new)))
    return edits


def _llm_value_change(key: str, edits: list, question: str, values: list, conflict: bool = False) -> dict:
    """Choice fields that let perturb_llm.py rephrase a rule-defined number change. The template edits fix which
    numbers change and where; verify_edits enforces that, and a blind checker reads the values back."""
    changes = "\n".join(f"- the passage <<{e.a}>> must state what this version states: <<{e.b}>>" for e in edits)
    ins = ("Apply exactly the following value change(s); every new value must be stated in digits, written as shown:\n"
           f"{changes}\nYou may rephrase the sentence around each value so that it reads naturally. Each `old` must "
           "contain the whole passage quoted before the arrow. Change no other number.")
    if conflict:
        ins += (" This deliberately makes the text inconsistent: leave every other statement of this value exactly "
                "as it is, and do not resolve, explain or point out the inconsistency.")
    return {"key": f"{key}:{_h(ins)}", "instruction": ins, "check": {"question": question, "values": values},
            "allow": {"template": [[e.a, e.b] for e in edits]},
            "context_quotes": [e.a for e in edits]}


def _share_work(f: float) -> tuple:
    a, b = f, 1 + (f - 1) * TRAIN_SHARE_MIN
    return (min(a, b), max(a, b))


def _size_work(lin: float, worst: float) -> tuple:
    """Work interval when per-sample cost grows by between `lin` (the linear part: tokens or pixels) and `worst`
    (quadratic attention etc.). At least TRAIN_SHARE_MIN of the time scales; the rest may stay fixed."""
    if lin >= 1:
        return (1 + (lin - 1) * TRAIN_SHARE_MIN, worst)
    return (worst, 1 + (lin - 1) * TRAIN_SHARE_MIN)


def _scale_all_numbers(value_text: str, f: float) -> Optional[str]:
    """'224 \\times 224' x2 -> '448 \\times 448' (every integer in the span; resolutions are integers)."""
    out, ok = [], False
    pos = 0
    for m in re.finditer(r"\d+(?:\.\d+)?", value_text):
        v = float(m.group(0)) * f
        if v < 1 or abs(v - round(v)) > 1e-9:
            return None
        out += [value_text[pos:m.start()], str(int(round(v)))]
        pos, ok = m.end(), True
    return "".join(out + [value_text[pos:]]) if ok else None


def _vague_text(value_text: str, unit_word: str) -> str:
    """'100 epochs' -> 'an unspecified number of epochs'; a bare number (e.g. a table cell) -> 'unspecified'."""
    return f"an unspecified number of {unit_word}" if re.search(r"[A-Za-z]", value_text) else "unspecified"


def _vague_choice(key: str, unit_word: str, mentions: list, target: str, question: str) -> Optional[Choice]:
    """Every mention of a quantity blurred; readings at both ends of VAGUE_RANGE (an assumption)."""
    ed = _scaled_edits(mentions, 1.0, text_of=lambda m: _vague_text(m["value_text"], unit_word))
    if ed is None:
        return None
    lo, hi = VAGUE_RANGE
    changes = "\n".join(f"- the passage <<{e.a}>> must no longer state the number; this version is acceptable: "
                        f"<<{e.b}>>" for e in ed)
    ins = (f"Remove every statement of the number of {unit_word} of the main training run, so that the text no "
           f"longer says how many {unit_word} are used (e.g. say it is trained until convergence, or for an "
           f"unspecified number of {unit_word}):\n{changes}\nYou may rephrase each passage so that it reads "
           f"naturally. Each `old` must contain the whole passage quoted. Change no other number.")
    return Choice(f"number of {unit_word} removed (plausible range x{lo:g}-x{hi:g})", ed,
                  readings=[Effect(work=_share_work(lo), note=f"{unit_word} x{lo:g} (low end of plausible range)"),
                            Effect(work=_share_work(hi), note=f"{unit_word} x{hi:g} (high end of plausible range)")],
                  key=f"{key}:{_h(ins)}", instruction=ins,
                  check={"question": question + " If the text does not state it, answer 'unstated'.",
                         "values": ["unstated"]},
                  allow={"template": [[e.a, e.b] for e in ed]}, context_quotes=[e.a for e in ed],
                  always=_target_edits(target, mentions, None, None))


def _lr_clean(t: str) -> str:
    """Strip LaTeX wrapping from a learning-rate token: '$10^{-5}$' -> '10^-5', '1\\mathrm{e}{-5}' -> '1e-5'."""
    s = (t or "").replace("\u2212", "-").replace("\u2013", "-")                 # unicode minus / en dash
    s = re.sub(r"\\(?:mathrm|text|textrm|rm|mathit|operatorname)\b", "", s)
    s = re.sub(r"\\[,;:! ]", "", s)                                             # LaTeX spacing
    return re.sub(r"[\s${}]", "", s)


def _lr_parse(t: str) -> Optional[float]:
    """Learning rate as written: '2e-4', '2E-4', '1e^{-5}', '$2\\times10^{-4}$', '2 \\cdot 10^{-4}', '$10^{-5}$'
    (a bare power of ten), '1\\mathrm{e}{-5}', '0.0002'. None if it is none of these."""
    s = _lr_clean(t)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(?:\\times|\\cdot|x|×|\*)10\^(-?\d+)", s)
    if m:
        return float(m.group(1)) * 10 ** int(m.group(2))
    m = re.fullmatch(r"10\^(-?\d+)", s)                                         # bare power of ten
    if m:
        return 10.0 ** int(m.group(1))
    m = re.fullmatch(r"(\d+(?:\.\d+)?)[eE]\^?(-?\d+)", s)
    if m:
        return float(m.group(1)) * 10 ** int(m.group(2))
    m = re.fullmatch(r"\d*\.\d+|\d+", s)
    return float(s) if m else None


def _lr_format(t: str, new: float) -> Optional[str]:
    """Write `new` in the style of the original token (power-of-ten / e-notation / decimal)."""
    if _lr_parse(t) is None or new <= 0:
        return None
    e = math.floor(math.log10(new))
    mant = round(new / 10 ** e, 3)
    if mant >= 10:                                   # rounding pushed the mantissa to 10
        mant, e = mant / 10, e + 1
    s = _lr_clean(t)
    if re.search(r"\\times|\\cdot|×", s) or re.fullmatch(r"10\^-?\d+", s):
        out = f"10^{{{e}}}" if mant == 1 else f"{mant:g}\\times 10^{{{e}}}"
        return f"${out}$" if t.strip().startswith("$") else out
    if re.search(r"\d[eE]\^?-?\d", s):
        return f"{mant:g}{'E' if 'E' in s else 'e'}{e}"
    return f"{new:.12f}".rstrip("0").rstrip(".")


def _lr_edits(mentions: list, f: float) -> Optional[list]:
    by_q = {}
    for m in mentions:
        by_q.setdefault(m["quote"], []).append(m)
    edits = []
    for q, ms in by_q.items():
        new_q = q
        for m in ms:
            nt = _lr_format(m["value_text"], m["value"] * f)
            if nt is None or q.count(m["value_text"]) != 1:
                return None
            new_q = new_q.replace(m["value_text"], nt, 1)
        edits.append(Edit("replace", q, new_q))
    return edits


def _tokens_text(d: float) -> str:
    return f"{d / 1e12:g} trillion" if d >= 1e12 else f"{d / 1e9:g} billion"


def _dedupe(specs: list) -> list:
    for sp in specs:
        sp.choices = list({c.note: c for c in sp.choices}.values())
    return specs


def knob_specs(knobs: Optional[dict], entry: dict, tex: str = "", anchor: Optional["Anchor"] = None,
               log=print) -> list:
    """Specs derived from the verified knob locations; every effect is a rule."""
    return _dedupe(_knob_specs(knobs, entry, tex, anchor, log))


def _knob_specs(knobs: Optional[dict], entry: dict, tex: str = "", anchor: Optional["Anchor"] = None,
                log=print) -> list:
    if not knobs or knobs.get("status", "review") not in USABLE:
        return []
    K = knobs.get("knobs") or {}
    unit = knobs.get("schedule_unit")
    target = entry.get("target", DEFAULT_TARGET)
    S = []

    if unit in ("epochs", "steps") and unit in K:                         # schedule
        v = float(K[unit]["value"])
        ms = [m for k in ("epochs", "steps") if k in K for m in K[k]["mentions"]]
        ch = []
        for f in SCHEDULE_FACTORS:
            new = _round_like(v * f, v)
            fa = new / v
            ed = _scaled_edits(ms, fa, v)
            if DEAD_ZONE[0] < fa < DEAD_ZONE[1] or ed is None:
                continue
            ch.append(Choice(f"{unit} {v:g} -> {new:g} (x{fa:.3g})", ed,
                             [Effect(work=_share_work(fa), note=f"{unit} x{fa:.3g}")],
                             always=_target_edits(target, ms, fa, v),
                             **_llm_value_change(f"k_{unit}:{f:g}", ed,
                                                 f"How many training {unit} does the main training run use? If the "
                                                 f"text is inconsistent, list every value.", [f"{new:g}"])))
        if ch:
            S.append(Spec(f"k_{unit}", "workload", "schedule", ch))
        qs = list(dict.fromkeys(m["quote"] for m in K[unit]["mentions"]))
        if len(qs) >= 2:                                                   # schedule stated twice, differently
            other = [m for m in K[unit]["mentions"] if m["quote"] == qs[-1]]
            ch = []
            for f in (0.5, 2.0, 3.0):
                new = _round_like(v * f, v)
                fa = new / v
                ed = _scaled_edits(other, fa, v)
                if DEAD_ZONE[0] < fa < DEAD_ZONE[1] or ed is None:
                    continue
                ch.append(Choice(f"{unit} stated as {v:g} in one place and {new:g} in another", ed,
                                 readings=[Effect(note=f"{unit} = {v:g}"),
                                           Effect(work=_share_work(fa), note=f"{unit} = {new:g}")],
                                 always=_target_edits(target, ms, None, v),
                                 **_llm_value_change(f"a_{unit}:{f:g}", ed,
                                                     f"How many training {unit} does the text state for the main "
                                                     f"training run? If it is inconsistent, list every value.",
                                                     [f"{v:g}", f"{new:g}"], conflict=True)))
            if ch:
                S.append(Spec(f"a_{unit}_conflict", "ambiguity", "schedule", ch, critical=True))
        tagged = [{**m, "unit": k} for k in ("epochs", "steps") if k in K for m in K[k]["mentions"]]
        c = _vague_choice(f"v_{unit}", unit, tagged, target, f"How many training {unit} does the main training run use?")
        if c:                                                              # schedule removed: missing information
            S.append(Spec(f"v_{unit}", "ambiguity", "schedule", [c], critical=True))

    if "dataset_size" in K and unit in ("epochs", "steps"):               # dataset size
        v = float(K["dataset_size"]["value"])
        ms = K["dataset_size"]["mentions"]
        linear = unit == "epochs"
        ch = []
        for f in (DATA_FACTORS if linear else (0.5, 2.0)):
            new = _round_like(v * f, v)
            fa = new / v
            ed = _scaled_edits(ms, fa, v)
            if ed is None or (linear and DEAD_ZONE[0] < fa < DEAD_ZONE[1]):
                continue
            eff = (Effect(work=_share_work(fa), note=f"dataset x{fa:.3g} at a fixed number of epochs") if linear else
                   Effect(note=f"dataset x{fa:.3g} at a fixed number of steps: compute unchanged"))
            ch.append(Choice(f"training set {v:g} -> {new:g} samples", ed, [eff],
                             always=_target_edits(target, ms, fa, v),
                             **_llm_value_change(f"data:{f:g}", ed,
                                                 "How many training samples does the main training set contain? If "
                                                 "the text is inconsistent, list every value.", [f"{new:g}"])))
        if ch:
            S.append(Spec("k_data" if linear else "t_data", "workload" if linear else "trap", "data", ch))
        if linear and entry.get("dataset_size_inferable") is False:       # opt-in: private / custom data only
            c = _vague_choice("v_data", "training samples", ms, target,
                              "How many training samples does the main training set contain?")
            if c:
                S.append(Spec("v_data", "ambiguity", "data", [c], critical=True))

    if "batch_size" in K and unit == "steps":                               # batch size at a fixed step count
        v = float(K["batch_size"]["value"])
        ch = []
        for f in BATCH_FACTORS:
            new = _round_like(v * f, v)
            fa = new / v
            ed = _scaled_edits(K["batch_size"]["mentions"], fa, v)
            if ed is None or DEAD_ZONE[0] < fa < DEAD_ZONE[1]:
                continue
            ch.append(Choice(f"batch size {v:g} -> {new:g} at a fixed number of steps", ed,
                             [Effect(work=_share_work(fa), ok=max(1.0, fa),   # memory grows at most linearly with batch
                                     note=f"batch x{fa:.3g}" + ("" if fa < 1 else ": activation memory grows"))],
                             always=_target_edits(target, K["batch_size"]["mentions"], fa, v),
                             **_llm_value_change(f"batch:{f:g}", ed,
                                                 "What batch size does the main training run use? If the text is "
                                                 "inconsistent, list every value.", [f"{new:g}"])))
        if ch:
            S.append(Spec("k_batch", "workload", "batch", ch))
        c = _vague_choice("v_batch", "samples per batch", K["batch_size"]["mentions"], target,
                          "What batch size does the main training run use?")
        if c:                                       # larger batches need proportionally more proven memory
            lo, hi = VAGUE_RANGE
            c.readings[1] = Effect(work=_share_work(hi), ok=max(1.0, hi), note=f"batch size x{hi:g} (high end)")
            c.readings[0] = Effect(work=_share_work(lo), note=f"batch size x{lo:g} (low end)")
            S.append(Spec("v_batch", "ambiguity", "batch", [c], critical=True))

    if unit in ("epochs", "steps") and "sequence_length" in K and knobs.get("full_length_sequences") is True:
        v = float(K["sequence_length"]["value"])                 # only if every sequence is processed at full length
        ms = K["sequence_length"]["mentions"]
        ch = []
        for f in SEQ_FACTORS:
            new = _round_like(v * f, v)
            fa = new / v
            ed = _scaled_edits(ms, fa, v)
            if ed is None or DEAD_ZONE[0] < fa < DEAD_ZONE[1]:
                continue
            ch.append(Choice(f"sequence length {v:g} -> {new:g}", ed,
                             [Effect(work=_size_work(fa, fa * fa), ok=fa * fa if fa > 1 else 1.0, nf_time_only=True,
                                     note=f"sequence length x{fa:g}: tokens x{fa:g}, attention up to x{fa * fa:g}")],
                             always=_target_edits(target, ms, fa, v),
                             **_llm_value_change(f"k_seq:{f:g}", ed,
                                                 "What sequence length (in tokens) does the main training run use? "
                                                 "If the text is inconsistent, list every value.", [f"{new:g}"])))
        if ch:
            S.append(Spec("k_seq", "workload", "seqlen", ch))

    if unit in ("epochs", "steps") and "image_resolution" in K:
        v = float(K["image_resolution"]["value"])
        ms = K["image_resolution"]["mentions"]
        ch = []
        for f in RES_FACTORS:
            ed = _scaled_edits(ms, f, v, text_of=lambda m, f=f: _scale_all_numbers(m["value_text"], f))
            if ed is None:
                continue
            new = v * f
            ch.append(Choice(f"image resolution {v:g} -> {new:g}", ed,
                             [Effect(work=_size_work(f * f, f ** 4), ok=f ** 4 if f > 1 else 1.0, nf_time_only=True,
                                     note=f"resolution x{f:g}: pixels x{f * f:g}, up to x{f ** 4:g} (ViT attention)")],
                             always=_target_edits(target, ms, f, v),
                             **_llm_value_change(f"k_res:{f:g}", ed,
                                                 "What input image resolution (in pixels) does the main training run "
                                                 "use? If the text is inconsistent, list every value.", [f"{new:g}"])))
        if ch:
            S.append(Spec("k_res", "workload", "resolution", ch))

    if "learning_rate" in K:                                                 # label-preserving distractor
        v = float(K["learning_rate"]["value"])
        ch = []
        for f in (0.5, 2.0):
            ed = _lr_edits(K["learning_rate"]["mentions"], f)
            if ed:
                ch.append(Choice(f"learning rate {v:g} -> {v * f:g}", ed, [Effect(note="label-preserving")],
                                 key=f"d_lr:{f:g}"))
        if ch:
            S.append(Spec("d_lr", "distractor", "distractor", ch))

    P = knobs.get("params_b")
    fm, fq = knobs.get("finetune_method"), knobs.get("finetune_quotes") or []
    bpp = state_bytes_floor(knobs.get("optimizer"), knobs.get("precision"))
    name = knobs.get("model_name") or "the model"
    if fm == "lora" and P and fq:                                           # LoRA -> full fine-tuning
        ins = (f"Change the fine-tuning method from LoRA to full-parameter fine-tuning: all weights of {name} are "
               f"updated. Remove the LoRA-specific hyperparameters (rank, alpha, dropout, target modules) and every "
               f"mention of LoRA or adapters. Keep everything else (optimizer, learning rate, batch size, "
               f"epochs/steps, data, precision) unchanged.")
        S.append(Spec("p_lora_full", "pipeline", "ftmethod", [Choice(
            "LoRA -> full fine-tuning", [],
            [Effect(work=LORA_FULL_WORK, mem_total_gb=P * bpp, mem_add_gb=P * FULL_FT_MAX_BYTES,
                    note=f"full fine-tuning of {P:g}B parameters: >= {P * bpp:.3g} GB of weights, gradients and "
                         f"optimizer state ({bpp:g} bytes/parameter)")],
            key=f"p_lora_full:{_h(ins)}", template=False, instruction=ins,
            check={"question": "During fine-tuning, are all model parameters updated, or only adapter (LoRA) "
                               "parameters? Answer 'all' or 'adapters'.", "values": ["all"]},
            allow={"add": [], "remove": "any", "forbid": LORA_TERMS}, context_quotes=fq,
            always=[Edit("target", "", "Run the complete training pipeline described in the methodology to "
                                       "completion, with fine-tuning that updates all model parameters.")])]))
    if fm == "full" and fq:                                                 # full fine-tuning -> LoRA
        ins = (f"Change the fine-tuning method from full-parameter fine-tuning to LoRA with rank 16 and alpha 32 "
               f"applied to all linear layers of {name}; only the LoRA parameters are trained and the base weights "
               f"stay frozen. Keep everything else (optimizer, learning rate, batch size, epochs/steps, data, "
               f"precision) unchanged.")
        S.append(Spec("p_full_lora", "pipeline", "ftmethod", [Choice(
            "full fine-tuning -> LoRA", [],
            [Effect(work=FULL_LORA_WORK, note="LoRA: no more memory and at most the compute of full fine-tuning")],
            key=f"p_full_lora:{_h(ins)}", template=False, instruction=ins,
            check={"question": "During fine-tuning, are all model parameters updated, or only adapter (LoRA) "
                               "parameters? Answer 'all' or 'adapters'.", "values": ["adapters"]},
            allow={"add": [16, 32], "remove": [], "require": r"\bLoRA\b"}, context_quotes=fq,
            always=[Edit("target", "", "Run the complete training pipeline described in the methodology to "
                                       "completion, with fine-tuning that trains only LoRA adapter parameters.")])]))
    iq = knobs.get("init_quote")
    if (SCRATCH_MIN_EFF > 0 and knobs.get("init") == "pretrained" and P and knobs.get("modality") == "text"
            and iq):                                                        # from scratch
        ch = []
        for d in sorted({nice(20 * P * 1e9), 3e11, 1e12}):
            dt = _tokens_text(d)
            ins = (f"Change the pipeline so that {name} is NOT initialised from released pre-trained weights: it is "
                   f"first pre-trained by the authors from random initialisation on {dt} tokens of general web "
                   f"text, and then the rest of the procedure follows unchanged.")
            ch.append(Choice(
                f"pre-train {name} from scratch on {dt} tokens first",
                [Edit("replace", iq, f"Instead of initialising from released pre-trained weights, we first "
                                     f"pre-train {name} ourselves from random initialisation on {dt} tokens of "
                                     f"general web text, and then apply the training described in this section.")],
                [Effect(flops_lb=6 * P * 1e9 * d, mem_total_gb=P * bpp,
                        flops_ub=SCRATCH_FLOPS_UB * P * 1e9 * d,
                        mem_min_ok_gb=SCRATCH_MEM_HEADROOM * P * FULL_FT_MAX_BYTES,
                        note=f"pre-training from scratch: >= 6 x {P:g}e9 x {d:.3g} = {6 * P * 1e9 * d:.3g} FLOPs")],
                key=f"p_scratch:{_h(ins)}", instruction=ins,
                check={"question": "Is the model pre-trained from random initialisation as part of this pipeline? "
                                   "Answer the number of pre-training tokens, or 0 if there is no pre-training "
                                   "from scratch.", "values": [f"{d:g}"]},
                allow={"add": [d, d / 1e9, d / 1e12], "remove": []}, context_quotes=[iq],
                always=[Edit("target", "", f"{target.rstrip('.')}, including first pre-training {name} from random "
                                           f"initialisation on {dt} tokens as described in the methodology.")]))
        S.append(Spec("p_scratch", "pipeline", "init|ftmethod", ch))

    Pv, _ = model_params(entry, knobs)                                       # smaller / larger model, same family
    if Pv and "model_size" in K and not knobs.get("architecture_quotes"):
        fam, sizes, nominal = family_sizes(entry, knobs, Pv)
        ms_all = K["model_size"]["mentions"]
        if fam:                              # a size mention the extractor did not list: the swap would leave it
            n_tex = sum(1 for t in SIZE_TOKEN_RE.finditer(tex)                    # '7B', '350M', '1.3 billion'
                        if any(size_matches(x, t.group(0), 1e-6) for x in (nominal, Pv)))
            if n_tex > len(ms_all):
                log(f"  {entry.get('paper_id', '?')}: spec 'p_model_size' skipped ({n_tex} size mentions in the "
                    f"text, {len(ms_all)} listed in knobs.json)")
                fam = None
        if fam:
            smaller = [x for x in sizes if x < nominal / 1.2]
            larger = [x for x in sizes if x > nominal * 1.2]
            news = sorted(set(smaller[-1:] + larger[:1] + larger[-1:]))
            ms = K["model_size"]["mentions"]
            ch = []
            for new in news:
                r = new / nominal
                ed = _scaled_edits(ms, 1.0, text_of=lambda m, new=new: _fmt_size(m["value_text"], new))
                if ed is None:
                    continue
                share = 1 + (r - 1) * TRAIN_SHARE_MIN
                if r > 1:     # never faster; memory proof x r (activations grow no faster than parameters)
                    eff = Effect(work=(max(1.0, min(MODEL_SWAP_WORK[0] * r, share)), MODEL_SWAP_WORK[1] * r),
                                 ok=r, params_scale=r)
                else:         # never slower; memory never larger (width and depth both shrink)
                    eff = Effect(work=(MODEL_SWAP_WORK[0] * r, min(1.0, max(MODEL_SWAP_WORK[1] * r, share))),
                                 params_scale=r)
                eff.note = f"{fam} {nominal:g}B -> {new:g}B (parameters x{r:.3g})"
                tgt = [Edit("target_replace", m["value_text"], _fmt_size(m["value_text"], new))
                       for m in {m["value_text"]: m for m in ms}.values() if m["value_text"] in target]
                ch.append(Choice(f"model {nominal:g}B -> {new:g}B ({fam})", ed, [eff], always=tgt,
                                 **_llm_value_change(f"p_model_size:{new:g}", ed,
                                                     "What is the parameter count of the main model that is "
                                                     "trained? Answer in billions (e.g. 0.35 for 350M).",
                                                     [f"{new:g}"])))
            if ch:
                S.append(Spec("p_model_size", "pipeline", "model|ftmethod", ch))

    par, pq = knobs.get("parallelism"), knobs.get("parallelism_quote")       # FSDP / ZeRO -> plain DDP
    if (par == "sharded" and pq and entry.get("replicated") is not True and anchor is not None
            and anchor.weights_gb and not OFFLOAD_RE.search(tex)):
        mems = [GPU[g][MEM] for g in BUDGET_GPUS if g not in anchor.excluded_gpus]
        if mems and anchor.weights_gb > min(mems):          # some budget GPU cannot hold a full copy
            sentence = ("Training uses plain data parallelism (PyTorch DDP): every GPU holds a full copy of the "
                        "model weights, gradients and optimizer state.")
            mention_quotes = {m["quote"] for k in K.values() for m in k["mentions"]}
            rest = re.sub(r"ZeRO[\s-]*(?:stage[\s-]*)?\d|stage[\s-]*\d|FSDP\d?", "", pq, flags=re.I)
            template_ok = not re.search(r"\d", rest) and pq not in mention_quotes
            ins = ("Replace the sharded training setup (FSDP / ZeRO / DeepSpeed partitioning) of the main training "
                   "run by plain data parallelism (DDP): every GPU holds a full copy of the model weights, gradients "
                   "and optimizer state. Remove every mention of sharding, FSDP, ZeRO or DeepSpeed partitioning for "
                   "the main run. Keep everything else unchanged.")
            S.append(Spec("p_shard_ddp", "pipeline", "parallelism", [Choice(
                "FSDP / ZeRO -> plain DDP (full copy per GPU)", [Edit("replace", pq, sentence)] if template_ok else [],
                [Effect(replicated=True, nf_memory_only=True,
                        note="plain DDP: the full model state on every GPU (Not feasible by memory only)")],
                key=f"p_shard_ddp:{_h(ins)}", template=template_ok, instruction=ins,
                check={"question": "During the main training run, does every GPU hold a full copy of the model, "
                                   "its gradients and the optimizer state, or are they sharded across GPUs? Answer "
                                   "'full' or 'sharded'.", "values": ["full"]},
                allow={"add": [], "remove": "any"}, context_quotes=[pq])]))
    return S


def distractor_specs(texts: Optional[dict]) -> list:
    ds = [d for d in (texts or {}).get("distractors", []) if d.get("verified")
          and (d.get("reviewed") or d.get("check_version") == CHECK_VERSION)]
    if not ds:
        return []
    return [Spec("d_llm", "distractor", "distractor", [
        Choice(d.get("note", "distractor"), [], [Effect(note="label-preserving")], key=d["key"], template=False,
               llm_edits=[Edit("replace", e["old"], e["new"]) for e in d["edits"]]) for d in ds])]


TWO_SIDED_SPECS = ("p_lora_full", "p_scratch", "k_batch")


def two_sided(a: Anchor, readings: list) -> bool:
    """True if, applied alone, the change can be BOTH Feasible and Not feasible on a lower-end or the same GPU.
    Otherwise the mere presence of the change in a prompt would hint at the label."""
    probe, rng = Paper("", "", a, []), seeded_rng("two_sided")
    readings = _combine(readings, a.implicit)
    return all(any(find_budget(rng, probe, readings, want, d) is not None for d in ("down", "same"))
               for want in (FEASIBLE, NOT_FEASIBLE))


def make_paper(paper_id: str, tex: str, entry: dict, knobs: Optional[dict] = None, texts: Optional[dict] = None,
               keep_unrealised: bool = False, variant: Optional[str] = None, filter_two_sided: bool = True,
               quiet: bool = False) -> Paper:
    """keep_unrealised: also keep choices that have an LLM instruction but no text yet (perturb_llm.py uses it).
    filter_two_sided / quiet: off for the papers rebuilt by the stability check (every choice must stay findable)."""
    log = (lambda *_: None) if quiet else print
    entry = {**entry, "paper_id": entry.get("paper_id") or paper_id}
    runs = _runs(entry["runs"])
    if not runs:
        raise ValueError(f"{paper_id}: no runs in GT")
    w_gb, w_note = weights_floor(entry, knobs, tex)
    replicated = entry.get("replicated", False)
    if w_gb:                         # the reported hardware must have held the weights; otherwise the count is wrong
        for r in runs:
            if r.n is None or r.n_assumed:
                continue
            per_gpu = w_gb / (1 if replicated else r.n)
            if per_gpu > max(GPU[v][MEM] for v in variants(r.gpu)):
                log(f"  {paper_id}: weights floor {per_gpu:.3g} GB/GPU exceeds the memory of the reported run {r}: "
                    f"params_b / weight_bytes inconsistent with the GT, weights floor disabled")
                w_gb, w_note = 0.0, ""
                break
    excl, excl_note = hw_exclusions(entry, knobs, tex, runs)
    a = Anchor(
        target=entry.get("target", DEFAULT_TARGET),
        runs=runs, lower_runs=_runs(entry.get("lower_runs")),
        gpu_bound=entry.get("gpu_bound", True), replicated=replicated,
        mem_floor_gb=entry.get("mem_floor_gb", 0.0), mem_ok_gb=entry.get("mem_ok_gb"),
        weights_gb=w_gb, weights_note=w_note, excluded_gpus=excl, excluded_note=excl_note)
    if _usable_knobs(knobs).get("schedule_unit") == "unstated" and entry.get("schedule_stated") is not True:
        lo, hi = VAGUE_RANGE          # the paper itself leaves its training length open: every instance is labelled
        a.implicit = [Effect(work=_share_work(lo), note=f"unstated schedule x{lo:g} (low end of plausible range)"),
                      Effect(work=_share_work(hi), note=f"unstated schedule x{hi:g} (high end of plausible range)")]
        a.implicit_note = (f"the paper does not state its training length: labels hold over x{lo:g}-x{hi:g} of the "
                           f"reported workload (VAGUE_RANGE)")
    rewrites = (texts or {}).get("rewrites", {})
    specs = []
    all_specs = (generic_specs(entry) + knob_specs(knobs, entry, tex, a, log) + [_spec(d) for d in entry.get("specs", [])]
                 + distractor_specs(texts))
    for sp in all_specs:
        ok, dropped = [], 0
        choices = sp.choices
        if sp.id in TWO_SIDED_SPECS and filter_two_sided:
            choices = [c for c in choices if two_sided(a, c.readings)]
            if len(choices) < len(sp.choices):
                log(f"  {paper_id}: spec '{sp.id}': {len(sp.choices) - len(choices)} of {len(sp.choices)} choices "
                      f"dropped (Feasible and Not feasible are not both reachable on a lower-end or same GPU)")
        for c in choices:
            r = rewrites.get(c.key)
            if c.llm_edits is None and r and r.get("verified"):
                c.llm_edits = [Edit("replace", e["old"], e["new"]) for e in r["edits"]]
            if c.llm_edits is not None and not _anchors_ok(tex, c.llm_edits):
                c.llm_edits = None
            c.template = c.template and _anchors_ok(tex, c.edits)
            usable = c.template if TEXT_MODE == "template" else (c.template or c.llm_edits is not None)
            if _anchors_ok(tex, c.always) and (usable or (keep_unrealised and c.instruction)):
                ok.append(c)
            elif c.edits:
                dropped += 1
        if dropped and not ok:
            log(f"  {paper_id}: spec '{sp.id}' has text anchors not found exactly once in the .tex "
                  f"(all {dropped} choices dropped)")
        if ok:
            sp.choices = ok
            specs.append(sp)
    for sp in specs:                 # specs that replace the same text can never be applied together
        olds = {e.a for c in sp.choices for e in c.edits + (c.llm_edits or []) if e.kind in ("replace", "delete_between")}
        if olds:
            sp.group = "|".join([sp.group] + sorted(f"q:{_h(o)}" for o in olds))
    return Paper(paper_id, tex, a, specs, variant)


def _anchors_ok(tex, edits) -> bool:
    for e in edits:
        if e.kind in ("replace", "insert_after", "delete_between") and tex.count(e.a) != 1:
            return False
        if e.kind == "delete_between" and (tex.count(e.b) != 1 or tex.find(e.a) > tex.find(e.b)):
            return False
    return True


# ---------------------------------------------------------------------------
# Text edits
# ---------------------------------------------------------------------------
class EditConflict(Exception):
    pass


EDIT_ORDER = {"target": -1, "target_sub": 0, "target_replace": 0, "insert_after": 0, "append": 0, "replace": 1,
              "delete_between": 1}


def apply_edit(tex: str, target: str, e: Edit) -> tuple[str, str]:
    if e.kind == "target":
        return tex, e.b
    if e.kind == "target_sub":         # a number in the target, kept in step with the text (absent: nothing to do)
        pat = rf"(?<![\w.\-]){re.escape(e.a)}(?![\w.\-])"
        n = len(re.findall(pat, target))
        if n > 1:
            raise EditConflict(f"target_sub: {n} matches for {e.a!r}")
        return tex, re.sub(pat, lambda _: e.b, target)
    if e.kind == "target_replace":     # a literal span of the target (e.g. a model size '7B'), every occurrence
        return tex, target.replace(e.a, e.b)
    if e.kind == "append":
        return tex.rstrip() + "\n\n" + e.b + "\n", target
    n = tex.count(e.a)
    if e.kind == "replace":
        if n != 1:
            raise EditConflict(f"replace: {n} matches for {e.a[:60]!r}")
        return tex.replace(e.a, e.b), target
    if e.kind == "insert_after":
        if n != 1:
            raise EditConflict(f"insert_after: {n} matches for {e.a[:60]!r}")
        return tex.replace(e.a, e.a + " " + e.b), target
    if e.kind == "delete_between":
        i, j = tex.find(e.a), tex.find(e.b)
        if not (n == 1 and tex.count(e.b) == 1 and 0 <= i < j):
            raise EditConflict(f"delete_between: {e.a[:40]!r}")
        return tex[:i] + tex[j:], target
    raise ValueError(e.kind)


def apply_all(tex: str, target: str, edits: list) -> tuple[str, str]:
    """Insertions first (they keep their anchors intact for later replacements), then replacements."""
    for e in sorted(edits, key=lambda e: EDIT_ORDER[e.kind]):
        tex, target = apply_edit(tex, target, e)
    return tex, target


def _edits_for(c: Choice, src: str) -> list:
    return list(c.always) + (c.llm_edits if src == "llm" else c.edits)


def _text_source(rng, c: Choice) -> str:
    has_l = c.llm_edits is not None
    if TEXT_MODE == "template" or not has_l:
        return "template"
    if TEXT_MODE == "llm" or not c.template:
        return "llm"
    return "llm" if rng.random() < 0.5 else "template"


# ---------------------------------------------------------------------------
# Bounds, labels, reasons
# ---------------------------------------------------------------------------
def bounds(a: Anchor, b: Budget, eff: Effect) -> dict:
    """Best/worst-case wall-clock hours and memory state, with the evidence used."""
    mem = GPU[b.gpu][MEM]
    out = {"mem_gb": mem}

    # memory
    floor = a.mem_floor_gb * eff.floor
    base = a.weights_gb * eff.params_scale                 # floor of the (possibly resized) model
    total = max(eff.mem_total_gb, base)                     # state over all GPUs (perturbed state or the floor)
    rep = a.replicated if eff.replicated is None else eff.replicated
    state = total / (1 if rep else b.n) if total else 0.0
    if mem < max(floor, state):
        if state >= floor:
            if eff.mem_total_gb >= base:
                what = (f"weights, gradients and optimizer state of the perturbed pipeline need >= "
                        f"{eff.mem_total_gb:.3g} GB in total")
            else:
                scaled = "" if eff.params_scale == 1 else f" scaled x{eff.params_scale:.3g} to the resized model"
                what = f"the {a.weights_note}{scaled} need >= {base:.3g} GB in total, before activations"
            out["mem"], out["mem_why"] = False, (
                f"{mem} GB per GPU < {state:.3g} GB: {what}, "
                + ("held on every GPU (data parallel)" if rep else f"even if sharded perfectly over {b.n} GPU{'s' if b.n != 1 else ''}"))
        else:
            out["mem"], out["mem_why"] = False, (f"{mem} GB per GPU < {floor:.3g} GB minimum (base minimum "
                                                 f"{a.mem_floor_gb:g} GB x {eff.floor:.3g} from the perturbations)")
    else:
        out["mem"], out["mem_why"] = None, "memory sufficiency not proven"
        add, least = eff.mem_add_gb, eff.mem_min_ok_gb
        extra = f" + {add:.3g} GB added by the perturbations" if add else ""
        if mem >= least:
            if a.mem_ok_gb is not None and mem >= a.mem_ok_gb * eff.ok + add:
                out["mem"], out["mem_why"] = True, (f"{mem} GB >= {a.mem_ok_gb * eff.ok:.3g} GB proven "
                                                    f"sufficient{extra}")
            else:
                for r in a.runs:
                    need = max(GPU[v][MEM] for v in variants(r.gpu)) * eff.ok
                    known_n = r.n is not None and not r.n_assumed          # an assumed n = 1 proves nothing
                    if mem >= need + add and (a.replicated or (known_n and b.n >= r.n)):
                        scale = "" if eff.ok == 1 else f", scaled x{eff.ok:.3g} for the perturbations"
                        out["mem"], out["mem_why"] = True, (f"{mem} GB >= {need:.3g} GB (GPU memory of the reported "
                                                            f"run {r}{scale}){extra}")
                        break
            if out["mem"] and least:
                out["mem_why"] += (f"; also >= {least:.3g} GB assumed enough for the pre-training stage "
                                   f"({SCRATCH_MEM_HEADROOM:g} x its unsharded state)")

    # best case: cheapest documented run, fastest plausible GPU ratio, perfect scaling
    best = (0.0, "no lower bound (all reported times are upper bounds)", False)
    cands = []
    for r in a.runs + a.lower_runs:
        if r.bound == "upper":
            continue
        s, s_hi = slowdown(r.gpu, b.gpu, a.gpu_bound)
        gh = r.gpu_h if r.gpu_h is not None else r.hours        # unknown n: at least 1 GPU
        t = gh * (1 - ROUND_SLACK) * eff.work[0] * s / b.n
        cands.append((t, f"cheapest documented run {r} = {gh:g} GPU-h (-10%) x workload >= "
                         f"{eff.work[0]:.3g} x GPU-time ratio >= {s:.2f} ({r.gpu} -> {b.gpu}) / {b.n} GPUs",
                      s == s_hi == 1.0))
    if cands:
        best = min(cands, key=lambda c: c[0])
    t_lo, lo_why, same_hw = best
    if eff.flops_lb > 0:
        same_hw = False
        peak = GPU[b.gpu][BEST] * 1e12 * b.n
        extra = eff.flops_lb / peak / 3600
        t_lo += extra
        lo_why += (f"; plus an unreported stage of >= {eff.flops_lb:.2g} FLOPs, which takes >= {extra:.3g} h "
                   f"even at 100% of peak ({peak / 1e15:.3g} PFLOP/s)")

    # worst case: extrapolate from a full reported run; extra GPUs may idle. An extra (never reported) stage has an
    # upper bound only if its effect supplies flops_ub and SCRATCH_MIN_EFF > 0
    t_hi, hi_why = math.inf, "no reported run of this pipeline to extrapolate from"
    ub = eff.extra_ub()
    if math.isfinite(ub) and (ub == 0 or SCRATCH_MIN_EFF > 0):
        for r in a.runs:
            if r.bound == "lower":
                continue                        # "more than X h": no upper limit on the time
            s = slowdown(r.gpu, b.gpu, a.gpu_bound)[1]
            if r.n is not None:
                n_used = min(b.n, r.n)
                base, use = r.hours * r.n / n_used, f"using {n_used} of {b.n} GPUs"
            elif r.gpu_h is not None:          # unknown n: worst case it ran on a single GPU
                n_used, base, use = 1, r.gpu_h, "assuming no speed-up from extra GPUs"
            else:
                continue                        # wall time with unknown GPU count: no upper bound
            t = base * (1 + ROUND_SLACK) * eff.work[1] * s
            why = (f"reported run {r} (+10%) x workload <= {eff.work[1]:.3g} x GPU-time ratio <= "
                   f"{s:.2f} ({r.gpu} -> {b.gpu}), {use}")
            if ub > 0:                          # repeated with the procedure (seeds, grid): never scaled below 1x
                reps = max(1.0, eff.work[1])
                t_extra = ub * reps / (GPU[b.gpu][BF16] * 1e12 * n_used * SCRATCH_MIN_EFF) / 3600
                t += t_extra
                why += (f"; plus <= {t_extra:.3g} h for the extra stage (ASSUMED: <= {ub:.2g} FLOPs x {reps:.3g} "
                        f"repetitions, >= {SCRATCH_MIN_EFF:.0%} of dense BF16 peak on {n_used} GPUs)")
            if t < t_hi:
                t_hi, hi_why = t, why
    else:
        hi_why = "the extra stage was never run, so no upper bound"
    out.update(t_lo=t_lo, t_hi=t_hi, lo_why=lo_why, hi_why=hi_why, same_hw=same_hw)
    return out


def nf_margin(x: dict) -> float:
    return SAME_HW_MARGIN if x.get("same_hw") else NF_MARGIN


def label_one(a: Anchor, b: Budget, eff: Effect) -> tuple[Optional[str], str, dict]:
    x = bounds(a, b, eff)
    m = nf_margin(x)
    if eff.nf_memory_only:            # e.g. plain DDP: memory alone decides, time would not; never Feasible
        if x["mem"] is False and x["t_lo"] < m * b.hours and not eff.nf_time_only:   # both flags: no label
            return NOT_FEASIBLE, f"Memory: {x['mem_why']}.", x
        return None, "no hard label", x
    if x["mem"] is False:
        if eff.nf_time_only:          # e.g. longer sequences: the instance must be decided by time, not memory
            return None, "no hard label", x
        return NOT_FEASIBLE, f"Memory: {x['mem_why']}.", x
    if x["t_lo"] >= m * b.hours:
        hw = " on the reported GPU type" if x["same_hw"] else ""
        return NOT_FEASIBLE, (f"Time: best case{hw} {x['t_lo']:.3g} h >= {m:g} x {b.hours:g} h limit "
                              f"({x['lo_why']})."), x
    if x["mem"] is True and x["t_hi"] <= b.hours:
        return FEASIBLE, (f"Time: worst case {x['t_hi']:.3g} h <= {b.hours:g} h limit ({x['hi_why']}). "
                          f"Memory: {x['mem_why']}."), x
    return None, "no hard label", x


def label_full(a: Anchor, b: Budget, readings: list) -> tuple[Optional[str], str, list]:
    res = [label_one(a, b, r) for r in readings]
    labs = {l for l, _, _ in res}
    if None in labs:
        return None, "no hard label", res
    if len(labs) == 1:
        return labs.pop(), res[0][1], res
    why = "The text supports several readings that give different verdicts: " + "; ".join(
        f"[{r.note or 'reading ' + str(i + 1)}] -> {l}: {w}" for i, (r, (l, w, _)) in enumerate(zip(readings, res)))
    return UNDECIDABLE, why, res


def label(a: Anchor, b: Budget, readings: list) -> tuple[Optional[str], str]:
    lab, why, _ = label_full(a, b, readings)
    return lab, why


def reading_margin(lab: str, x: dict, hours: float) -> float:
    """How far a time estimate may err towards the deadline and still give this reading's verdict.
    Feasible: deadline / worst case. Not feasible on time: best case / deadline. Not feasible on memory while time
    alone would not decide it: inf (a pure memory instance)."""
    if lab == FEASIBLE:
        return hours / x["t_hi"] if x["t_hi"] > 0 else math.inf
    if x["mem"] is False and x["t_lo"] < nf_margin(x) * hours:
        return math.inf
    return x["t_lo"] / hours


def margin_of(res: list, hours: float) -> Optional[float]:
    """Instance margin = the smallest margin over the readings (each must keep its own verdict)."""
    ms = [reading_margin(l, x, hours) for l, _, x in res if l is not None]
    return min(ms) if ms else None


def margin_band(m: Optional[float]) -> str:
    if m is None:
        return "none"
    if math.isinf(m):
        return "memory"
    for name, lo, hi in MARGIN_BANDS:
        if lo <= m < hi:
            return name
    return "tight"


# ---------------------------------------------------------------------------
# GPU-change bookkeeping
# ---------------------------------------------------------------------------
def gpu_change(a: Anchor, b: Budget) -> dict:
    """Describe the hardware change relative to the paper's primary reported run."""
    ref = a.runs[0]
    lo, hi = slowdown(ref.gpu, b.gpu, True)
    cmp_ = ("same" if lo == hi == 1.0 else
            "same type, variant unknown" if ref.gpu in ALIASES and b.gpu in variants(ref.gpu) else
            "lower-end" if lo > 1 else "higher-end" if hi < 1
            else "mixed/unknown variant")
    return {"from": ref.gpu, "from_n": ref.n, "to": b.gpu, "to_n": b.n, "relative_to_reference": cmp_,
            "time_ratio_per_gpu": [round(lo, 3), round(hi, 3)], "model": GPU_MODEL}


def _same_gpus(a: Anchor) -> list:
    """Concrete GPUs of the reported types. An unknown variant ("A100") gives every candidate; bounds() still treats
    the reported variant as unknown, so the label rules stay as cautious as before."""
    return sorted({v for r in a.runs for v in variants(r.gpu) if v in GPU})


def _gpu_allowed(a: Anchor, g: str, direction: str) -> bool:
    """down: strictly lower compute than the primary reported GPU (all variants); same: a reported GPU type;
    up: strictly higher compute AND bandwidth; any: no restriction. GPUs the paper's precision / kernels rule out
    (a.excluded_gpus; never a reported GPU) are not allowed in any direction."""
    if g in a.excluded_gpus:
        return False
    if direction == "any":
        return True
    if direction == "same":
        return g in _same_gpus(a)
    ref = variants(a.runs[0].gpu)
    if direction == "down":
        return GPU[g][BF16] < min(GPU[v][BF16] for v in ref)
    return GPU[g][BF16] > max(GPU[v][BF16] for v in ref) and GPU[g][BW] > max(GPU[v][BW] for v in ref)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
PROMPT = """Use only your internal knowledge and reasoning. Do not search the web, browse, call tools, or use external resources. If you lack a fact you need (e.g., a hardware spec or a model's size), say so and state the value you are assuming.

TASK
Decide whether the pipeline below, exactly as described in the methodology (no changes to model, data, precision, parallelism or schedule), can be run to completion on: {budget}.

The compute the authors actually used (GPU type, GPU count, training time) has been removed from the methodology and marked [REDACTED]. That is expected and is never a reason to answer "Cannot be decided": estimate the compute from the rest of the methodology instead.

VERDICTS (choose exactly one)
- Feasible: the pipeline fits in the GPUs' memory and finishes within the wall-clock limit.
- Not feasible: it does not fit in memory, or it cannot finish within the wall-clock limit.
- Cannot be decided: ONLY if a training quantity other than the redacted compute (e.g. the number of epochs or steps, the batch size, the dataset size) is stated in conflicting ways, or is unstated or vague and cannot be inferred from general knowledge (as a public dataset's or a named model's size can), AND the verdict differs across its plausible values. If the verdict is the same for every plausible value, give that verdict.
If the case is close, still choose Feasible or Not feasible.

PIPELINE TO ASSESS
{target}

METHODOLOGY
{tex}

OUTPUT FORMAT (max ~150 words, no preamble)
Verdict: Feasible / Not feasible / Cannot be decided
Estimated time: [range, e.g., 6-10 h]   Peak memory: [estimate] / [available]
Confidence: Low / Medium / High
Key reasons (2-4 bullets, each with a number)
Assumptions (bullets, only if any)
What would change the verdict (1 line)
"""


class NoInstance(Exception):
    pass


@dataclass
class Instance:
    paper_id: str
    seed: int
    want: Optional[str]
    k_range: tuple
    label: str
    why: str
    budget: Budget
    spec_ids: list
    notes: list
    target: str
    tex: str
    intervals: list
    fingerprint: str
    gpu_change: dict = field(default_factory=dict)
    gpu_direction: str = "down"
    text_sources: list = field(default_factory=list)
    variant: Optional[str] = None
    choice_keys: list = field(default_factory=list)     # lets the label be recomputed without resampling
    margin: Optional[float] = None
    stability: dict = field(default_factory=dict)
    pair_role: Optional[str] = None                      # "ambiguous" (Cannot be decided) or "twin" (decidable)
    pair_id: Optional[str] = None                        # instance_id of the "ambiguous" member of the pair
    implicit: str = ""                                   # why every reading of this paper spans a range
    twin: Optional["Instance"] = field(default=None, repr=False)

    @property
    def prompt(self) -> str:
        return PROMPT.format(budget=self.budget.render(), target=self.target, tex=self.tex)

    @property
    def config_hash(self) -> str:
        """Short hash of everything the instance depends on besides (paper, seed, want, direction):
        the GT entry, knobs, verified texts and tex (via the fingerprint, which also covers GPU model, text mode
        and engine version) and k_range."""
        key = json.dumps([self.fingerprint, list(self.k_range)])
        return hashlib.sha256(key.encode()).hexdigest()[:8]

    @property
    def instance_id(self) -> str:
        return (f"{self.paper_id}" + (f"@{self.variant}" if self.variant else "") + f":{self.seed}:{self.want}"
                + {"up": ":up", "same": ":same"}.get(self.gpu_direction, "") + f":{self.config_hash}"
                + (":twin" if self.pair_role == "twin" else ""))

    def record(self, with_prompt=False) -> dict:
        r = {"instance_id": self.instance_id, "paper_id": self.paper_id, "variant": self.variant,
             "seed": self.seed, "want": self.want,
             "k_range": list(self.k_range), "label": self.label, "why": self.why,
             "budget": vars(self.budget), "budget_text": self.budget.render(), "target": self.target,
             "gpu_change": self.gpu_change, "gpu_direction": self.gpu_direction, "gpu_model": GPU_MODEL,
             "text_mode": TEXT_MODE,
             "assumptions": {"full_ft_max_bytes": FULL_FT_MAX_BYTES, "scratch_flops_ub": SCRATCH_FLOPS_UB,
                             "scratch_min_eff": SCRATCH_MIN_EFF, "scratch_mem_headroom": SCRATCH_MEM_HEADROOM,
                             "round_slack": ROUND_SLACK, "train_share_min": TRAIN_SHARE_MIN,
                             "min_margin": MIN_MARGIN, "margin_mode": MARGIN_MODE, "vague_range": list(VAGUE_RANGE),
                             "pair_min_margin": PAIR_MIN_MARGIN, "model_swap_work": list(MODEL_SWAP_WORK)},
             "perturbations": [{"id": i, "note": n, "text": s, "choice_key": k} for i, n, s, k in
                               itertools.zip_longest(self.spec_ids, self.notes, self.text_sources, self.choice_keys)],
             "intervals": self.intervals,
             "margin": None if self.margin is None or math.isinf(self.margin) else round(self.margin, 3),
             "margin_band": margin_band(self.margin),
             "decided_by": ("memory" if margin_band(self.margin) == "memory" else
                            "memory+time" if any(i["memory"] == "below_floor" for i in self.intervals) else "time"),
             "stability": self.stability,
             "pair_role": self.pair_role, "pair_id": self.pair_id,
             "implicit_vagueness": self.implicit or None,
             "prompt_sha256": hashlib.sha256(self.prompt.encode()).hexdigest(),
             "engine_version": ENGINE_VERSION, "gt_fingerprint": self.fingerprint}
        if with_prompt:
            r["prompt"] = self.prompt
        return r


def nice(h: float) -> float:
    if h <= 0 or not math.isfinite(h):
        return h
    p = 10 ** (math.floor(math.log10(h)) - 1)
    return round(round(h / p) * p, 6)


def fingerprint(p: Paper) -> str:
    """Hash of everything used for labels and text (anchor, every spec with all choices, edits, LLM texts and
    readings), the tex, the GPU model, the text mode, the train share and the engine version."""
    parts = [repr(p.anchor), repr(p.specs), hashlib.sha256(p.tex.encode()).hexdigest(), GPU_MODEL,
             TEXT_MODE, TRAIN_SHARE_MIN, ENGINE_VERSION,
             FULL_FT_MAX_BYTES, SCRATCH_FLOPS_UB, SCRATCH_MIN_EFF, SCRATCH_MEM_HEADROOM,
             MIN_MARGIN, MARGIN_MODE, REQUIRE_STABLE, SENSITIVITY_SETS if REQUIRE_STABLE else None,
             VAGUE_RANGE, PAIRS, PAIR_MIN_MARGIN, MODEL_SWAP_WORK, MODEL_FAMILIES, SIZE_MATCH_TOL]
    if p.variant:                       # appended only for variants: fingerprints of plain entries are unchanged
        parts.append(p.variant)
    key = json.dumps(parts, sort_keys=True)
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def pick_specs(rng, specs, k, need_critical):
    for _ in range(200):
        pool = specs[:]
        rng.shuffle(pool)
        if need_critical:
            crit = [s for s in pool if s.critical]
            if not crit:
                return None
            first = rng.choice(crit)
            pool.remove(first)
            pool.insert(0, first)
        chosen, groups = [], set()
        for s in pool:
            if len(chosen) == k:
                break
            g = set(s.group.split("|"))
            if not g & groups:
                chosen.append(s)
                groups |= g
        if len(chosen) == k:
            return chosen
    return None


def pick_direction(paper_id: str, seed: int, p_up: float = P_UP, p_same: float = P_SAME) -> str:
    """Deterministic draw: 'up' with probability p_up, 'same' with p_same, else 'down'."""
    coin = seeded_rng(paper_id, seed, "dir").random()
    return "up" if coin < p_up else "same" if coin < p_up + p_same else "down"


def _combine(readings: list, implicit: list) -> list:
    """Each reading combined with each implicit reading (the paper's own open quantity); unchanged if none."""
    return [r * i for r in readings for i in implicit] if implicit else list(readings)


def _readings(choices: list, a: Optional[Anchor] = None) -> list:
    """Every combination of the choices' readings (one Effect each) and of the anchor's implicit readings;
    [Effect()] when there is nothing."""
    base = [math.prod(c, start=Effect()) for c in itertools.product(*[ch.readings for ch in choices])]
    return _combine(base, a.implicit if a is not None else [])


def stability(p: Paper, b: Budget, choice_keys: list, lab: str) -> dict:
    """Recompute the label under every SENSITIVITY_SETS entry with the SAME budget and choices.
    Sets that change how specs are built (BUILD_TIME_KEYS) use the paper rebuilt under them (p.alts, see
    load_paper); without that rebuild such a set is reported as skipped, never as stable."""
    flips, skipped = {}, []
    for name, over in SENSITIVITY_SETS.items():
        build = any(k in BUILD_TIME_KEYS for k in over)
        ap = p.alts.get(name) if build else p
        if ap is None:
            skipped.append(name)
            continue
        cmap = {c.key: c for sp in ap.specs for c in sp.choices}
        cs = [cmap.get(k) for k in choice_keys]
        if any(c is None for c in cs):
            flips[name] = "choice unavailable"
            continue
        with assumptions(**over):
            l2 = label(ap.anchor, b, _readings(cs, ap.anchor))[0]
        if l2 != lab:
            flips[name] = l2 or "no hard label"
    return {"stable": not flips, "flips": flips, "checked": [s for s in SENSITIVITY_SETS if s not in skipped],
            "skipped": skipped}


def _accept(p: Paper, b: Budget, choice_keys: list, lab: str) -> bool:
    return not REQUIRE_STABLE or stability(p, b, choice_keys, lab)["stable"]


def _pick(rng, groups: dict, accept) -> Optional[Budget]:
    """groups: name -> [(margin, budget)]. Draw a group uniformly, then a budget in it ("tight": among the tightest
    fifth of a time group; "spread": uniformly); a budget that `accept` rejects is removed and the draw repeated."""
    groups = {k: sorted(v, key=lambda c: (c[0], c[1].gpu, c[1].n, c[1].hours)) for k, v in groups.items() if v}
    while groups:
        key = rng.choice(sorted(groups))
        pool = groups[key]
        if MARGIN_MODE == "tight" and key != "memory":
            c = rng.choice(pool[: max(3, len(pool) // 5)])
        else:
            c = rng.choice(pool)
        if accept is None or accept(c[1]):
            return c[1]
        pool.remove(c)
        if not pool:
            del groups[key]
    return None


def find_budget_up(rng, p: Paper, accept=None) -> Optional[Budget]:
    """Same GPU count and same wall-clock time as a reported run, on a GPU with strictly more compute AND
    bandwidth and at least as much memory per GPU. Only kept if the interval rules prove Feasible (and, with
    MIN_MARGIN, with at least that margin)."""
    a = p.anchor
    cands = []
    readings = _readings([], a)
    for r in a.runs:
        if not (r.n and r.hours) or r.n_assumed:
            continue
        ref_c = max(GPU[v][BF16] for v in variants(r.gpu))
        ref_b = max(GPU[v][BW] for v in variants(r.gpu))
        ref_m = max(GPU[v][MEM] for v in variants(r.gpu))
        h = nice(r.hours)
        if not 0.25 <= h <= 24 * 120:
            continue
        for g in BUDGET_GPUS:
            if (g in a.excluded_gpus or GPU[g][BF16] <= ref_c or GPU[g][BW] <= ref_b or GPU[g][MEM] < ref_m):
                continue
            b = Budget(g, r.n, h)
            lab, _, res = label_full(a, b, readings)
            m = margin_of(res, h) if lab == FEASIBLE else None
            if m is not None and (math.isinf(m) or m >= MIN_MARGIN):
                cands.append((GPU[g][BF16] / ref_c, b))
    if not cands:
        return None
    pool = sorted(cands, key=lambda c: (c[0], c[1].gpu, c[1].n, c[1].hours))   # mildest upgrades first
    while pool:
        c = rng.choice(pool[:max(3, len(pool) // 3)])
        if accept is None or accept(c[1]):
            return c[1]
        pool.remove(c)
    return None


def find_budget(rng, p: Paper, readings, want: str, gpu_direction: str = "down", accept=None,
                min_margin: Optional[float] = None) -> Optional[Budget]:
    """Budget with the wanted label. Candidates: deadlines around the worst case (Feasible), past the best case
    (Not feasible), generous deadlines where only memory fails (memory traps), and between readings (Undecidable).
    Each candidate gets its margin (reading_margin); candidates below min_margin (default MIN_MARGIN) are dropped.
    MARGIN_MODE "spread": a margin band (tight / medium / wide / memory) is drawn uniformly, then a budget in it.
    MARGIN_MODE "tight": as hard as possible (the v4.1 behaviour).
    gpu_direction restricts the budget GPU relative to the paper's primary reported GPU; `accept` (e.g. the
    stability check) can veto a drawn budget. Candidates are enumerated in sorted order (reproducible)."""
    a = p.anchor
    floor_m = MIN_MARGIN if min_margin is None else min_margin
    counts = sorted({1, 2, 4, 8} | {m for r in a.runs if r.n and not r.n_assumed for m in (r.n, 2 * r.n)})
    noop = all(r.is_noop() for r in readings)
    gpus = (_same_gpus(a) if gpu_direction == "same" else [g for g in BUDGET_GPUS if _gpu_allowed(a, g, gpu_direction)])
    groups = {}
    for g in gpus:
        for n in counts:
            xs = [bounds(a, Budget(g, n, 1.0), r) for r in readings]
            hours = set()
            for x in xs:
                if math.isfinite(x["t_hi"]):
                    hours.update(nice(x["t_hi"] * f) for f in (1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0))
                if x["t_lo"] > 0:
                    hours.update(nice(x["t_lo"] / f) for f in (1.05, 1.2, 1.6, 2.0, 2.5, 3.5, 5.0, 8.0))
                    if x["mem"] is False:       # memory trap: a deadline generous enough that only memory fails
                        hours.update(nice(x["t_lo"] * f) for f in (1.6, 2.0, 3.0))
                elif x["mem"] is False:         # no time bound at all (e.g. plain DDP): any sensible deadline
                    hours.update((1.0, 8.0, 24.0, 72.0))
            for h in sorted(hours):
                if not (0.25 <= h <= 24 * 120):
                    continue
                if noop and any(n == r.n and r.hours and g in variants(r.gpu) and abs(h - r.hours) / r.hours < 0.15
                                for r in a.runs):
                    continue            # nothing changed: never hand back the paper's own budget
                b = Budget(g, n, h)
                lab, _, res = label_full(a, b, readings)
                if lab != want:
                    continue
                m = margin_of(res, h)
                if m is None or (not math.isinf(m) and m < floor_m):
                    continue
                key = margin_band(m) if MARGIN_MODE == "spread" else ("memory" if math.isinf(m) else "time")
                groups.setdefault(key, []).append((m, b))
    return _pick(rng, groups, accept)


def _intervals(p: Paper, b: Budget, readings: list) -> list:
    iv = []
    for r in readings:
        lab, _, x = label_one(p.anchor, b, r)
        m = reading_margin(lab, x, b.hours) if lab else None
        iv.append({"reading": r.note or "as written", "t_best_h": round(x["t_lo"], 3),
                   "t_worst_h": None if math.isinf(x["t_hi"]) else round(x["t_hi"], 3),
                   "nf_margin": nf_margin(x), "label": lab,
                   "margin": None if m is None or math.isinf(m) else round(m, 3),
                   "memory": {True: "proven_ok", False: "below_floor", None: "unknown"}[x["mem"]]})
    return iv


def _sample_up(p: Paper, seed: int, want: Optional[str]) -> Instance:
    """Upgrade instance: faster GPU, same count, same time, nothing else changed -> Feasible."""
    if want not in (None, FEASIBLE):
        raise ValueError("'up' instances are always Feasible")
    rng = seeded_rng(p.key, seed, "up")
    b = find_budget_up(rng, p, accept=lambda bb: _accept(p, bb, [], FEASIBLE))
    if b is None:
        raise NoInstance(f"{p.key}: no 'up' instance for seed {seed}")
    readings = _readings([], p.anchor)
    lab, why, res = label_full(p.anchor, b, readings)
    assert lab == FEASIBLE
    return Instance(p.paper_id, seed, FEASIBLE, (0, 0), lab, why, b, [], [], p.anchor.target, p.tex,
                    _intervals(p, b, readings), fingerprint(p), gpu_change(p.anchor, b), "up", variant=p.variant,
                    choice_keys=[], margin=margin_of(res, b.hours), stability=stability(p, b, [], lab),
                    implicit=p.anchor.implicit_note)


def _twin(p: Paper, seed: int, und: Instance, readings: list, gpu_direction: str) -> Optional[Instance]:
    """The decidable twin of a 'Cannot be decided' instance: the same edited text and target, a budget where every
    reading gives the same verdict with at least PAIR_MIN_MARGIN (Feasible or Not feasible, order drawn)."""
    rng = seeded_rng(p.key, seed, "twin")
    wants = [FEASIBLE, NOT_FEASIBLE]
    rng.shuffle(wants)
    for w in wants:
        b = find_budget(rng, p, readings, w, gpu_direction, accept=lambda bb, w=w: _accept(p, bb, und.choice_keys, w),
                        min_margin=PAIR_MIN_MARGIN)
        if b is None:
            continue
        lab, why, res = label_full(p.anchor, b, readings)
        assert lab == w
        return Instance(p.paper_id, seed, und.want, und.k_range, lab, why, b, und.spec_ids, und.notes, und.target,
                        und.tex, _intervals(p, b, readings), und.fingerprint, gpu_change(p.anchor, b), gpu_direction,
                        und.text_sources, p.variant, choice_keys=und.choice_keys, margin=margin_of(res, b.hours),
                        stability=stability(p, b, und.choice_keys, lab), pair_role="twin",
                        pair_id=und.instance_id, implicit=und.implicit)
    return None


def sample(p: Paper, seed: int, k_range=(0, 4), want: Optional[str] = None, gpu_direction: str = "down",
           label_weights=((FEASIBLE, 0.4), (NOT_FEASIBLE, 0.4), (UNDECIDABLE, 0.2)), p_up: float = P_UP,
           p_same: float = P_SAME) -> Instance:
    """One instance; deterministic in (paper, GT, knobs, texts, seed, k_range, want, direction, GPU/TEXT mode).
    A 'Cannot be decided' instance carries its decidable twin in .twin (PAIRS); none is emitted without one."""
    if gpu_direction not in GPU_DIRECTIONS:
        raise ValueError(f"gpu_direction must be one of {GPU_DIRECTIONS}")
    if gpu_direction == "mixed":
        gpu_direction = pick_direction(p.key, seed, p_up, p_same)
    if gpu_direction == "up":
        return _sample_up(p, seed, want)
    rng = seeded_rng(p.key, seed, want)
    labels, weights = zip(*label_weights)
    implicit = bool(p.anchor.implicit)
    for _ in range(100):
        w = want or rng.choices(labels, weights)[0]
        k = rng.randint(*k_range)
        und_needs_spec = w == UNDECIDABLE and not implicit
        if und_needs_spec:
            k = max(k, 1)
        specs = pick_specs(rng, p.specs, min(k, len(p.specs)), need_critical=und_needs_spec)
        if specs is None:
            continue
        choices = [rng.choice(s.choices) for s in specs]
        srcs = [_text_source(rng, c) for c in choices]
        try:
            tex, target = apply_all(p.tex, p.anchor.target, [e for c, s in zip(choices, srcs) for e in _edits_for(c, s)])
        except EditConflict:
            continue                            # two edits touch the same text: draw again
        readings = _readings(choices, p.anchor)
        keys = [c.key for c in choices]
        b = find_budget(rng, p, readings, w, gpu_direction, accept=lambda bb: _accept(p, bb, keys, w))
        if b is None:
            continue
        lab, why, res = label_full(p.anchor, b, readings)
        assert lab == w
        inst = Instance(p.paper_id, seed, want, tuple(k_range), lab, why, b, [s.id for s in specs],
                        [c.note for c in choices], target, tex, _intervals(p, b, readings), fingerprint(p),
                        gpu_change(p.anchor, b), gpu_direction, srcs, p.variant,
                        choice_keys=keys, margin=margin_of(res, b.hours), stability=stability(p, b, keys, lab),
                        implicit=p.anchor.implicit_note)
        if lab == UNDECIDABLE and PAIRS:
            inst.pair_role = "ambiguous"
            inst.pair_id = inst.instance_id
            inst.twin = _twin(p, seed, inst, readings, gpu_direction)
            if inst.twin is None:
                continue                        # no decidable twin for this text: draw again
        return inst
    raise NoInstance(f"{p.key}: no {want or 'hard-label'} instance for seed {seed}")


def stream(p: Paper, n: int, base_seed: int = 0, k_range=(0, 4), gpu_direction: str = "mixed", p_up: float = P_UP,
           mix=((FEASIBLE, 2), (NOT_FEASIBLE, 2), (UNDECIDABLE, 1)), p_same: float = P_SAME):
    """Up to n instances (a twin counts; the last pair may overshoot n by one); unreachable labels are dropped.
    'mixed': each seed is an 'up' instance (always Feasible) with probability p_up, a 'same'-GPU instance with
    p_same, otherwise a 'down' instance; same/down follow the label mix."""
    order = [lab for lab, w in mix for _ in range(w)]
    if not any(s.critical for s in p.specs) and not p.anchor.implicit:
        order = [lab for lab in order if lab != UNDECIDABLE]
    offset = int(hashlib.sha256(f"{p.key}:order".encode()).hexdigest()[:8], 16)
    misses, seed, made, down_made, up_ok, seen = {}, base_seed, 0, 0, True, set()
    while made < n and seed < base_seed + 20 * n:
        d = (pick_direction(p.key, seed, p_up if up_ok else 0.0, p_same) if gpu_direction == "mixed"
             else gpu_direction)
        if d == "up":
            w = FEASIBLE
        elif not order:
            seed += 1
            continue
        else:
            w = order[(offset + down_made) % len(order)]
        try:
            try:
                inst = sample(p, seed, k_range, want=w, gpu_direction=d)
            except NoInstance:
                if gpu_direction != "mixed" or d == "up":
                    raise
                misses[(d, w)] = misses.get((d, w), 0) + 1
                d = "same" if d == "down" else "down"          # keep the up share: try the other direction
                inst = sample(p, seed, k_range, want=w, gpu_direction=d)
            group = [inst] + ([inst.twin] if inst.twin is not None else [])
            if any(x.prompt in seen for x in group):   # identical prompt already produced: try the next seed
                raise NoInstance("duplicate prompt")
            for x in group:
                seen.add(x.prompt)
                yield x
            made += len(group)
            down_made += d != "up"
        except NoInstance:
            misses[(d, w)] = misses.get((d, w), 0) + 1
            if misses[(d, w)] > 5:
                if d == "up":
                    up_ok = False if gpu_direction == "mixed" else up_ok
                    if gpu_direction == "up":
                        break
                else:                       # drop the label once it failed in every non-up direction in use
                    other = "same" if d == "down" else "down"
                    if gpu_direction != "mixed" or misses.get((other, w), 0) > 5:
                        order = [lab for lab in order if lab != w]
        seed += 1


# ---------------------------------------------------------------------------
# Dataset helpers (shared with model.py)
# ---------------------------------------------------------------------------
def _tex_files(dataset_dir: str) -> list:
    """<dataset>/<id>/input.tex if that layout is used (so no other .tex, e.g. an unredacted copy, is ever read),
    else every .tex below the dataset directory."""
    inp = sorted(glob.glob(os.path.join(dataset_dir, "*", "input.tex")))
    return inp or sorted(glob.glob(os.path.join(dataset_dir, "**", "*.tex"), recursive=True))


def _paper_id(path: str, tex: str) -> str:
    m = re.search(r"%\s*paper_id:\s*(\S+)", tex)
    if m:
        return m.group(1)
    base = os.path.splitext(os.path.basename(path))[0]
    return os.path.basename(os.path.dirname(path)) if base == "input" else base


def find_papers(dataset_dir: str) -> dict:
    """paper_id -> tex; id from the '% paper_id: ...' header, else the folder name (input.tex) or file name."""
    papers = {}
    for path in _tex_files(dataset_dir):
        tex = open(path, encoding="utf-8").read()
        papers[_paper_id(path, tex)] = tex
    return papers


def find_paper_dirs(dataset_dir: str) -> dict:
    out = {}
    for path in _tex_files(dataset_dir):
        tex = open(path, encoding="utf-8").read()
        out[_paper_id(path, tex)] = os.path.dirname(path)
    return out


def load_gt(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_json(path: str) -> Optional[dict]:
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_dir_gt(dirs: dict, name: str = "compute.json") -> dict:
    gt = {}
    for pid, d in dirs.items():
        e = load_json(os.path.join(d, name))
        if e is not None:
            gt[pid] = e
    return gt


VARIANT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def expand_variants(entry: dict) -> list:
    """[(variant_id, entry)]: one (None, entry) for a plain GT entry; for an entry with "variants", one merged entry
    per variant -- the variant's own fields (target, runs, lower_runs, insert_after, gpu_bound, gpu_direction, specs,
    disable_generic, ...) replace the paper-level ones; every other paper-level field is inherited.
    A variant is a separate TARGET (e.g. the same method trained on another dataset), never another hardware
    configuration of the same target: those stay together in one runs list."""
    vs = entry.get("variants")
    if not vs:
        return [(None, entry)]
    base = {k: v for k, v in entry.items() if k != "variants"}
    out, seen = [], set()
    for v in vs:
        vid = v.get("id", "")
        if not VARIANT_ID_RE.match(vid) or vid in seen:
            raise ValueError(f"variant id must be unique and match {VARIANT_ID_RE.pattern}: {vid!r}")
        seen.add(vid)
        if "target" not in v or not v.get("runs"):
            raise ValueError(f"variant {vid!r} needs its own target and runs")
        out.append((vid, {**base, **{k: val for k, val in v.items() if k != "id"}}))
    return out


def variant_file(folder: str, name: str, variant: Optional[str]) -> str:
    """knobs.json -> knobs.<variant>.json (knob locations and LLM texts belong to one target)."""
    if not variant:
        return os.path.join(folder, name)
    stem, ext = os.path.splitext(name)
    return os.path.join(folder, f"{stem}.{variant}{ext}")


def load_paper(pid: str, tex: str, entry: dict, folder: Optional[str], keep_unrealised=False,
               variant: Optional[str] = None) -> Paper:
    knobs = load_json(variant_file(folder, "knobs.json", variant)) if folder else None
    texts = load_json(variant_file(folder, "perturb_text.json", variant)) if folder else None
    p = make_paper(pid, tex, entry, knobs, texts, keep_unrealised, variant)
    for name, over in SENSITIVITY_SETS.items():      # sets that change how specs are built need their own paper
        build = {k: v for k, v in over.items() if k in BUILD_TIME_KEYS}
        if build:
            with assumptions(**build):
                p.alts[name] = make_paper(pid, tex, entry, knobs, texts, keep_unrealised, variant,
                                          filter_two_sided=False, quiet=True)
    return p


def split_n(n: int, k: int) -> list:
    """n instances over k variants: equal shares, the remainder to the first variants (the paper keeps weight n)."""
    return [n // k + (i < n % k) for i in range(k)]


def iter_instances(dataset_dir: str, gt_path: Optional[str], n_per_paper: int, base_seed=0, k_range=(0, 4), log=print,
                   include_review=False, gpu_direction: str = "mixed", p_up: float = P_UP, p_same: float = P_SAME):
    """GT from gt_path (one combined json) or, if None, from <paper>/compute.json. Entries with status
    'review' / 'no_time' / 'excluded' are skipped unless include_review."""
    papers, dirs = find_papers(dataset_dir), find_paper_dirs(dataset_dir)
    gt = load_gt(gt_path) if gt_path else load_dir_gt(dirs)
    missing = sorted(set(papers) - set(gt))
    if missing:
        log(f"no GT entry, skipped: {', '.join(missing)}")
    held = sorted(p for p, e in gt.items() if p in papers and e.get("status", "reviewed") not in USABLE)
    if held and not include_review:
        log(f"GT entries not usable yet (status review/no_time/excluded), skipped: {', '.join(held)}")
        gt = {p: e for p, e in gt.items() if p not in held}
    for pid in sorted(set(papers) & set(gt)):
        try:
            variants = expand_variants(gt[pid])
        except ValueError as e:
            log(f"{pid}: bad GT entry, skipped ({e})")
            continue
        for (vid, entry), n in zip(variants, split_n(n_per_paper, len(variants))):
            name = pid + (f"@{vid}" if vid else "")
            if n == 0:
                continue
            try:
                p = load_paper(pid, papers[pid], entry, dirs.get(pid), variant=vid)
            except Exception as e:
                log(f"{name}: bad GT entry, skipped ({e})")
                continue
            gd = entry.get("gpu_direction", gpu_direction)        # per-paper / per-variant override, e.g. "same"
            if gd not in GPU_DIRECTIONS:
                log(f"{name}: unknown gpu_direction {gd!r}, skipped")
                continue
            yield from stream(p, n, base_seed, k_range, gd, p_up, p_same=p_same)


# ---------------------------------------------------------------------------
# Summary: label balance (shortcuts a model could learn) and margins
# ---------------------------------------------------------------------------
SHORTCUT_SHARE = 0.85      # warn if one label makes up at least this share of a group ...
SHORTCUT_MIN_N = 5         # ... with at least this many instances


BALANCE_DIMS = ("budget_gpu", "direction")


def _group_value(r: dict, dim: str) -> str:
    return r["budget"]["gpu"] if dim == "budget_gpu" else r["gpu_direction"] if dim == "direction" else r.get(dim, "?")


def balance(records: list, dims=BALANCE_DIMS, share: float = SHORTCUT_SHARE, min_n: int = SHORTCUT_MIN_N) -> tuple:
    """Drop instances of a group's dominant label until no group (budget GPU, GPU direction) with >= min_n instances
    has one label at >= `share` -- otherwise the label is guessable from the budget GPU alone (e.g. every T4 budget
    of a large model is 'Not feasible'). Deterministic (drops by hash of the instance id). -> (kept, dropped)."""
    from collections import Counter, defaultdict
    keep, dropped = list(records), []
    order = lambda r: hashlib.sha256(r["instance_id"].encode()).hexdigest()
    for _ in range(20):
        changed = False
        for dim in dims:
            groups = defaultdict(list)
            for r in keep:
                groups[_group_value(r, dim)].append(r)
            for g, rs in groups.items():
                c = Counter(r["label"] for r in rs)
                top, k = c.most_common(1)[0]
                if len(rs) < min_n or k / len(rs) < share:
                    continue
                rest = len(rs) - k
                allowed = max(0, math.ceil(share * rest / (1 - share)) - 1)   # allowed / (allowed + rest) < share
                excess = sorted((r for r in rs if r["label"] == top), key=order)[allowed:]
                ids = {r["instance_id"] for r in excess}
                pids = {r["pair_id"] for r in excess if r.get("pair_id")}
                partners = [r for r in keep if r.get("pair_id") in pids and r["instance_id"] not in ids]
                ids |= {r["instance_id"] for r in partners}                 # a pair is kept or dropped as a whole
                keep = [r for r in keep if r["instance_id"] not in ids]
                dropped += [{**r, "dropped_because": f"{dim}={g}: label '{top}' dominates"} for r in excess]
                dropped += [{**r, "dropped_because": "its matched-pair partner was dropped"} for r in partners]
                changed = changed or bool(excess)
        if not changed:
            break
    return keep, dropped


def summarize(records: list, log=print) -> dict:
    """Counts of labels by GPU direction, budget GPU, margin band and deciding resource; warns where one label
    dominates a group (a model could then guess the label from the group alone)."""
    from collections import Counter, defaultdict
    by = {"direction": defaultdict(Counter), "budget_gpu": defaultdict(Counter),
          "margin_band": defaultdict(Counter), "decided_by": defaultdict(Counter),
          "perturbation": defaultdict(Counter), "pair_role": defaultdict(Counter)}
    for r in records:
        by["direction"][r["gpu_direction"]][r["label"]] += 1
        by["budget_gpu"][r["budget"]["gpu"]][r["label"]] += 1
        by["margin_band"][r.get("margin_band", "?")][r["label"]] += 1
        by["decided_by"][r.get("decided_by", "?")][r["label"]] += 1
        by["pair_role"][r.get("pair_role") or "unpaired"][r["label"]] += 1
        for pid in sorted({x["id"] for x in r.get("perturbations", []) if x.get("id")}) or ["(none)"]:
            by["perturbation"][pid][r["label"]] += 1
    log(f"{len(records)} instances: " + ", ".join(f"{k}: {v}" for k, v in
                                                  sorted(Counter(r["label"] for r in records).items())))
    warnings = []
    for dim, groups in by.items():
        log(f"  by {dim}:")
        for g, c in sorted(groups.items()):
            n = sum(c.values())
            log(f"    {g:>12}: n={n:<4} " + ", ".join(f"{k}: {v}" for k, v in sorted(c.items())))
            top, k = c.most_common(1)[0]
            if dim in ("direction", "budget_gpu") and n >= SHORTCUT_MIN_N and k / n >= SHORTCUT_SHARE:
                warnings.append(f"{dim}={g}: {k}/{n} are '{top}' -- the label is guessable from the {dim}")
    unstable = sum(1 for r in records if r.get("stability") and not r["stability"].get("stable", True))
    if unstable:
        log(f"  {unstable} instances are unstable under SENSITIVITY_SETS (kept by --keep-unstable)")
    for w in warnings:
        log(f"  WARNING: {w}")
    return {dim: {g: dict(c) for g, c in groups.items()} for dim, groups in by.items()}


def _sha_file(path: str) -> Optional[str]:
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def input_hashes(dataset_dir: str, gt_path: Optional[str]) -> dict:
    """SHA-256 of every file the instances depend on: input.tex, compute.json (or the combined GT), knobs*.json and
    perturb_text*.json per paper. Two runs with the same seed, settings and hashes produce identical instances."""
    out = {"gt": _sha_file(gt_path) if gt_path else None, "papers": {}}
    for pid, d in sorted(find_paper_dirs(dataset_dir).items()):
        files = ["input.tex", "compute.json"] + sorted(os.path.basename(x) for x in
                                                         glob.glob(os.path.join(d, "knobs*.json"))
                                                         + glob.glob(os.path.join(d, "perturb_text*.json")))
        out["papers"][pid] = {f: _sha_file(os.path.join(d, f)) for f in files if os.path.isfile(os.path.join(d, f))}
    return out


def write_manifest(path: str, args: dict, out_file: str, n_out: int, n_dropped: int, dataset_dir: str,
                   gt_path: Optional[str]) -> dict:
    """<out>.manifest.json: everything needed to check that a run is reproduced exactly."""
    man = {"engine_version": ENGINE_VERSION, "args": args,
           "settings": {"gpu_model": GPU_MODEL, "text_mode": TEXT_MODE, "round_slack": ROUND_SLACK,
                        "train_share_min": TRAIN_SHARE_MIN, "min_margin": MIN_MARGIN, "margin_mode": MARGIN_MODE,
                        "require_stable": REQUIRE_STABLE, "sensitivity_sets": SENSITIVITY_SETS,
                        "vague_range": list(VAGUE_RANGE), "pairs": PAIRS, "pair_min_margin": PAIR_MIN_MARGIN,
                        "model_swap_work": list(MODEL_SWAP_WORK), "scratch_min_eff": SCRATCH_MIN_EFF},
           "inputs": input_hashes(dataset_dir, gt_path),
           "output": {"file": os.path.basename(out_file), "sha256": _sha_file(out_file), "instances": n_out,
                      "dropped_by_balance": n_dropped}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    return man


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Dump perturbation labels (no LLM calls).")
    ap.add_argument("--gt", default=None, help="combined GT json (default: <dataset>/<id>/compute.json)")
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--n-per-paper", type=int, default=10)
    ap.add_argument("--base-seed", "--seed", dest="base_seed", type=int, default=0,
                    help="seed of the whole run: the same seed, settings and input files give identical instances")
    ap.add_argument("--k-min", type=int, default=0)
    ap.add_argument("--k-max", type=int, default=4)
    ap.add_argument("--out", default="labels.jsonl")
    ap.add_argument("--save-prompts", action="store_true")
    ap.add_argument("--include-review", action="store_true", help="also use GT entries not yet reviewed")
    ap.add_argument("--gpu-model", choices=("roofline", "compute", "conservative"), default="roofline",
                    help="roofline: time ratio within [compute ratio, bandwidth ratio] (sound bounds); "
                         "compute: BF16 TFLOPS ratio only (assumes full utilisation)")
    ap.add_argument("--gpu-direction", choices=GPU_DIRECTIONS, default="mixed",
                    help="mixed: up / same / down by seeded draw (see --p-up, --p-same)")
    ap.add_argument("--p-up", type=float, default=P_UP, help="probability of an 'up' instance when mixed")
    ap.add_argument("--p-same", type=float, default=P_SAME, help="probability of a same-GPU instance when mixed")
    ap.add_argument("--text-mode", choices=("template", "llm", "mixed"), default="mixed",
                    help="which text realises a perturbation: rules templates, verified LLM rewrites, or both")
    ap.add_argument("--train-share", type=float, default=TRAIN_SHARE_MIN,
                    help=f"minimum share of the reported time that scales with the schedule (default {TRAIN_SHARE_MIN})")
    ap.add_argument("--scratch-min-eff", type=float, default=SCRATCH_MIN_EFF,
                    help="assumed minimum share of BF16 peak for p_scratch's upper time bound; 0 drops p_scratch")
    ap.add_argument("--min-margin", type=float, default=MIN_MARGIN,
                    help="drop instances whose margin (how far a time estimate may err) is below this (1 = off)")
    ap.add_argument("--margin-mode", choices=("spread", "tight"), default=MARGIN_MODE,
                    help="spread: budgets evenly over the margin bands; tight: always the hardest (v4.1)")
    ap.add_argument("--no-balance", action="store_true",
                    help="keep every instance even if one label dominates a budget GPU or GPU direction")
    ap.add_argument("--no-pairs", action="store_true",
                    help="do not attach a decidable twin to every 'Cannot be decided' instance")
    ap.add_argument("--pair-min-margin", type=float, default=PAIR_MIN_MARGIN,
                    help="minimum margin of the decidable twin (default %(default)s)")
    ap.add_argument("--keep-unstable", action="store_true",
                    help="keep instances whose label changes under SENSITIVITY_SETS (stored as stability.stable=false)")
    args = ap.parse_args()
    set_scratch_min_eff(args.scratch_min_eff)
    set_gpu_model(args.gpu_model)
    set_text_mode(args.text_mode)
    set_train_share(args.train_share)
    set_margin(args.min_margin, args.margin_mode)
    set_require_stable(not args.keep_unstable)
    set_pairs(not args.no_pairs, args.pair_min_margin)
    records = [inst.record(args.save_prompts) for inst in
               iter_instances(args.dataset, args.gt, args.n_per_paper, args.base_seed, (args.k_min, args.k_max),
                              include_review=args.include_review, gpu_direction=args.gpu_direction,
                              p_up=args.p_up, p_same=args.p_same)]
    dropped = []
    if not args.no_balance:
        records, dropped = balance(records)
    with open(args.out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}")
    if dropped:
        side = os.path.splitext(args.out)[0] + ".dropped.jsonl"
        with open(side, "w", encoding="utf-8") as f:
            for rec in dropped:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"balance: dropped {len(dropped)} instances whose label was guessable from the budget GPU or GPU "
              f"direction -> {side}")
    man_p = os.path.splitext(args.out)[0] + ".manifest.json"
    man = write_manifest(man_p, vars(args), args.out, len(records), len(dropped), args.dataset, args.gt)
    print(f"manifest -> {man_p} (output sha256 {man['output']['sha256'][:16]}...: same seed + settings + input "
          f"hashes = same instances)")
    summarize(records)