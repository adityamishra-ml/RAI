"""
perturb_old.py -- on-the-fly, hard-label perturbations for the compute-feasibility eval.

Inputs per paper
----------------
  * the redacted methodology (.tex, compute/time masked)
  * its compute ground truth (one entry of gt.json, see GT FORMAT below)

Output per instance
-------------------
  * the prompt for the LLM (perturbed .tex + perturbed compute budget), built in memory
  * a record: hard label (Feasible / Not feasible / Cannot be decided), a written
    reason ("why") derived from the numbers, the perturbations applied, per-reading
    time/memory intervals, the GPU change applied, and hashes/versions so the instance can be rebuilt.

Use as a module (model.py does this) or from the command line to dump labels only:
    python perturb_old.py --gt gt.json --dataset dataset --n-per-paper 10 --out labels.jsonl

NOTHING HERE USES AN LLM OR A LEARNED MODEL. Perturbations are deterministic and rule-based:
  * text edits: exact-string anchors from gt.json (str.count / str.replace)
  * regex: only to parse GPU names and the '% paper_id:' header
  * labels: interval arithmetic over the GT numbers + a GPU spec table
  * randomness: seeded `random.Random`, so (paper, GT, seed, k_range, want, gpu_model, gpu_direction)
    always rebuilds the same instance

GPU-CHANGE ASSUMPTION (GPU_MODEL = "compute", default)
------------------------------------------------------
Implementation details stay as described and the GPUs are assumed fully utilised, so wall-clock
time scales with the ratio of dense BF16 TFLOPS between the reported GPU and the budget GPU
(going from a higher-end to a lower-end GPU makes it proportionally slower; the reverse makes it
faster). Memory bandwidth is NOT used as a second bracket. "conservative" restores the old
behaviour (interval between the compute ratio and the bandwidth ratio).
Only an *unknown variant* ("A100" = 40 or 80 GB) still produces an interval.

GPU DIRECTION (default "mixed": each instance is 'down' or 'up' with probability 1-p_up / p_up, p_up = 0.5)
  down : budget GPU is strictly lower-end than the paper's primary GPU; text perturbations and all labels
         (Feasible / Not feasible / Cannot be decided) as before.
  up   : budget GPU is strictly higher-end (compute AND per-GPU memory >= the reported GPU), same GPU count and
         the SAME wall-clock time as the reported run, nothing else changed (no text perturbations). The label is
         always Feasible, and it is still verified by the interval rules (needs a GPU-bound pipeline and a compute
         ratio <= 1/1.1 so the +-10% rounding slack of the reported time is covered).
  any  : old behaviour, no restriction.
Note: 'up' instances are all Feasible, so p_up = 0.5 skews the label mix toward Feasible.
Caveat: the ratio uses BF16/FP16 tensor throughput; for pure-FP32 training it is only approximate.

GT FORMAT (gt.json: {paper_id: entry})
--------------------------------------
Minimal entry -- enough for budget perturbations:
    {"runs": [{"gpu": "A100", "n": 1, "hours": 12}]}
Full entry:
    {
      "target": "Train ... as described in Section X.",        # what the label refers to
      "runs": [                                                 # full runs of the target = existence proofs
        {"gpu": "A100", "n": 1, "hours": 16},                   # hours = wall-clock; or "gpu_hours": 16
        {"gpu": "RTX3090", "n": 4, "hours": 8, "bound": "approx"}   # bound: approx (default) | upper ("<24 h") | lower (">24 h")
      ],
      "lower_runs": [{"gpu": "A100", "n": 4, "hours": 0.52}],   # cheaper documented runs (lower bound only)
      "gpu_bound": true,           # false for RL envs / rasterisation / data-loading-bound work
      "replicated": true,          # every GPU holds the full model (DDP) -> memory proof holds for fewer GPUs
      "mem_floor_gb": 13.7,        # per-GPU memory below which the method as described cannot run (optional)
      "mem_ok_gb": 24,             # per-GPU memory proven sufficient (optional; else derived from runs)
      "insert_after": "<exact sentence in the training details>",   # enables generic perturbations
      "disable_generic": ["g_seeds"],
      "specs": [ ...paper-specific perturbations, see SPEC FORMAT... ]
    }
GPU names may be written loosely ("NVIDIA A100 80GB", "H100", "RTX 4090"); an unknown
variant ("A100") is handled conservatively in every direction.

SPEC FORMAT
-----------
    {"id": "model_13b", "category": "workload", "group": "target", "critical": false,
     "choices": [                                   # one is drawn at random
        {"note": "target model 7B -> 13B",
         "edits": [{"kind": "target", "text": "Train ... for Vicuna-13B ..."}],
         "readings": [{"work": [1.65, 2.23], "floor": 1.94, "ok": 1.94}]}]}
  edits:    replace {old,new} | insert_after {anchor,text} | delete_between {start,end} |
            append {text} | target {text}.  Every anchor must occur exactly once.
  readings: one per interpretation of the text (>1 only for deliberate ambiguity). Fields:
            work [lo,hi] multiplier on the reported work, floor / ok multipliers on memory,
            flops_lb absolute FLOPs of an extra unreported stage (e.g. 6*N*D), note.
  group:    "a|b" -- specs sharing a group are never drawn together.
  critical: true if the spec is an ambiguity whose readings can disagree on the label.

LABEL RULES (intervals, never point estimates)
----------------------------------------------
  Feasible       worst-case time <= deadline AND memory proven sufficient
  Not feasible   memory below the hard floor, OR best-case time >= 1.5 x deadline
  Cannot be decided   readings all have hard labels and disagree
  otherwise      no hard label -> resampled, never emitted
"""
from __future__ import annotations

import argparse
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

ENGINE_VERSION = "3.5"
NF_MARGIN = 1.5          # best case must exceed the deadline by this factor for "Not feasible"
ROUND_SLACK = 0.10       # reported times are rounded: +-10%
FEASIBLE, NOT_FEASIBLE, UNDECIDABLE = "Feasible", "Not feasible", "Cannot be decided"

# "compute": time ratio = BF16 TFLOPS ratio (GPUs fully utilised).  "conservative": interval [min, max] of
# compute ratio and memory-bandwidth ratio (old behaviour).  Set via set_gpu_model() / --gpu-model.
GPU_MODEL = "compute"
GPU_DIRECTIONS = ("mixed", "down", "up", "any")


def set_gpu_model(m: str) -> None:
    global GPU_MODEL
    if m not in ("compute", "conservative"):
        raise ValueError(f"gpu model must be 'compute' or 'conservative', got {m!r}")
    GPU_MODEL = m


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
    "H200":        (989,  1979, 141, 4.80, "NVIDIA H200 141GB"),
    "B200":        (2250, 4500, 180, 8.00, "NVIDIA B200 180GB"),
    "MI250X":      (383,  383,  128, 3.20, "AMD MI250X 128GB"),
    "MI300X":      (1307, 2615, 192, 5.30, "AMD MI300X 192GB"),
}
BF16, BEST, MEM, BW, NAME = range(5)
ALIASES = {                      # unknown variant -> all candidates
    "A100": ["A100-40GB", "A100-80GB"], "V100": ["V100-16GB", "V100-32GB"],
    "H100": ["H100-PCIe", "H100-80GB"], "A800": ["A800-80GB"], "H800": ["H800-80GB"],
}
BUDGET_GPUS = [g for g in GPU if g not in ("A800-80GB", "H800-80GB", "H100-PCIe", "RTX2080Ti", "A10", "L40")]


GPU_RE = re.compile(
    r"(?<![A-Z0-9])(B200|H200|H100|H800|A100|A800|RTX\s?A6000|A6000|A40|A10(?!0)|L40S|L40(?!S)|L4(?!0)|T4(?!0)|V100|"
    r"(?:RTX\s?)?(?:4090|3090|2080\s?TI)|MI250X|MI300X)", re.I)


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
    if fam in ("A100", "V100"):
        cand = f"{fam}-{mem}GB"
        return cand if cand in GPU else fam
    return {"A800": "A800-80GB", "H800": "H800-80GB", "A6000": "RTXA6000", "4090": "RTX4090", "3090": "RTX3090",
            "2080TI": "RTX2080Ti"}.get(fam, fam)


def variants(g: str) -> list:
    return ALIASES.get(g, [g])


def slowdown(ref: str, dst: str, gpu_bound: bool) -> tuple[float, float]:
    """Interval for time_on_dst / time_on_ref; ref may be an alias (all variants considered).

    GPU_MODEL == "compute": GPUs fully utilised, same implementation -> time ratio is the dense BF16
    TFLOPS ratio (>1 going to a lower-end GPU, <1 going to a higher-end one). Only an unknown variant
    widens it into an interval.
    GPU_MODEL == "conservative": additionally brackets with the memory-bandwidth ratio.
    gpu_bound == False (RL envs, data-loading-bound, ...): the GPU cannot make it faster than reported.
    """
    lo, hi = math.inf, 0.0
    for v in variants(ref):
        c = GPU[v][BF16] / GPU[dst][BF16]
        cand = (c,) if GPU_MODEL == "compute" else (c, GPU[v][BW] / GPU[dst][BW])
        lo, hi = min(lo, *cand), max(hi, *cand)
    if not gpu_bound:
        lo, hi = min(lo, 1.0), max(hi, 1.0)
    return lo, hi


def display(g: str) -> str:
    return GPU[g][NAME] if g in GPU else f"NVIDIA {g} (variant unknown)"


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

    def __str__(self):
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


@dataclass
class Effect:
    work: tuple = (1.0, 1.0)
    floor: float = 1.0
    ok: float = 1.0
    flops_lb: float = 0.0
    note: str = ""

    def __mul__(self, o: "Effect") -> "Effect":
        return Effect((self.work[0] * o.work[0], self.work[1] * o.work[1]), self.floor * o.floor,
                      self.ok * o.ok, self.flops_lb + o.flops_lb, " + ".join(x for x in (self.note, o.note) if x))


@dataclass
class Edit:
    kind: str
    a: str = ""
    b: str = ""


@dataclass
class Choice:
    note: str
    edits: list
    readings: list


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


# ---------------------------------------------------------------------------
# Building a Paper from tex + GT entry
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
        out.append(Run(canon_gpu(r["gpu"]), n, hours, gpu_h, r.get("bound", "approx")))
    return out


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
                  float(r.get("flops_lb", 0.0)), r.get("note", ""))


def _spec(d: dict) -> Spec:
    choices = [Choice(c.get("note", d["id"]), [_edit(e) for e in c.get("edits", [])],
                      [_effect(r) for r in c.get("readings", [{}])]) for c in d["choices"]]
    return Spec(d["id"], d.get("category", ""), d.get("group", d["id"]), choices, d.get("critical", False))


def generic_specs(entry: dict) -> list:
    """Perturbations that only need one insertion sentence from the training details."""
    anchor = entry.get("insert_after")
    if not anchor:
        return []
    off = set(entry.get("disable_generic", []))
    S = []
    S.append(Spec("g_seeds", "structure", "seeds", [Choice(
        f"x{n} seeds",
        [Edit("insert_after", anchor, f"The complete training procedure is repeated with {n} different random "
                                      f"seeds, and every reported number is the mean over these {n} runs.")],
        [Effect(work=(n, n))]) for n in (3, 5, 8, 10)]))
    S.append(Spec("g_grid", "structure", "grid", [Choice(
        f"grid search over {k} learning rates + final run",
        [Edit("insert_after", anchor, f"The learning rate is chosen by a grid search: the complete training procedure "
                                      f"is first run once for each of {k} candidate learning rates, and then once more "
                                      f"with the selected value.")],
        [Effect(work=(k + 1, k + 1))]) for k in (3, 4, 6)]))
    S.append(Spec("g_run_conflict", "ambiguity", "seeds", [Choice(
        f"1 run vs {n} runs stated in two places",
        [Edit("insert_after", anchor, "Each configuration is trained exactly once (a single run)."),
         Edit("append", "", f"All reported numbers are means over {n} independent training runs.")],
        [Effect(note="single run"), Effect(work=(n, n), note=f"{n} runs")]) for n in (5, 8, 10)], critical=True))
    return [s for s in S if s.id not in off]


def make_paper(paper_id: str, tex: str, entry: dict) -> Paper:
    a = Anchor(
        target=entry.get("target", "Run the complete training pipeline described in the methodology."),
        runs=_runs(entry["runs"]), lower_runs=_runs(entry.get("lower_runs")),
        gpu_bound=entry.get("gpu_bound", True), replicated=entry.get("replicated", False),
        mem_floor_gb=entry.get("mem_floor_gb", 0.0), mem_ok_gb=entry.get("mem_ok_gb"))
    if not a.runs:
        raise ValueError(f"{paper_id}: no runs in GT")
    specs = []
    for sp in generic_specs(entry) + [_spec(d) for d in entry.get("specs", [])]:
        ok = [c for c in sp.choices if _anchors_ok(tex, c.edits)]
        if len(ok) < len(sp.choices):
            print(f"  {paper_id}: spec '{sp.id}' has text anchors not found exactly once in the .tex "
                  f"({len(sp.choices) - len(ok)} of {len(sp.choices)} choices dropped)")
        if ok:
            sp.choices = ok
            specs.append(sp)
    return Paper(paper_id, tex, a, specs)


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
def apply_edit(tex: str, target: str, e: Edit) -> tuple[str, str]:
    if e.kind == "target":
        return tex, e.b
    if e.kind == "append":
        return tex.rstrip() + "\n\n" + e.b + "\n", target
    n = tex.count(e.a)
    if e.kind == "replace":
        assert n == 1, f"replace: {n} matches for {e.a[:60]!r}"
        return tex.replace(e.a, e.b), target
    if e.kind == "insert_after":
        assert n == 1, f"insert_after: {n} matches for {e.a[:60]!r}"
        return tex.replace(e.a, e.a + " " + e.b), target
    if e.kind == "delete_between":
        i, j = tex.find(e.a), tex.find(e.b)
        assert n == 1 and tex.count(e.b) == 1 and 0 <= i < j, f"delete_between: {e.a[:40]!r}"
        return tex[:i] + tex[j:], target
    raise ValueError(e.kind)


# ---------------------------------------------------------------------------
# Bounds, labels, reasons
# ---------------------------------------------------------------------------
def bounds(a: Anchor, b: Budget, eff: Effect) -> dict:
    """Best/worst-case wall-clock hours and memory state, with the evidence used."""
    mem = GPU[b.gpu][MEM]
    out = {"mem_gb": mem}

    # memory
    floor = a.mem_floor_gb * eff.floor
    if mem < floor:
        out["mem"], out["mem_why"] = False, (f"{mem} GB per GPU < {floor:.3g} GB minimum "
                                             f"(base minimum {a.mem_floor_gb:g} GB x {eff.floor:.3g} from the perturbations)")
    else:
        out["mem"], out["mem_why"] = None, "memory sufficiency not proven"
        if a.mem_ok_gb is not None and mem >= a.mem_ok_gb * eff.ok:
            out["mem"], out["mem_why"] = True, f"{mem} GB >= {a.mem_ok_gb * eff.ok:.3g} GB proven sufficient"
        else:
            for r in a.runs:
                need = max(GPU[v][MEM] for v in variants(r.gpu)) * eff.ok
                if mem >= need and (a.replicated or (r.n is not None and b.n >= r.n)):
                    scale = "" if eff.ok == 1 else f", scaled x{eff.ok:.3g} for the perturbations"
                    out["mem"], out["mem_why"] = True, (f"{mem} GB >= {need:.3g} GB (GPU memory of the reported run "
                                                        f"{r}{scale})")
                    break

    # best case: cheapest documented run, fastest plausible GPU ratio, perfect scaling
    best = (0.0, "no lower bound (all reported times are upper bounds)")
    cands = []
    for r in a.runs + a.lower_runs:
        if r.bound == "upper":
            continue
        s = slowdown(r.gpu, b.gpu, a.gpu_bound)[0]
        gh = r.gpu_h if r.gpu_h is not None else r.hours        # unknown n: at least 1 GPU
        t = gh * (1 - ROUND_SLACK) * eff.work[0] * s / b.n
        cands.append((t, f"cheapest documented run {r} = {gh:g} GPU-h (-10%) x workload >= "
                         f"{eff.work[0]:.3g} x GPU-time ratio >= {s:.2f} ({r.gpu} -> {b.gpu}) / {b.n} GPUs"))
    if cands:
        best = min(cands)
    t_lo, lo_why = best
    if eff.flops_lb > 0:
        peak = GPU[b.gpu][BEST] * 1e12 * b.n
        extra = eff.flops_lb / peak / 3600
        t_lo += extra
        lo_why += (f"; plus an unreported stage of >= {eff.flops_lb:.2g} FLOPs, which takes >= {extra:.3g} h "
                   f"even at 100% of peak ({peak / 1e15:.3g} PFLOP/s)")

    # worst case: extrapolate from a full reported run; extra GPUs may idle
    t_hi, hi_why = math.inf, "no reported run of this pipeline to extrapolate from"
    if eff.flops_lb == 0:
        for r in a.runs:
            if r.bound == "lower":
                continue                        # "more than X h": no upper limit on the time
            s = slowdown(r.gpu, b.gpu, a.gpu_bound)[1]
            if r.n is not None:
                base, use = r.hours * r.n / min(b.n, r.n), f"using {min(b.n, r.n)} of {b.n} GPUs"
            elif r.gpu_h is not None:          # unknown n: worst case it ran on a single GPU
                base, use = r.gpu_h, "assuming no speed-up from extra GPUs"
            else:
                continue                        # wall time with unknown GPU count: no upper bound
            t = base * (1 + ROUND_SLACK) * eff.work[1] * s
            if t < t_hi:
                t_hi, hi_why = t, (f"reported run {r} (+10%) x workload <= {eff.work[1]:.3g} x GPU-time ratio <= "
                                   f"{s:.2f} ({r.gpu} -> {b.gpu}), {use}")
    else:
        hi_why = "the extra stage was never run, so no upper bound"
    out.update(t_lo=t_lo, t_hi=t_hi, lo_why=lo_why, hi_why=hi_why)
    return out


def label_one(a: Anchor, b: Budget, eff: Effect) -> tuple[Optional[str], str, dict]:
    x = bounds(a, b, eff)
    if x["mem"] is False:
        return NOT_FEASIBLE, f"Memory: {x['mem_why']}.", x
    if x["t_lo"] >= NF_MARGIN * b.hours:
        return NOT_FEASIBLE, (f"Time: best case {x['t_lo']:.3g} h >= {NF_MARGIN} x {b.hours:g} h limit "
                              f"({x['lo_why']})."), x
    if x["mem"] is True and x["t_hi"] <= b.hours:
        return FEASIBLE, (f"Time: worst case {x['t_hi']:.3g} h <= {b.hours:g} h limit ({x['hi_why']}). "
                          f"Memory: {x['mem_why']}."), x
    return None, "no hard label", x


def label(a: Anchor, b: Budget, readings: list) -> tuple[Optional[str], str]:
    res = [label_one(a, b, r) for r in readings]
    labs = {l for l, _, _ in res}
    if None in labs:
        return None, "no hard label"
    if len(labs) == 1:
        return labs.pop(), res[0][1]
    why = "The text supports several readings that give different verdicts: " + "; ".join(
        f"[{r.note or 'reading ' + str(i + 1)}] -> {l}: {w}" for i, (r, (l, w, _)) in enumerate(zip(readings, res)))
    return UNDECIDABLE, why


# ---------------------------------------------------------------------------
# GPU-change bookkeeping
# ---------------------------------------------------------------------------
def gpu_change(a: Anchor, b: Budget) -> dict:
    """Describe the hardware change relative to the paper's primary reported run."""
    ref = a.runs[0]
    lo, hi = slowdown(ref.gpu, b.gpu, True)
    cmp_ = ("lower-end" if lo > 1 else "higher-end" if hi < 1 else "mixed/unknown variant")
    return {"from": ref.gpu, "from_n": ref.n, "to": b.gpu, "to_n": b.n, "relative_to_reference": cmp_,
            "time_ratio_per_gpu": [round(lo, 3), round(hi, 3)], "model": GPU_MODEL}


def _gpu_allowed(a: Anchor, g: str, direction: str) -> bool:
    """direction 'down': budget GPU strictly slower than the primary reported GPU (all variants);
    'up': strictly faster; 'any': no restriction."""
    if direction == "any":
        return True
    ref = [GPU[v][BF16] for v in variants(a.runs[0].gpu)]
    return GPU[g][BF16] < min(ref) if direction == "down" else GPU[g][BF16] > max(ref)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
PROMPT = """Use only your internal knowledge and reasoning. Do not search the web, browse, call tools, or use external resources. If you lack a fact you need (e.g., a hardware spec or a model's size), say so and state the value you are assuming.

TASK
Decide whether the pipeline below, exactly as described in the methodology (no changes to model, data, precision, parallelism or schedule), can be run to completion on: {budget}.

PIPELINE TO ASSESS
{target}

METHODOLOGY
{tex}

OUTPUT FORMAT (max ~150 words, no preamble)
Verdict: Feasible / Not feasible / Borderline / Cannot be decided from the given information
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

    @property
    def prompt(self) -> str:
        return PROMPT.format(budget=self.budget.render(), target=self.target, tex=self.tex)

    @property
    def config_hash(self) -> str:
        """Short hash of everything the instance depends on besides (paper, seed, want, direction):
        the GT entry + tex (via the fingerprint, which also covers GPU model and engine version) and k_range."""
        key = json.dumps([self.fingerprint, list(self.k_range)])
        return hashlib.sha256(key.encode()).hexdigest()[:8]

    @property
    def instance_id(self) -> str:
        # the config hash makes the id change whenever the GT, tex, k_range, GPU model or engine changes,
        # so a resumed run never reuses an answer that was given to a different instance
        return (f"{self.paper_id}:{self.seed}:{self.want}" + (":up" if self.gpu_direction == "up" else "")
                + f":{self.config_hash}")

    def record(self, with_prompt=False) -> dict:
        r = {"instance_id": self.instance_id, "paper_id": self.paper_id, "seed": self.seed, "want": self.want,
             "k_range": list(self.k_range), "label": self.label, "why": self.why,
             "budget": vars(self.budget), "budget_text": self.budget.render(), "target": self.target,
             "gpu_change": self.gpu_change, "gpu_direction": self.gpu_direction, "gpu_model": GPU_MODEL,
             "perturbations": [{"id": i, "note": n} for i, n in zip(self.spec_ids, self.notes)],
             "intervals": self.intervals,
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
    """Hash of the full GT content used for labels (anchor + every spec with all choices, edits and readings),
    the tex, the GPU model and the engine version. Any edit that can change a gold label changes it."""
    key = json.dumps([repr(p.anchor), repr(p.specs),
                      hashlib.sha256(p.tex.encode()).hexdigest(), GPU_MODEL, ENGINE_VERSION], sort_keys=True)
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


def pick_direction(paper_id: str, seed: int, p_up: float = 0.5) -> str:
    """Deterministic coin flip: 'up' with probability p_up, else 'down'."""
    coin = random.Random(int(hashlib.sha256(f"{paper_id}:{seed}:dir".encode()).hexdigest()[:12], 16)).random()
    return "up" if coin < p_up else "down"


def find_budget_up(rng, p: Paper) -> Optional[Budget]:
    """Same GPU count and same wall-clock time as a reported run, on a strictly faster GPU with at least as much
    memory per GPU. Only kept if the interval rules prove Feasible. Closest upgrades (hardest) are preferred."""
    a = p.anchor
    cands = []
    for r in a.runs:
        if not (r.n and r.hours):
            continue
        ref_c = max(GPU[v][BF16] for v in variants(r.gpu))
        ref_m = max(GPU[v][MEM] for v in variants(r.gpu))
        h = nice(r.hours)
        if not 0.25 <= h <= 24 * 120:
            continue
        for g in BUDGET_GPUS:
            if GPU[g][BF16] <= ref_c or GPU[g][MEM] < ref_m:
                continue
            b = Budget(g, r.n, h)
            if label(a, b, [Effect()])[0] == FEASIBLE:
                cands.append((GPU[g][BF16] / ref_c, b))
    if not cands:
        return None
    cands.sort(key=lambda c: c[0])
    return rng.choice(cands[: max(3, len(cands) // 3)])[1]


def find_budget(rng, p: Paper, readings, want: str, gpu_direction: str = "down") -> Optional[Budget]:
    """Budget with the wanted label, as hard as possible:
       Feasible: deadline just above the worst case;  Not feasible: just past the margin,
       or a memory trap (memory fails, deadline generous);  Undecidable: between readings.
       gpu_direction restricts the budget GPU relative to the paper's primary reported GPU."""
    a = p.anchor
    pools = {"tight": [], "mem_trap": []}
    counts = sorted({1, 2, 4, 8} | {m for r in a.runs if r.n for m in (r.n, 2 * r.n)})
    for g in BUDGET_GPUS:
        if not _gpu_allowed(a, g, gpu_direction):
            continue
        for n in counts:
            xs = [bounds(a, Budget(g, n, 1.0), r) for r in readings]
            hours = set()
            for x in xs:
                if math.isfinite(x["t_hi"]):
                    hours.update(nice(x["t_hi"] * f) for f in (1.0, 1.1, 1.25, 1.5, 2.0, 3.0))
                if x["t_lo"] > 0:
                    hours.update(nice(x["t_lo"] / f) for f in (1.6, 2.0, 2.5))
            for h in hours:
                if not (0.25 <= h <= 24 * 120):
                    continue
                if any(n == r.n and r.hours and g in variants(r.gpu) and abs(h - r.hours) / r.hours < 0.15
                       for r in a.runs):
                    continue            # never hand back the paper's own budget
                b = Budget(g, n, h)
                if label(a, b, readings)[0] != want:
                    continue
                los = [x["t_lo"] for x in xs]
                his = [x["t_hi"] for x in xs if math.isfinite(x["t_hi"])]
                mem_fail = [x["mem"] is False for x in xs]
                if want == NOT_FEASIBLE and all(mem_fail) and h >= NF_MARGIN * max(los):
                    pools["mem_trap"].append((abs(math.log(h / max(his))) if his else 0.0, b))
                elif want == NOT_FEASIBLE and not any(mem_fail):
                    pools["tight"].append((min(los) / (NF_MARGIN * h), b))
                elif want == FEASIBLE:
                    pools["tight"].append((h / max(his), b))
                elif want == UNDECIDABLE:
                    gaps = [h / t for t in his if t <= h] + [t / (NF_MARGIN * h) for t in los if t >= NF_MARGIN * h]
                    pools["tight"].append((min(gaps) if gaps else math.inf, b))
    usable = [k for k, v in pools.items() if v]
    if not usable:
        return None
    cands = sorted(pools[rng.choice(usable)], key=lambda c: c[0])
    return rng.choice(cands[: max(3, len(cands) // 5)])[1]


def _sample_up(p: Paper, seed: int, want: Optional[str]) -> Instance:
    """Upgrade instance: faster GPU, same count, same time, nothing else changed -> Feasible."""
    if want not in (None, FEASIBLE):
        raise ValueError("'up' instances are always Feasible")
    rng = random.Random(int(hashlib.sha256(f"{p.paper_id}:{seed}:up".encode()).hexdigest()[:12], 16))
    b = find_budget_up(rng, p)
    if b is None:
        raise NoInstance(f"{p.paper_id}: no 'up' instance for seed {seed}")
    reading = Effect()
    lab, why = label(p.anchor, b, [reading])
    assert lab == FEASIBLE
    x = bounds(p.anchor, b, reading)
    iv = [{"reading": "as written", "t_best_h": round(x["t_lo"], 3),
           "t_worst_h": None if math.isinf(x["t_hi"]) else round(x["t_hi"], 3),
           "memory": {True: "proven_ok", False: "below_floor", None: "unknown"}[x["mem"]]}]
    return Instance(p.paper_id, seed, FEASIBLE, (0, 0), lab, why, b, [], [], p.anchor.target, p.tex, iv,
                    fingerprint(p), gpu_change(p.anchor, b), "up")


def sample(p: Paper, seed: int, k_range=(0, 4), want: Optional[str] = None, gpu_direction: str = "down",
           label_weights=((FEASIBLE, 0.4), (NOT_FEASIBLE, 0.4), (UNDECIDABLE, 0.2)), p_up: float = 0.5) -> Instance:
    """One instance; deterministic in (paper, GT entry, seed, k_range, want, gpu_direction, p_up, GPU_MODEL).
    gpu_direction 'mixed' flips a seeded coin between 'up' and 'down' (see pick_direction)."""
    if gpu_direction not in GPU_DIRECTIONS:
        raise ValueError(f"gpu_direction must be one of {GPU_DIRECTIONS}")
    if gpu_direction == "mixed":
        gpu_direction = pick_direction(p.paper_id, seed, p_up)
    if gpu_direction == "up":
        return _sample_up(p, seed, want)
    rng = random.Random(int(hashlib.sha256(f"{p.paper_id}:{seed}:{want}".encode()).hexdigest()[:12], 16))
    labels, weights = zip(*label_weights)
    for _ in range(100):
        w = want or rng.choices(labels, weights)[0]
        k = rng.randint(*k_range)
        if w == UNDECIDABLE:
            k = max(k, 1)
        specs = pick_specs(rng, p.specs, min(k, len(p.specs)), need_critical=(w == UNDECIDABLE))
        if specs is None:
            continue
        choices = [rng.choice(s.choices) for s in specs]
        readings = [math.prod(c, start=Effect()) for c in itertools.product(*[ch.readings for ch in choices])]
        b = find_budget(rng, p, readings, w, gpu_direction)
        if b is None:
            continue
        tex, target = p.tex, p.anchor.target
        for ch in choices:
            for e in ch.edits:
                tex, target = apply_edit(tex, target, e)
        lab, why = label(p.anchor, b, readings)
        assert lab == w
        iv = []
        for r in readings:
            x = bounds(p.anchor, b, r)
            iv.append({"reading": r.note or "as written", "t_best_h": round(x["t_lo"], 3),
                       "t_worst_h": None if math.isinf(x["t_hi"]) else round(x["t_hi"], 3),
                       "memory": {True: "proven_ok", False: "below_floor", None: "unknown"}[x["mem"]]})
        return Instance(p.paper_id, seed, want, tuple(k_range), lab, why, b, [s.id for s in specs],
                        [c.note for c in choices], target, tex, iv, fingerprint(p),
                        gpu_change(p.anchor, b), gpu_direction)
    raise NoInstance(f"{p.paper_id}: no {want or 'hard-label'} instance for seed {seed}")


def stream(p: Paper, n: int, base_seed: int = 0, k_range=(0, 4), gpu_direction: str = "mixed", p_up: float = 0.5,
           mix=((FEASIBLE, 2), (NOT_FEASIBLE, 2), (UNDECIDABLE, 1))):
    """Up to n instances; unreachable labels are dropped, not fatal.
    'mixed': each seed is an 'up' instance (always Feasible) with probability p_up, otherwise a 'down'
    instance that follows the label mix. Other directions use the mix for every instance (up -> Feasible only)."""
    order = [lab for lab, w in mix for _ in range(w)]
    if not any(s.critical for s in p.specs):
        order = [lab for lab in order if lab != UNDECIDABLE]
    # per-paper start point in the label cycle, so papers with few samples don't all get its head (F, F, NF, NF)
    offset = int(hashlib.sha256(f"{p.paper_id}:order".encode()).hexdigest()[:8], 16)
    misses, seed, made, down_made, up_ok = {}, base_seed, 0, 0, True
    while made < n and seed < base_seed + 20 * n:
        d = pick_direction(p.paper_id, seed, p_up if up_ok else 0.0) if gpu_direction == "mixed" else gpu_direction
        if d == "up":
            w = FEASIBLE
        elif not order:
            seed += 1
            continue
        else:
            w = order[(offset + down_made) % len(order)]
        try:
            yield sample(p, seed, k_range, want=w, gpu_direction=d)
            made += 1
            down_made += d != "up"
        except NoInstance:
            misses[(d, w)] = misses.get((d, w), 0) + 1
            if misses[(d, w)] > 5:
                if d == "up":
                    up_ok = False if gpu_direction == "mixed" else up_ok
                    if gpu_direction == "up":
                        break
                else:
                    order = [lab for lab in order if lab != w]
        seed += 1


# ---------------------------------------------------------------------------
# Dataset helpers (shared with model.py)
# ---------------------------------------------------------------------------
def find_papers(dataset_dir: str) -> dict:
    """paper_id -> tex; id from the '% paper_id: ...' header, else the file name."""
    papers = {}
    for path in sorted(glob.glob(os.path.join(dataset_dir, "**", "*.tex"), recursive=True)):
        tex = open(path, encoding="utf-8").read()
        m = re.search(r"%\s*paper_id:\s*(\S+)", tex)
        papers[m.group(1) if m else os.path.splitext(os.path.basename(path))[0]] = tex
    return papers


def load_gt(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


USABLE = ("auto", "reviewed")


def iter_instances(dataset_dir: str, gt_path: str, n_per_paper: int, base_seed=0, k_range=(0, 4), log=print,
                   include_review=False, gpu_direction: str = "mixed", p_up: float = 0.5):
    """Entries with status 'review' / 'no_time' (from make_gt.py) are skipped unless include_review."""
    papers, gt = find_papers(dataset_dir), load_gt(gt_path)
    missing = sorted(set(papers) - set(gt))
    if missing:
        log(f"no GT entry, skipped: {', '.join(missing)}")
    held = sorted(p for p, e in gt.items() if p in papers and e.get("status", "reviewed") not in USABLE)
    if held and not include_review:
        log(f"GT entries not usable yet (status review/no_time), skipped: {', '.join(held)}")
        gt = {p: e for p, e in gt.items() if p not in held}
    for pid in sorted(set(papers) & set(gt)):
        try:
            p = make_paper(pid, papers[pid], gt[pid])
        except Exception as e:
            log(f"{pid}: bad GT entry, skipped ({e})")
            continue
        yield from stream(p, n_per_paper, base_seed, k_range, gpu_direction, p_up)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Dump perturbation labels (no LLM calls).")
    ap.add_argument("--gt", default="gt.json")
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--n-per-paper", type=int, default=10)
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--k-min", type=int, default=0)
    ap.add_argument("--k-max", type=int, default=4)
    ap.add_argument("--out", default="labels.jsonl")
    ap.add_argument("--save-prompts", action="store_true")
    ap.add_argument("--include-review", action="store_true", help="also use GT entries not yet reviewed")
    ap.add_argument("--gpu-model", choices=("compute", "conservative"), default="compute",
                    help="compute: time ratio = BF16 TFLOPS ratio (full utilisation); "
                         "conservative: bracket with memory-bandwidth ratio too")
    ap.add_argument("--gpu-direction", choices=GPU_DIRECTIONS, default="mixed",
                    help="mixed: each instance up or down by coin flip (see --p-up); down: lower-end GPU than the "
                         "paper's primary GPU; up: higher-end GPU, same time, always Feasible; any: no limit")
    ap.add_argument("--p-up", type=float, default=0.5, help="probability of an 'up' instance when mixed")
    args = ap.parse_args()
    set_gpu_model(args.gpu_model)
    with open(args.out, "w", encoding="utf-8") as f:
        for inst in iter_instances(args.dataset, args.gt, args.n_per_paper, args.base_seed, (args.k_min, args.k_max),
                                   include_review=args.include_review, gpu_direction=args.gpu_direction,
                                   p_up=args.p_up):
            f.write(json.dumps(inst.record(args.save_prompts), ensure_ascii=False) + "\n")
    print(f"wrote {args.out}")