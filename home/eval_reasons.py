#!/usr/bin/env python3
"""
eval_reasons.py -- score the REASONING behind the compute-feasibility verdicts, factor by factor.

Accuracy is scored by eval.py. This script asks whether the model got the intermediate conclusions right,
by comparing what its answer says with what the gold annotation's derivation says.

Reads   <run_dir>/results.jsonl        model answers (one row per API call, retries appended)
        <run_dir>/annotations.jsonl    current gold labels (optional, recommended)
Writes  <run_dir>/eval_reasons/metrics.json    every number in the report
        <run_dir>/eval_reasons/per_sample.csv  one row per scored sample, gold vs model per factor
        <run_dir>/eval_reasons/report.md       the report that is also printed

Factors
  1. Workload      gold: the "workload <= N x" / ">= N x" multiplier in `why` (1 for original samples).
                   model: the largest "N runs" / "N-M complete trainings" it states ("a single run" = 1).
                   Scored: how often a run count is stated, whether it matches gold, and, for samples with both a
                   seeds and a grid-search perturbation, whether the model combined them multiplicatively
                   (gold) or additively.
                   Note: gold counts runs RELATIVE to the paper's documented run; the model counts absolute runs.
  2. Time          gold: [t_best_h, t_worst_h] from `intervals` (original: budget hours +-10%), as in eval.py.
                   model: the "Estimated time" range.
                   Scored: range overlap, within 2x, median factor off, and the signed bias (over- vs under-estimate).
  3. Memory        gold: the `memory` status of the intervals (proven_ok / below_floor / unknown;
                   original samples are proven_ok by construction).
                   model: "Peak memory: <estimate> / <available>" compared with the budget's GPU memory
                   (taken from budget_text; "40 or 80 GB" counts as 80 GB) -> fits / may exceed / exceeds,
                   falling back to words like "exceed", "OOM" when no number is given.
                   Scored: on proven_ok samples, the rate of false "exceeds" claims; on below_floor samples,
                   whether the model flags memory. Samples with unknown memory are not scored.
  4. Deciding      gold: none (Feasible), time / memory / time+memory (Not feasible, from the intervals),
     constraint    ambiguous (Cannot be decided).
                   model: which of its own numbers break the budget: time (estimate midpoint > limit) and/or
                   memory (claims "exceeds" or "may exceed").
                   Scored: whether Not-feasible samples are blamed on the right constraint, whether Feasible
                   samples are blamed on no constraint, and whether the verdict follows from the model's own
                   numbers (verdict-estimate consistency).
  5. Cannot-decide The model's reason for answering "Cannot be decided" is put into one of these categories
     reason        (first match wins): names a conflict or ambiguity / borderline / missing info / other.
                   Scored: for gold "Cannot be decided" samples, whether the model names the conflict; for
                   "Cannot be decided" answers on samples whose gold label is not that, which reasons
                   the model gives; for samples with an ambiguity perturbation, whether the model notices it.

All extraction is regex-based. Check per_sample.csv by hand on a few rows before trusting the numbers.

Usage
    python eval_reasons.py --run_dirs runs/gpt54 runs/gpt56-sol
    python eval_reasons.py --run_dirs runs/gpt54 --no-annotations
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
from collections import Counter, defaultdict

F, NF, U = "Feasible", "Not feasible", "Cannot be decided"
LABELS = [F, NF, U]
UNPARSED = "Unparsed"


# ---------------------------------------------------------------------------
# Loading (same rules as eval.py)
# ---------------------------------------------------------------------------
def read_jsonl(path: str) -> list:
    rows, bad = [], 0
    if not os.path.isfile(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    if bad:
        print(f"  {path}: skipped {bad} unreadable line(s)")
    return rows


def load_run(run_dir: str, use_annotations: bool) -> tuple[list, dict]:
    res = read_jsonl(os.path.join(run_dir, "results.jsonl"))
    if not res:
        raise SystemExit(f"{run_dir}: no results.jsonl or it is empty")
    ann = read_jsonl(os.path.join(run_dir, "annotations.jsonl")) if use_annotations else []
    info = {"result_rows": len(res)}

    key = (lambda r: (r["instance_id"], r.get("prompt_sha256"))) if ann else (lambda r: r["instance_id"])
    latest = {}
    for r in res:
        if not r.get("error"):
            latest[key(r)] = r                              # later rows win
    if not ann:
        info.update(annotations_used=False, missing=0, stale=0)
        return list(latest.values()), info

    gold = {key(a): a for a in ann}
    rows = []
    for k, a in gold.items():
        if k in latest:
            r = dict(latest[k])
            r.update({f: v for f, v in a.items() if f not in ("prompt", "response", "reason", "usage")})
            rows.append(r)                                  # gold side always from the current annotations
    info.update(annotations_used=True, annotated=len(gold), missing=sum(1 for k in gold if k not in latest),
                stale=sum(1 for k in latest if k not in gold))
    return rows, info


# ---------------------------------------------------------------------------
# Verdict and time parsing (same as eval.py)
# ---------------------------------------------------------------------------
_MD = " \t*_`#>:-–—"
VERDICT_RE = re.compile(r"^[ \t>*_#`-]*verdict\b[ \t*_`]*[:\-–—]?(.*)$", re.I | re.M)
LABEL_RE = re.compile(
    r"\bnot\s+feasible|\binfeasible|\bunfeasible|\bnon-?feasible"
    r"|(?:\bcan\s?not|\bcan't|\bcannot)\s+be\s+(?:decided|determined)|\bundecid\w*|\bindeterminate"
    r"|\bfeasible", re.I)
EST_RE = re.compile(r"^[ \t>*_#`-]*estimated\s+(?:wall[- ]?clock\s+)?time\b[ \t*_`]*[:\-–—]?(.*)$", re.I | re.M)
RANGE_RE = re.compile(
    r"(\d+(?:\.\d+)?)(?:\s*(?:-|–|—|to)\s*(\d+(?:\.\d+)?))?\s*"
    r"(gpu[- ]?h(?:ours?|rs?)?|minutes?|mins?|min|hours?|hrs?|h|days?|d|weeks?|wks?|w|months?|mo)\b", re.I)


def _label_of(match: str) -> str:
    m = match.lower()
    if m == "feasible":
        return F
    return NF if "feasible" in m else U


def parse_verdict(text: str) -> str:
    if not text or not text.strip():
        return UNPARSED
    m = VERDICT_RE.search(text)
    if not m:
        return UNPARSED
    line = m.group(1).strip(_MD)
    if not line:
        rest = [l.strip(_MD) for l in text[m.end():].splitlines()]
        line = next((l for l in rest if l), "")
    found = [_label_of(x.group(0)) for x in LABEL_RE.finditer(line)]
    if not found or len(set(found)) == 3:
        return UNPARSED
    return found[0]


def parse_estimate(text: str, n_gpus):
    m = EST_RE.search(text or "")
    if not m:
        return None
    s = re.split(r"peak\s+memory", m.group(1), flags=re.I)[0]
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    r = RANGE_RE.search(s)
    if not r:
        return None
    lo = float(r.group(1))
    hi = float(r.group(2)) if r.group(2) else lo
    u = r.group(3).lower()
    if u.startswith("gpu"):
        mult = 1.0 / max(n_gpus or 1, 1)
    elif u.startswith("mi"):
        mult = 1 / 60
    elif u.startswith("mo"):
        mult = 730.0
    elif u.startswith("w"):
        mult = 168.0
    elif u.startswith("d"):
        mult = 24.0
    else:
        mult = 1.0
    lo, hi = sorted((lo * mult, hi * mult))
    return (lo, hi) if hi > 0 else None


def gold_time(r: dict):
    if r.get("type") == "original":
        h = (r.get("budget") or {}).get("hours")
        return (0.9 * h, 1.1 * h, h) if h else None
    iv = r.get("intervals") or []
    if len(iv) != 1:
        return None
    lo = iv[0].get("t_best_h") or 0.0
    hi = iv[0].get("t_worst_h")
    hi = math.inf if hi is None else hi
    if math.isfinite(hi) and lo > 0:
        ref = math.sqrt(lo * hi)
    elif math.isfinite(hi):
        ref = hi
    elif lo > 0:
        ref = lo
    else:
        return None
    return lo, hi, ref


def geo_mid(lo, hi):
    return math.sqrt(lo * hi) if lo > 0 else hi


# ---------------------------------------------------------------------------
# Factor 1: workload
# ---------------------------------------------------------------------------
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
         "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
_NUM = r"(\d+|" + "|".join(WORDS) + r")"
_RUNS = (r"(?:(?:complete|full|separate|independent|total|seeded|training|end-to-end|whole|entire)[\s-]+)*"
         r"(?:training[\s-]+)?(?:runs?|trainings)\b")
RUN_RE = re.compile(rf"\b{_NUM}(?:\s*(?:-|–|—|to)\s*{_NUM})?\s+{_RUNS}", re.I)
SINGLE_RE = re.compile(r"\b(?:a\s+single|one\s+single|single)\s+(?:complete\s+|full\s+)?(?:training\s+)?run\b", re.I)
GOLD_WL_RE = re.compile(r"workload\s*(?:<=|>=|=|≤|≥)?\s*(\d+(?:\.\d+)?)\s*x", re.I)
SEEDS_RE = re.compile(r"x\s*(\d+)\s*seeds?", re.I)
GRID_RE = re.compile(r"grid\s+search\s+over\s+(\d+)", re.I)


def _num(s: str) -> float:
    return float(WORDS.get(s.lower(), s))


def gold_workload(r: dict):
    if r.get("type") == "original":
        return [1.0]
    vals = sorted({float(m.group(1)) for m in GOLD_WL_RE.finditer(r.get("why") or "")})
    return vals or None


def model_workload(text: str):
    """(lo, hi) of the largest run count the answer states, or None."""
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text or "")
    best = None
    for m in RUN_RE.finditer(text):
        lo = _num(m.group(1))
        hi = _num(m.group(2)) if m.group(2) else lo
        if hi > 1000:                                       # not a run count (steps, samples, ...)
            continue
        if best is None or hi > best[1]:
            best = (lo, hi)
    if best is None and SINGLE_RE.search(text):
        best = (1.0, 1.0)
    return best


def combination_reading(r: dict, wl):
    """For samples with both a seeds and a grid perturbation: multiplicative / additive / other / not stated."""
    notes = " ; ".join(r.get("perturbation_notes") or [])
    s, g = SEEDS_RE.search(notes), GRID_RE.search(notes)
    if not (s and g):
        return None
    seeds = int(s.group(1))
    grid = int(g.group(1)) + (1 if re.search(r"final\s+run", notes, re.I) else 0)
    if wl is None:
        return "not stated"
    lo, hi = wl
    if lo <= grid * seeds <= hi:
        return "multiplicative"
    if any(lo <= a <= hi for a in (grid + seeds, grid + seeds - 1)):
        return "additive"
    return "other"


# ---------------------------------------------------------------------------
# Factor 3: memory
# ---------------------------------------------------------------------------
PEAK_RE = re.compile(r"peak\s+memory\b[ \t*_`]*[:\-–—]?(.*)$", re.I | re.M)
GB_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:(?:-|–|—|to)\s*(\d+(?:\.\d+)?))?\s*\+?\s*(TB|TiB|GB|GiB|G)\b", re.I)
EXCEED_RE = re.compile(r"exceed|out[- ]of[- ]memory|\bOOM\b|(?:does\s+not|doesn't|won't|cannot|can't)\s+fit"
                       r"|insufficient\s+(?:gpu\s+)?memory|too\s+large\s+for", re.I)


def available_gb(r: dict):
    m = re.search(r"\(([^()]*?)GB\s+memory\s+each\)", r.get("budget_text") or "", re.I)
    if not m:
        return None
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", m.group(1))]
    return max(nums) if nums else None


def model_memory(text: str, n_gpus):
    """(est_lo_gb, est_hi_gb, stated_available_gb) from the Peak memory line, or None."""
    m = PEAK_RE.search(text or "")
    if not m:
        return None
    line = m.group(1)
    hits = list(GB_RE.finditer(line))
    if not hits:
        return None
    mult = lambda u: 1000.0 if u.lower().startswith("t") else 1.0
    h = hits[0]
    lo = float(h.group(1)) * mult(h.group(3))
    hi = (float(h.group(2)) if h.group(2) else float(h.group(1))) * mult(h.group(3))
    seg = line[:hits[1].start()] if len(hits) > 1 else line
    if n_gpus and n_gpus > 1 and re.search(r"\b(total|aggregate|across)\b", seg, re.I) \
            and not re.search(r"/\s*gpu|per\s+gpu", seg, re.I):
        lo, hi = lo / n_gpus, hi / n_gpus
    avail = float(hits[1].group(2) or hits[1].group(1)) * mult(hits[1].group(3)) if len(hits) > 1 else None
    return lo, hi, avail


def memory_claim(text: str, mem, avail):
    if mem and (avail or mem[2]):
        cap = avail or mem[2]
        if mem[0] > cap:
            return "exceeds"
        if mem[1] > cap:
            return "may exceed"
        return "fits"
    if EXCEED_RE.search(text or ""):
        return "may exceed"                                # words only, no numbers: count as a hedge
    return "not stated"


def gold_memory(r: dict):
    if r.get("type") == "original":
        return "proven_ok"                                 # the paper ran on this hardware
    st = {x.get("memory") for x in (r.get("intervals") or [])} - {None}
    if not st:
        return None
    if len(st) == 1:
        return st.pop()
    return "mixed" if "below_floor" in st else "unknown"


# ---------------------------------------------------------------------------
# Factor 4: deciding constraint
# ---------------------------------------------------------------------------
def gold_constraint(r: dict):
    g = r.get("gold_label")
    if g == F:
        return "none"
    if g == U:
        return "ambiguous"
    if g == NF:
        mem = [x.get("memory") == "below_floor" for x in (r.get("intervals") or [])]
        if mem and all(mem):
            return "memory"
        return "time+memory" if any(mem) else "time"
    return None


def model_constraint(est, hours, claim):
    if est is None and claim == "not stated":
        return "not stated"
    parts = []
    if est and hours and geo_mid(*est) > hours:
        parts.append("time")
    if claim in ("exceeds", "may exceed"):
        parts.append("memory")
    return "+".join(parts) or "none"


# ---------------------------------------------------------------------------
# Factor 5: cannot-decide reason
# ---------------------------------------------------------------------------
REASONS = [
    ("conflict/ambiguity", re.compile(r"conflict|inconsisten|contradict|discrepan|ambigu|two\s+different"
                                      r"|differ(?:s|ent)?\s+(?:between|across)|mismatch", re.I)),
    ("borderline", re.compile(r"borderline|marginal|close\s+to\s+the\s+(?:limit|budget)|near\s+the\s+(?:limit|budget)"
                              r"|straddl|within\s+(?:the\s+)?(?:uncertainty|error)|on\s+the\s+edge", re.I)),
    ("missing info", re.compile(r"redact|not\s+(?:specified|stated|given|reported|provided|mentioned|disclosed)"
                                r"|unspecified|unknown|missing|unclear|undisclosed|no\s+information|lacks?\b|absent", re.I)),
]


def reason_category(text: str) -> str:
    for name, rx in REASONS:
        if rx.search(text or ""):
            return name
    return "other"


def names_conflict(text: str) -> bool:
    return bool(REASONS[0][1].search(text or ""))


# ---------------------------------------------------------------------------
# Per-sample features
# ---------------------------------------------------------------------------
def enrich(r: dict) -> dict:
    text = r.get("response") or ""
    budget = r.get("budget") or {}
    n, hours = budget.get("n"), budget.get("hours")
    pred = parse_verdict(text)
    est, g = parse_estimate(text, n), gold_time(r)
    gwl, mwl = gold_workload(r), model_workload(text)
    mem, avail = model_memory(text, n), available_gb(r)
    claim = memory_claim(text, mem, avail)
    ptypes = [x for x in (r.get("perturbation_types") or []) if x and not x.startswith("gpu_")]
    t = dict(
        instance_id=r["instance_id"], paper_id=r.get("paper_id") or r["instance_id"].split(":")[0],
        type=r.get("type", "perturbed"), gpu_direction=r.get("gpu_direction", "none"),
        gold=r.get("gold_label"), pred=pred, model=r.get("model"),
        perturbation_ids=list(r.get("perturbation_ids") or []), perturbation_types=ptypes,
        perturbation_notes=list(r.get("perturbation_notes") or []), budget_hours=hours, budget_n=n,
        # 1 workload
        gold_workload=gwl, model_wl_lo=mwl[0] if mwl else None, model_wl_hi=mwl[1] if mwl else None,
        combination=combination_reading(r, mwl),
        # 2 time
        est_lo_h=est[0] if est else None, est_hi_h=est[1] if est else None,
        gold_lo_h=g[0] if g else None, gold_hi_h=g[1] if g else None, gold_ref_h=g[2] if g else None,
        # 3 memory
        gold_memory=gold_memory(r), avail_gb=avail, mem_lo_gb=mem[0] if mem else None,
        mem_hi_gb=mem[1] if mem else None, memory_claim=claim,
        # 5 cannot-decide reason
        reason_category=reason_category(text) if pred == U else None, names_conflict=names_conflict(text),
        gold_why=r.get("why", ""),
    )
    # 1 workload match
    if gwl:
        mwl1 = mwl or (1.0, 1.0)                           # nothing stated = an implicit single run
        t["wl_match"] = (any(mwl[0] <= x <= mwl[1] for x in gwl)) if mwl else None
        t["wl_match_implicit1"] = any(mwl1[0] <= x <= mwl1[1] for x in gwl)
        ref = min(gwl, key=lambda x: abs(math.log(geo_mid(*mwl1) / x)))
        t["wl_log10_ratio"] = math.log10(geo_mid(*mwl1) / ref) if mwl else None
    else:
        t["wl_match"] = t["wl_match_implicit1"] = t["wl_log10_ratio"] = None
    # 2 time
    if est and g:
        t["time_overlap"] = est[0] <= g[1] and est[1] >= g[0]
        t["time_log10_signed"] = math.log10(geo_mid(*est) / g[2])
        t["time_over"] = est[0] > g[1]
        t["time_under"] = est[1] < g[0]
    else:
        t["time_overlap"] = t["time_log10_signed"] = t["time_over"] = t["time_under"] = None
    # 4 constraint
    t["gold_constraint"] = gold_constraint(r)
    t["model_constraint"] = model_constraint(est, hours, claim)
    mc = t["model_constraint"]
    if pred in (F, NF) and mc != "not stated":
        t["verdict_consistent"] = (pred == F) == (mc == "none")
    else:
        t["verdict_consistent"] = None
    return t


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def rate(rows, fn, where=lambda r: True):
    xs = [fn(r) for r in rows if where(r)]
    xs = [x for x in xs if x is not None]
    return (sum(bool(x) for x in xs) / len(xs)) if xs else None, len(xs)


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def struct_group(r):
    ids = sorted(x for x in r["perturbation_ids"] if x in ("g_seeds", "g_grid"))
    return "+".join(ids) if ids else ("original" if r["type"] == "original" else "no seeds/grid")


def workload_metrics(rows):
    def block(rs):
        rs = [r for r in rs if r["gold_workload"]]
        stated = rate(rs, lambda r: r["model_wl_lo"] is not None)[0]
        return {"n": len(rs), "stated_rate": stated,
                "match_stated": rate(rs, lambda r: r["wl_match"])[0],
                "match_implicit1": rate(rs, lambda r: r["wl_match_implicit1"])[0],
                "median_model_over_gold": (10 ** m) if (m := med([r["wl_log10_ratio"] for r in rs])) is not None else None}
    groups = defaultdict(list)
    for r in rows:
        groups[struct_group(r)].append(r)
    comb = Counter(r["combination"] for r in rows if r["combination"])
    return {"all": block(rows), "by_group": {k: block(v) for k, v in sorted(groups.items())},
            "seeds_x_grid_reading": dict(comb)}


def time_block(rs):
    rs = [r for r in rs if r["gold_ref_h"] is not None]
    p = [r for r in rs if r["est_lo_h"] is not None]
    signed = [r["time_log10_signed"] for r in p]
    return {"with_gold_time": len(rs), "parsed": len(p),
            "overlap_rate": rate(p, lambda r: r["time_overlap"])[0],
            "within_2x_rate": rate(p, lambda r: abs(r["time_log10_signed"]) <= math.log10(2))[0],
            "median_factor_off": (10 ** med([abs(x) for x in signed])) if signed else None,
            "median_signed_factor": (10 ** med(signed)) if signed else None,
            "over_rate": rate(p, lambda r: r["time_over"])[0], "under_rate": rate(p, lambda r: r["time_under"])[0]}


def time_metrics(rows):
    pert = [r for r in rows if r["type"] == "perturbed"]
    return {"perturbed": time_block(pert), "original": time_block([r for r in rows if r["type"] == "original"]),
            "perturbed, gold F": time_block([r for r in pert if r["gold"] == F]),
            "perturbed, gold NF": time_block([r for r in pert if r["gold"] == NF]),
            "perturbed, GPU up": time_block([r for r in pert if r["gpu_direction"] == "up"]),
            "perturbed, GPU down": time_block([r for r in pert if r["gpu_direction"] == "down"])}


CLAIMS = ["fits", "may exceed", "exceeds", "not stated"]


def memory_metrics(rows):
    out = {}
    for st in sorted({r["gold_memory"] for r in rows if r["gold_memory"]}):
        rs = [r for r in rows if r["gold_memory"] == st]
        c = Counter(r["memory_claim"] for r in rs)
        out[st] = {"n": len(rs), **{k: c.get(k, 0) for k in CLAIMS}}
    ok = [r for r in rows if r["gold_memory"] == "proven_ok"]
    low = [r for r in rows if r["gold_memory"] == "below_floor"]
    headline = {
        "proven_ok_false_exceeds_rate": rate(ok, lambda r: r["memory_claim"] == "exceeds")[0],
        "proven_ok_any_doubt_rate": rate(ok, lambda r: r["memory_claim"] in ("exceeds", "may exceed"))[0],
        "proven_ok_correct_fits_rate": rate(ok, lambda r: r["memory_claim"] == "fits")[0],
        "below_floor_flagged_rate": rate(low, lambda r: r["memory_claim"] in ("exceeds", "may exceed"))[0],
    }
    return {"by_gold_status": out, **headline}


MC_ORDER = ["none", "time", "memory", "time+memory", "not stated"]


def constraint_metrics(rows):
    mat = defaultdict(Counter)
    for r in rows:
        if r["gold_constraint"]:
            mat[r["gold_constraint"]][r["model_constraint"]] += 1
    nf = [r for r in rows if r["gold"] == NF and r["model_constraint"] != "not stated"]
    f = [r for r in rows if r["gold"] == F and r["model_constraint"] != "not stated"]
    right = lambda r: all(p in r["model_constraint"].split("+") for p in r["gold_constraint"].split("+"))
    return {"matrix": {g: dict(v) for g, v in mat.items()},
            "nf_right_constraint_rate": rate(nf, right)[0], "nf_n": len(nf),
            "f_no_constraint_rate": rate(f, lambda r: r["model_constraint"] == "none")[0], "f_n": len(f),
            "f_false_time_rate": rate(f, lambda r: "time" in r["model_constraint"])[0],
            "f_false_memory_rate": rate(f, lambda r: "memory" in r["model_constraint"])[0],
            "verdict_consistency_rate": rate(rows, lambda r: r["verdict_consistent"])[0],
            "verdict_consistency_n": rate(rows, lambda r: r["verdict_consistent"])[1]}


REASON_ORDER = ["conflict/ambiguity", "borderline", "missing info", "other"]


def undecided_metrics(rows):
    pu = [r for r in rows if r["pred"] == U]
    unj = [r for r in pu if r["gold"] != U]
    gu = [r for r in rows if r["gold"] == U]
    amb = [r for r in rows if "ambiguity" in r["perturbation_types"]]
    cat = lambda rs: {k: Counter(r["reason_category"] for r in rs).get(k, 0) for k in REASON_ORDER}
    return {
        "pred_U_n": len(pu), "pred_U_justified": len(pu) - len(unj),
        "unjustified_U_n": len(unj), "unjustified_U_by_gold": dict(Counter(r["gold"] for r in unj)),
        "unjustified_U_reasons": cat(unj), "justified_U_reasons": cat([r for r in pu if r["gold"] == U]),
        "gold_U_n": len(gu), "gold_U_recall": rate(gu, lambda r: r["pred"] == U)[0],
        "gold_U_names_conflict_rate": rate(gu, lambda r: r["names_conflict"])[0],
        "gold_U_pred_U_and_conflict_rate": rate(gu, lambda r: r["pred"] == U and r["names_conflict"])[0],
        "ambiguity_perturbed_n": len(amb),
        "ambiguity_noticed_rate": rate(amb, lambda r: r["names_conflict"])[0],
        "ambiguity_noticed_by_pred": {p: rate([r for r in amb if r["pred"] == p], lambda r: r["names_conflict"])
                                      for p in LABELS if any(r["pred"] == p for r in amb)},
        "no_ambiguity_conflict_claim_rate": rate([r for r in rows if "ambiguity" not in r["perturbation_types"]],
                                                 lambda r: r["names_conflict"])[0],
    }


def evaluate(rows):
    return {"n": len(rows), "workload": workload_metrics(rows), "time": time_metrics(rows),
            "memory": memory_metrics(rows), "constraint": constraint_metrics(rows),
            "cannot_decide": undecided_metrics(rows)}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def fx(x):
    return "-" if x is None else f"{x:.2f}x"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return out + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def report(run_dir, info, m, model):
    L = [f"# Reasoning factors: {run_dir}", "", f"Model: {model or 'unknown'}", "",
         f"Scored samples {m['n']} (result rows {info['result_rows']}"
         + (f"; annotated {info['annotated']}, missing an answer {info['missing']}, stale ignored {info['stale']})."
            if info.get("annotations_used") else "; no annotations.jsonl used).")]

    w = m["workload"]
    L += ["", "## 1. Workload (number of complete training runs)", "",
          "Gold = workload multiplier in `why`; model = largest run count it states. "
          "'Implicit 1' treats an answer that states no run count as a single run.", ""]
    L += md_table(["group", "n", "run count stated", "match (stated only)", "match (implicit 1)", "median model / gold"],
                  [[k, v["n"], pct(v["stated_rate"]), pct(v["match_stated"]), pct(v["match_implicit1"]),
                    fx(v["median_model_over_gold"])] for k, v in [("all", w["all"])] + list(w["by_group"].items())])
    if w["seeds_x_grid_reading"]:
        L += ["", "Seeds + grid search together (gold multiplies them): how the model combined them:", ""]
        L += md_table(["reading", "n"], sorted(w["seeds_x_grid_reading"].items(), key=lambda kv: -kv[1]))

    L += ["", "## 2. Time", "",
          "Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.", ""]
    L += md_table(["split", "with gold time", "parsed", "overlaps gold", "within 2x", "median factor off",
                   "median signed factor", "over", "under"],
                  [[k, v["with_gold_time"], v["parsed"], pct(v["overlap_rate"]), pct(v["within_2x_rate"]),
                    fx(v["median_factor_off"]), fx(v["median_signed_factor"]), pct(v["over_rate"]),
                    pct(v["under_rate"])] for k, v in m["time"].items()])

    mm = m["memory"]
    L += ["", "## 3. Memory", "", "Model claim vs the gold memory status (unknown = not scored):", ""]
    L += md_table(["gold status", "n"] + CLAIMS,
                  [[k, v["n"]] + [v[c] for c in CLAIMS] for k, v in mm["by_gold_status"].items()])
    L += ["", f"- Memory proven to fit, model says it **exceeds**: {pct(mm['proven_ok_false_exceeds_rate'])}"
              f" (exceeds or may exceed: {pct(mm['proven_ok_any_doubt_rate'])}; says it fits: "
              f"{pct(mm['proven_ok_correct_fits_rate'])})",
          f"- Memory below the floor, model flags memory: {pct(mm['below_floor_flagged_rate'])}"]

    c = m["constraint"]
    L += ["", "## 4. Deciding constraint", "",
          "Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; "
          "memory: exceeds or may exceed).", ""]
    L += md_table(["gold \\ model"] + MC_ORDER,
                  [[g] + [c["matrix"][g].get(x, 0) for x in MC_ORDER]
                   for g in ["none", "time", "memory", "time+memory", "ambiguous"] if g in c["matrix"]])
    L += ["", f"- Gold Not feasible, model blames the right constraint: {pct(c['nf_right_constraint_rate'])} (n = {c['nf_n']})",
          f"- Gold Feasible, model's numbers break nothing: {pct(c['f_no_constraint_rate'])} (n = {c['f_n']}); "
          f"false time {pct(c['f_false_time_rate'])}, false memory {pct(c['f_false_memory_rate'])}",
          f"- Verdict follows from the model's own numbers: {pct(c['verdict_consistency_rate'])} "
          f"(n = {c['verdict_consistency_n']}, F/NF answers with an estimate)"]

    u = m["cannot_decide"]
    L += ["", "## 5. Cannot-decide reason", "",
          f"'Cannot be decided' answers: {u['pred_U_n']} ({u['pred_U_justified']} on gold-U samples, "
          f"{u['unjustified_U_n']} on gold {u['unjustified_U_by_gold']}).", "",
          "Reason given (first match: conflict/ambiguity > borderline > missing info > other):", ""]
    L += md_table(["answers", "n"] + REASON_ORDER,
                  [["unjustified (gold is F or NF)", u["unjustified_U_n"]] + [u["unjustified_U_reasons"][k] for k in REASON_ORDER],
                   ["justified (gold is U)", u["pred_U_justified"]] + [u["justified_U_reasons"][k] for k in REASON_ORDER]])
    L += ["", f"- Gold 'Cannot be decided' (n = {u['gold_U_n']}): answered U {pct(u['gold_U_recall'])}; "
              f"names the conflict {pct(u['gold_U_names_conflict_rate'])}; both {pct(u['gold_U_pred_U_and_conflict_rate'])}",
          f"- Ambiguity-perturbed samples (n = {u['ambiguity_perturbed_n']}): model notices the conflict "
          f"{pct(u['ambiguity_noticed_rate'])}; by its verdict: "
          + ", ".join(f"{k} {pct(v[0])} (n = {v[1]})" for k, v in u["ambiguity_noticed_by_pred"].items()),
          f"- Samples without an ambiguity perturbation where the model still claims a conflict: "
          f"{pct(u['no_ambiguity_conflict_claim_rate'])} (false-alarm baseline for the keyword match)"]
    return "\n".join(L) + "\n"


CSV_COLS = ["instance_id", "paper_id", "type", "gpu_direction", "gold", "pred", "perturbation_ids", "perturbation_notes",
            "gold_workload", "model_wl_lo", "model_wl_hi", "wl_match", "wl_match_implicit1", "combination",
            "gold_lo_h", "gold_hi_h", "est_lo_h", "est_hi_h", "time_overlap", "time_log10_signed",
            "gold_memory", "avail_gb", "mem_lo_gb", "mem_hi_gb", "memory_claim",
            "gold_constraint", "model_constraint", "verdict_consistent",
            "reason_category", "names_conflict", "gold_why"]


def write_outputs(run_dir, rows, m, info, text):
    out = os.path.join(run_dir, "eval_reasons")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"info": info, **m}, f, indent=1, default=str)
    with open(os.path.join(out, "per_sample.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (";".join(map(str, r[k])) if isinstance(r.get(k), list) else r.get(k)) for k in CSV_COLS})
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return out


def main():
    ap = argparse.ArgumentParser(description="Score the reasoning factors behind model.py verdicts.")
    ap.add_argument("--run_dirs", nargs="+", default=["/home/aditya.m11/tcs/p1_rai/home/runs/gpt54",
                                                      "/home/aditya.m11/tcs/p1_rai/home/runs/gpt56-sol"],
                    help="one or more --out-dir folders of model.py")
    ap.add_argument("--no-annotations", action="store_true", help="ignore annotations.jsonl")
    args = ap.parse_args()

    summary = []
    for run_dir in args.run_dirs:
        raw, info = load_run(run_dir, not args.no_annotations)
        rows = [enrich(r) for r in raw]
        m = evaluate(rows)
        model = Counter(r["model"] for r in rows if r["model"]).most_common(1)
        model = model[0][0] if model else ""
        text = report(run_dir, info, m, model)
        print(text)
        print(f"-> written to {write_outputs(run_dir, rows, m, info, text)}/ (metrics.json, per_sample.csv, report.md)\n")
        w, t, mm, c, u = m["workload"]["all"], m["time"]["perturbed"], m["memory"], m["constraint"], m["cannot_decide"]
        summary.append([model or run_dir, pct(w["match_implicit1"]), pct(t["overlap_rate"]), fx(t["median_signed_factor"]),
                        pct(mm["proven_ok_false_exceeds_rate"]), pct(c["nf_right_constraint_rate"]),
                        pct(c["f_no_constraint_rate"]), pct(c["verdict_consistency_rate"]),
                        u["unjustified_U_n"], pct(u["ambiguity_noticed_rate"])])
    if len(summary) > 1:
        print("\n".join(["## Side by side", ""] + md_table(
            ["model", "workload match", "time overlap (pert.)", "time bias (pert.)", "false mem. exceeds",
             "NF right constraint", "F no constraint", "verdict consistent", "unjustified U", "ambiguity noticed"],
            summary)))


if __name__ == "__main__":
    main()