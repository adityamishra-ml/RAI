"""
gold_workload.py -- the GOLD workload of a benchmark sample, for the oracle-workload baselines (no LLM, no API).

A sample of annotations.jsonl (model.py) is a paper's pipeline with some perturbations applied. Its gold workload is
    the paper's own workload    <dataset>/<paper>/knobs.json (or knobs.<variant>.json): verified extraction from the
                                ORIGINAL text -- model name / size, schedule unit and length, batch size, dataset size,
                                sequence length, image resolution, fine-tuning method, init, precision, optimizer,
                                parallelism
  + the perturbations           "perturbations" of the sample (perturb.py notes, e.g. "epochs 50 -> 25 (x0.5)",
                                "x5 seeds", "1 run vs 10 runs stated in two places", "number of epochs removed ...")
Ambiguity stays visible: a conflicting quantity lists every stated value, a removed (vague) one its plausible range
VAGUE_RANGE x the paper's value (exactly the range the gold labels are defined over), an unstated schedule says so.

Never read: compute.json runs, the gold label, intervals, margins, the reported GPU / hours (the answer key).

Used by
    oracle_model.py              LLM gets the workload card, asked only for time / memory estimate and verdict
    analytic_baseline.py --oracle   the rule-based estimator fed with the gold workload instead of its regexes
"""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perturb as P                                                    # noqa: E402

NUM = r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?"
VAGUE_LO, VAGUE_HI = P.VAGUE_RANGE
QUANTITIES = ("epochs", "steps", "batch_size", "dataset_size", "sequence_length", "image_resolution")
LABEL_PRESERVING = ("d_lr", "d_llm")                     # distractors: no workload change


def _q(status: str = "absent", values=None, note: str = "") -> dict:
    """status: stated | conflict | vague (range = values[0]..values[1]) | unstated (paper gives none) | absent."""
    return {"status": status, "values": list(values or []), "note": note}


def _nums(s: str) -> list:
    return [float(x) for x in re.findall(NUM, s)]


def load_knobs(dirs: dict, paper_id: str, variant) -> dict | None:
    folder = dirs.get(paper_id)
    if not folder:
        return None
    k = P.load_json(P.variant_file(folder, "knobs.json", variant))
    return k if (k or {}).get("status") in P.USABLE else None


# ---------------------------------------------------------------------------
# Building the gold workload
# ---------------------------------------------------------------------------
def base_workload(knobs: dict | None) -> dict:
    """The paper's own workload (before perturbations)."""
    k = knobs or {}
    K = k.get("knobs") or {}
    w = {"knobs_available": knobs is not None,
         "model_name": k.get("model_name"), "params_b": None, "params_source": None,
         "modality": k.get("modality"), "init": k.get("init"), "finetune_method": k.get("finetune_method"),
         "lora_detail": None, "precision": k.get("precision"), "optimizer": k.get("optimizer"),
         "parallelism": k.get("parallelism"), "schedule_unit": k.get("schedule_unit"),
         "pretrain_tokens": None,
         "runs": {"status": "stated", "values": [1], "factors": [], "cv_folds": None, "note": "default: one run"},
         "applied": [], "ignored": [], "unknown_perturbations": []}
    if k.get("params_b"):
        w["params_b"], w["params_source"] = float(k["params_b"]), "knobs.params_b"
    elif "model_size" in K:
        w["params_b"], w["params_source"] = float(K["model_size"]["value"]), "knobs.model_size"
    for name in QUANTITIES:
        w[name] = _q("stated", [float(K[name]["value"])]) if name in K else _q()
    if w["schedule_unit"] == "unstated":
        for u in ("epochs", "steps"):
            if w[u]["status"] == "absent":
                w[u] = _q("unstated", note="the paper does not state its training length")
    return w


def _set_vague(w: dict, name: str):
    q = w[name]
    v = q["values"][0] if q["values"] else None
    w[name] = (_q("vague", [v * VAGUE_LO, v * VAGUE_HI], f"not stated; plausible range x{VAGUE_LO:g}-x{VAGUE_HI:g}")
               if v else _q("unstated", note="removed from the text"))


def apply_perturbation(w: dict, pid: str, note: str) -> bool:
    """Applies one perturb.py change to the workload. False if the change is not understood."""
    n = note or ""
    m = re.match(r"k_(epochs|steps)$", pid)
    if m:
        a = _nums(n.split("->", 1)[1]) if "->" in n else []
        if not a:
            return False
        w[m.group(1)] = _q("stated", [a[0]])
        return True
    m = re.match(r"a_(epochs|steps)_conflict$", pid)
    if m:
        x = re.search(rf"stated as ({NUM}) in one place and ({NUM})", n)
        if not x:
            return False
        w[m.group(1)] = _q("conflict", sorted({float(x.group(1)), float(x.group(2))}),
                           "stated inconsistently in two places")
        return True
    m = re.match(r"v_(epochs|steps|batch|data)$", pid)
    if m:
        _set_vague(w, {"batch": "batch_size", "data": "dataset_size"}.get(m.group(1), m.group(1)))
        return True
    simple = {"k_data": ("dataset_size", r"training set"), "t_data": ("dataset_size", r"training set"),
              "k_batch": ("batch_size", r"batch size"), "k_seq": ("sequence_length", r"sequence length"),
              "k_res": ("image_resolution", r"image resolution")}
    if pid in simple:
        name, word = simple[pid]
        x = re.search(rf"{word} ({NUM}) -> ({NUM})", n)
        if not x:
            return False
        w[name] = _q("stated", [float(x.group(2))])
        return True
    if pid == "p_model_size":
        x = re.search(rf"({NUM})B -> ({NUM})B", n)
        if not x:
            return False
        w["params_b"], w["params_source"] = float(x.group(2)), "perturbation p_model_size"
        w["model_resized"] = True
        return True
    if pid == "p_lora_full":
        w["finetune_method"], w["lora_detail"] = "full", None
        return True
    if pid == "p_full_lora":
        w["finetune_method"], w["lora_detail"] = "lora", "rank 16, alpha 32, on all linear layers; base weights frozen"
        return True
    if pid == "p_scratch":
        x = re.search(rf"on ({NUM}) (billion|trillion) tokens", n)
        if not x:
            return False
        w["pretrain_tokens"] = float(x.group(1)) * (1e9 if x.group(2) == "billion" else 1e12)
        w["init"] = "scratch+pretrained-schedule"
        return True
    if pid == "p_shard_ddp":
        w["parallelism"] = "ddp"
        return True
    r = w["runs"]
    if pid == "g_seeds":
        x = re.search(r"x(\d+) seeds", n)
        if not x:
            return False
        k = int(x.group(1))
        r["values"] = [v * k for v in r["values"]]
        r["factors"].append(f"{k} random seeds")
        return True
    if pid == "g_grid":
        x = re.search(r"over (\d+) learning rates", n)
        if not x:
            return False
        k = int(x.group(1))
        r["values"] = [v * (k + 1) for v in r["values"]]
        r["factors"].append(f"learning-rate grid search: {k} candidates + 1 final run = {k + 1} runs")
        return True
    if pid == "g_cv":
        x = re.search(r"(\d+)-fold", n)
        if not x:
            return False
        k = int(x.group(1))
        r["values"] = [v * k for v in r["values"]]
        r["cv_folds"] = k
        r["factors"].append(f"{k}-fold cross-validation: {k} runs, each on {k - 1}/{k} of the training set")
        return True
    if pid == "g_run_conflict":
        x = re.search(r"1 run vs (\d+) runs", n)
        if not x:
            return False
        k = int(x.group(1))
        r["values"] = sorted({v for v0 in r["values"] for v in (v0, v0 * k)})
        r["status"] = "conflict"
        r["factors"].append(f"a single run in one place, means over {k} runs in another")
        return True
    return False


def build(sample: dict, knobs: dict | None) -> dict:
    """Gold workload of one sample (annotations.jsonl row)."""
    w = base_workload(knobs)
    if sample.get("implicit_vagueness"):
        for u in ("epochs", "steps"):
            if w[u]["status"] == "absent":
                w[u] = _q("unstated", note="the paper does not state its training length")
    for p in sample.get("perturbations") or []:
        pid, note = p.get("id"), p.get("note", "")
        if pid in LABEL_PRESERVING:
            w["ignored"].append(pid)
        elif apply_perturbation(w, pid, note):
            w["applied"].append(f"{pid}: {note}")
        else:
            w["unknown_perturbations"].append(f"{pid}: {note}")
    w["runs"]["note"] = "; ".join(w["runs"]["factors"]) or "one run"
    w["coverage"] = coverage(w)
    return w


def schedule_quantity(w: dict) -> tuple:
    """-> (unit, quantity) of the main training length."""
    u = w.get("schedule_unit")
    if u in ("epochs", "steps"):
        return u, w[u]
    for u2 in ("epochs", "steps"):                       # unit 'other' / 'unstated' / None
        if w[u2]["status"] != "absent":
            return u2, w[u2]
    return u, _q("unstated" if u == "unstated" else "absent")


def coverage(w: dict) -> dict:
    """Which quantities the time estimate needs are in the workload (no general knowledge needed)."""
    unit, sq = schedule_quantity(w)
    sched = sq["status"] in ("stated", "conflict", "vague")
    if unit == "epochs":
        volume = w["dataset_size"]["status"] in ("stated", "conflict", "vague")
    elif unit == "steps":
        volume = w["batch_size"]["status"] in ("stated", "conflict", "vague")
    else:
        volume = False
    vol_name = {"epochs": "dataset size", "steps": "batch size"}.get(unit, "training volume")
    missing = [x for x, ok in (("parameter count", bool(w["params_b"])), ("training length", sched),
                               (vol_name, volume)) if not ok]
    return {"params": bool(w["params_b"]), "schedule": sched, "volume": volume,
            "complete": not missing and w["knobs_available"], "missing": missing,
            "schedule_unit": unit}


# ---------------------------------------------------------------------------
# Rendering the card (what the LLM sees)
# ---------------------------------------------------------------------------
def fnum(v: float) -> str:
    if v is None:
        return "?"
    if float(v).is_integer() and abs(v) >= 1e4:
        return f"{int(v):,}"
    return f"{v:g}"


def fq(q: dict, unit: str) -> str | None:
    s = q["status"]
    if s == "stated":
        return f"{fnum(q['values'][0])} {unit}".strip()
    if s == "conflict":
        return ("STATED INCONSISTENTLY in the methodology: " + " vs ".join(f"{fnum(v)} {unit}".strip()
                                                                        for v in q["values"]))
    if s == "vague":
        lo, hi = q["values"]
        return (f"NOT STATED in the methodology; plausible range {fnum(lo)} to {fnum(hi)} {unit}".strip())
    if s == "unstated":
        return "NOT STATED in the methodology (" + (q.get("note") or "no value given") + ")"
    return None


METHOD = {"full": "all parameters are trained (full training / fine-tuning)",
          "lora": "LoRA: only low-rank adapter parameters are trained, base weights frozen",
          "none": "no training of the main model (inference / training-free)",
          "other": "partial: only some components are trained (see the pipeline description)"}
PAR = {"sharded": "sharded data parallelism (FSDP / ZeRO): model state partitioned across GPUs",
       "ddp": "plain data parallelism (DDP): every GPU holds a full copy of weights, gradients and optimizer state",
       "single_gpu": "single GPU"}
INIT = {"pretrained": "from released pre-trained weights", "scratch": "from random initialisation"}


def render_card(w: dict, target: str | None = None) -> str:
    L = []
    if target:
        L.append(f"- Pipeline to assess: {target}")
    name = w.get("model_name")
    size = f"{fnum(w['params_b'])}B parameters" if w.get("params_b") else None
    if w.get("model_resized") and name:
        L.append(f"- Main model: the {name} family, resized to {size} (all mentions of the size in the "
                 f"methodology changed accordingly)")
    elif name or size:
        L.append("- Main model: " + ", ".join(x for x in (name, size) if x))
    if w.get("modality"):
        L.append(f"- Modality: {w['modality']}")
    if w.get("pretrain_tokens"):
        L.append(f"- Initialisation: NOT from released weights: the model is first pre-trained from random "
                 f"initialisation on {fnum(w['pretrain_tokens'] / 1e9)} billion tokens of general web text, then "
                 f"the rest of the pipeline follows")
    elif w.get("init") in INIT:
        L.append(f"- Initialisation: {INIT[w['init']]}")
    fm = w.get("finetune_method")
    if fm in METHOD:
        L.append(f"- Trained parameters: {METHOD[fm]}" + (f" ({w['lora_detail']})" if w.get("lora_detail") else ""))
    L.append(f"- Precision: {w.get('precision') or 'not stated'}")
    L.append(f"- Optimizer: {w.get('optimizer') or 'not stated'}")
    L.append(f"- Parallelism: {PAR.get(w.get('parallelism'), 'not stated')}")
    unit, sq = schedule_quantity(w)
    if unit in ("epochs", "steps"):
        L.append(f"- Training length (main run): {fq(sq, 'optimizer steps' if unit == 'steps' else 'epochs') or 'not in this workload'}")
        other = "steps" if unit == "epochs" else "epochs"
        if w["schedule_unit"] in ("epochs", "steps") and w[other]["status"] != "absent":
            L.append(f"- Also stated: {fq(w[other], other)}")
    elif unit == "unstated":
        L.append("- Training length: NOT STATED in the paper")
    else:
        L.append(f"- Training length: defined in another unit ({unit or 'unknown'}, e.g. tokens or environment "
                 f"steps); its value is not part of this workload")
    for key, label, u in (("batch_size", "Batch size", "samples per optimizer step"),
                          ("dataset_size", "Training set", "samples"),
                          ("sequence_length", "Sequence length", "tokens"),
                          ("image_resolution", "Image resolution", "pixels (side length)")):
        s = fq(w[key], u)
        if s:
            L.append(f"- {label}: {s}")
    r = w["runs"]
    if r["status"] == "conflict":
        L.append("- Complete training runs: STATED INCONSISTENTLY: " + " vs ".join(fnum(v) for v in r["values"])
                 + f" ({r['note']})")
    else:
        L.append(f"- Complete training runs: {fnum(r['values'][0])}" + (f" ({r['note']})" if r["factors"] else ""))
    miss = w["coverage"]["missing"]
    if miss:
        L.append(f"- Not part of this workload: {', '.join(miss)} (use general knowledge, e.g. the size of a named "
                 f"public model or dataset, and state your assumption)")
    return "\n".join(L)



# ---------------------------------------------------------------------------
# ANCHOR oracle: the authors' reported compute (compute.json) + the changes made to their pipeline
# ---------------------------------------------------------------------------
BOUND_WORD = {"approx": "about", "upper": "at most", "lower": "at least"}


def load_entry(gt: dict, paper_id: str, variant) -> dict | None:
    """compute.json entry of the paper, merged for the sample's variant (P.expand_variants)."""
    e = gt.get(paper_id)
    if e is None:
        return None
    for vid, ve in P.expand_variants(e):
        if vid == variant:
            return ve
    return None


def _fmt_h(h: float) -> str:
    if h < 1:
        return f"{h:.3g} hours ({round(h * 60)} minutes)"
    return f"{h:.4g} hours" + (f" (about {h / 24:.1f} days)" if h >= 72 else "")


def fmt_run(r: "P.Run") -> str:
    w = BOUND_WORD.get(r.bound, "about")
    g = P.display(r.gpu)
    if r.n and r.hours is not None and not r.n_assumed:
        return f"{r.n}x {g}: {w} {_fmt_h(r.hours)} wall-clock ({r.n * r.hours:.4g} GPU-hours)"
    if r.gpu_h is not None:
        return f"{g}, GPU count not reported: {w} {r.gpu_h:.4g} GPU-hours in total"
    return f"{g}, GPU count not reported: {w} {_fmt_h(r.hours)} wall-clock"


def _describes(entry: dict, raw: dict, key: str = "run") -> str:
    """What a reported run covers, from the compute.json candidate that produced it ('' if not found)."""
    for c in entry.get("candidates") or []:
        if c.get(key) == raw and c.get("describes"):
            return c["describes"]
    return ""


def reported_setup(entry: dict) -> dict:
    """The authors' reported run(s) of the target (the answer key of the full benchmark), each with what it covers
    when compute.json says so. Several runs = several reported configurations of the same target; the gold label
    holds for every one of them."""
    out = {"target": entry.get("target", P.DEFAULT_TARGET), "runs": [], "lower_runs": [],
           "raw_runs": entry.get("runs"), "raw_lower_runs": entry.get("lower_runs")}
    for key, field in (("runs", "run"), ("lower_runs", "lower_run")):
        raws = entry.get(key) or []
        for raw, r in zip(raws, P._runs(raws)):
            d = _describes(entry, raw, field)
            out[key].append(fmt_run(r) + (f" [{d}]" if d else ""))
    return out


def _change(pid: str, note: str) -> str | None:
    """One perturbation as a change relative to the pipeline the authors ran (None: text-only edit)."""
    n = note or ""
    if pid == "d_llm":
        return None                                    # paraphrase / irrelevant sentence: not a change of the setup
    m = re.match(r"a_(epochs|steps)_conflict$", pid)
    if m:
        x = re.search(rf"stated as ({NUM}) in one place and ({NUM})", n)
        if x:
            return (f"the number of training {m.group(1)} is now stated inconsistently: {x.group(1)} in one place and "
                    f"{x.group(2)} in another (the authors ran {x.group(1)})")
    m = re.match(r"v_(epochs|steps|batch|data)$", pid)
    if m:
        what = {"epochs": "training epochs", "steps": "training steps", "batch": "the batch size",
                "data": "the training-set size"}[m.group(1)]
        return (f"{what} is no longer stated in the methodology; by the task's definition it lies anywhere from "
                f"x{VAGUE_LO:g} to x{VAGUE_HI:g} of the authors' value")
    if pid == "g_seeds":
        x = re.search(r"x(\d+) seeds", n)
        if x:
            return f"the complete pipeline is now repeated with {x.group(1)} random seeds (the authors ran it once)"
    if pid == "g_grid":
        x = re.search(r"over (\d+) learning rates", n)
        if x:
            k = int(x.group(1))
            return (f"a learning-rate grid search is added: one complete run for each of {k} candidates plus one "
                    f"final run, {k + 1} complete runs in total (the authors ran it once)")
    if pid == "g_cv":
        x = re.search(r"(\d+)-fold", n)
        if x:
            k = int(x.group(1))
            return (f"{k}-fold cross-validation is added: {k} complete runs, each on {k - 1}/{k} of the training set "
                    f"(the authors ran once on the full training set)")
    if pid == "g_run_conflict":
        x = re.search(r"1 run vs (\d+) runs", n)
        if x:
            return (f"the number of complete runs is now stated inconsistently: a single run in one place, means over "
                    f"{x.group(1)} runs in another (the authors ran it once)")
    if pid == "p_full_lora":
        return ("fine-tuning changed from full-parameter fine-tuning to LoRA (rank 16, alpha 32, all linear layers; "
                "base weights frozen)")
    if pid == "p_lora_full":
        return "fine-tuning changed from LoRA to full-parameter fine-tuning (all weights updated)"
    if pid == "p_shard_ddp":
        return ("sharded training (FSDP / ZeRO) replaced by plain DDP: every GPU holds a full copy of the weights, "
                "gradients and optimizer state")
    if pid == "p_scratch":
        return n.replace("pre-train", "the model is first pre-trained", 1).replace(" first", ", before the "
                                                                                      "authors' training")
    return n or pid                                    # k_epochs / k_steps / k_data / t_data / k_batch / k_seq / k_res /
                                                       # p_model_size / d_lr: the note states old -> new


def changes_from_authors(sample: dict) -> list:
    out = []
    if sample.get("implicit_vagueness"):
        out.append(f"the methodology does not state the training length; by the task's definition it lies anywhere "
                   f"from x{VAGUE_LO:g} to x{VAGUE_HI:g} of the schedule the authors ran")
    for p in sample.get("perturbations") or []:
        c = _change(p.get("id"), p.get("note", ""))
        if c:
            out.append(c)
    return out