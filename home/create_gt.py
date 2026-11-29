"""
make_gt.py -- convert <dataset>/output.csv (+ each paper's input.tex) into <dataset>/<arxiv_id>/compute.json.

Expected layout:
    dataset/
      output.csv                 (tab- or comma-separated: title, arxiv_id, gpu, num_gpus, training_time)
      2510.15678/input.tex
      2510.16727/input.tex
      ...
Result:
      dataset/2510.15678/compute.json
      dataset/2510.16727/compute.json

    python make_gt.py dataset                          # CSV = dataset/output.csv
    python make_gt.py dataset --csv other.csv
    python make_gt.py dataset --force                  # also overwrite entries already marked "reviewed"
    python make_gt.py dataset --gt gt.json             # additionally write one combined json (old format)
    python make_gt.py dataset --use-ref                # trust the CSV: entries that would need review are accepted as auto

What it does per paper
  from output.csv : parses the free-text training time into runs (GPU, count, wall-clock h or GPU-h,
                    exact/approximate vs upper bound), keeping every other time mention as a candidate.
  from input.tex  : picks a unique sentence from the training details as `insert_after`
                    (this enables perturb.py's generic perturbations) and lists alternatives;
                    suggests gpu_bound=false for RL / rendering / simulation-heavy papers.

Every compute.json gets a status:
  auto      one clean time mention, GPU known, nothing suspicious -> used by perturb.py as is
  review    usable defaults are filled in, but `review_reasons` explains what a human must check
            (several stages/configs, totals over many runs, per-epoch times, implausible numbers, ...)
            -> skipped by perturb.py until you edit the file and set "status": "reviewed"
            (with --use-ref the CSV is trusted as the reviewer: these entries become `auto`, ref_used=true,
             and the reasons that would have required review are kept in `ref_overrode`)
  no_time   no usable time in the CSV -> skipped

Reviewing = edit runs / lower_runs / target / insert_after, optionally add replicated,
mem_floor_gb and paper-specific "specs", then set "status": "reviewed". Re-running this script never
overwrites a compute.json that is marked "reviewed" (unless --force is given).
"""
import argparse
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perturb import GPU, GPU_RE, canon_gpu

# ---------------------------------------------------------------------------
# 1. Reading the CSV (tab or comma separated, quoted multi-line cells allowed)
# ---------------------------------------------------------------------------
def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        text = f.read()
    delim = "\t" if text.split("\n", 1)[0].count("\t") >= text.split("\n", 1)[0].count(",") else ","
    rows = list(csv.DictReader(text.splitlines(keepends=True), delimiter=delim))
    norm = lambda k: re.sub(r"\s+", "_", (k or "").strip().lower())
    return [{norm(k): (v or "").strip() for k, v in r.items()} for r in rows]


def read_text(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


# ---------------------------------------------------------------------------
# 2. Parsing the free-text training time
# ---------------------------------------------------------------------------
NUM = r"\d[\d,]*(?:\.\d+)?"
GPU_TOK = r"(?:[A-Z]{1,3}\d{2,4}[A-Z]?(?:-\d{2}G)?)"            # H100, A100-40G, MI250X, ...


def _unit(i):
    return (rf"(?P<unit{i}>"
            rf"(?:{GPU_TOK}[\s-]?)?GPU[\s-]?(?:hours?|hrs?|h)\b"      # GPU-hours, A100 GPU-h
            rf"|{GPU_TOK}[\s-](?:hours?|h)\b"                         # H100-h, H200-h
            r"|GPU[\s-]?days?\b"
            r"|(?:minutes?|mins?)\b"
            r"|(?:hours?|hrs?|h)\b"
            r"|days?\b)")


def _mul(i):
    return rf"(?:\s*(?P<mult{i}>k|K|million))?"


TIME_RE = re.compile(
    rf"(?P<dd>{NUM})\s*days?\s+(?P<dh>{NUM})\s*h(?:ours?)?\b"
    rf"|(?P<sum>{NUM}(?:\s*\+\s*{NUM})+){_mul(1)}\s*{_unit(1)}"
    rf"|(?P<lo>{NUM})\s*[-–]\s*(?P<hi>{NUM}){_mul(2)}\s*{_unit(2)}"
    rf"|(?P<one>{NUM}){_mul(3)}\s*{_unit(3)}",
    re.I)
UPPER_RE = re.compile(r"(<|≤|under|within|up to|less than|at most|below)\s*~?\s*$", re.I)
LOWER_RE = re.compile(r"(>|≥|over|more than|at least|above|exceeding|longer than)\s*~?\s*$", re.I)
NGPU_RE = re.compile(rf"(\d+)\s*[×x]\s*(?:NVIDIA\s+)?({GPU_RE.pattern})", re.I)
FLAGS = {  # wording that means the number is not simply "one run of the pipeline"
    r"\btotal\b|cumulative|exploratory": "aggregate over several runs/experiments",
    r"LLMs\)|models\)": "aggregate over many models",
    r"project page|blog|github": "time taken from outside the paper",
    r"per epoch": "time is per epoch, not per pipeline",
    r"per scene": "time is per scene",
    r"in parallel": "parallel job count, not training GPUs",
    r"step \d(?!\s*~?\s*\d)": "a stage has no time given (sum is a lower bound)",
    r"\d\s*/\s*\d[\d,.]*\s*/": "slash-separated values (several stages/models): only one was parsed",
}


def _num(x):
    return float(x.replace(",", ""))


def _mult(m):
    return {"k": 1e3, "K": 1e3, "million": 1e6}.get(m or "", 1.0)


def parse_time(text: str):
    """Return a list of mentions: dict(value_h, kind=wall|gpu_h, bound, lo_h, label, qualifier, gpu, n, span)."""
    t = text.replace("\u2009", " ").replace("\xa0", " ")
    out = []
    if re.search(r"within a (single )?day|in a day|under a day", t, re.I):
        out.append(dict(value=24.0, lo=None, kind="wall", bound="upper", span=(0, 0)))
    for m in TIME_RE.finditer(t):
        g = m.groupdict()
        if g["dd"]:
            out.append(dict(value=_num(g["dd"]) * 24 + _num(g["dh"]), lo=None, kind="wall", bound="approx",
                            unit_text=m.group(0), span=m.span()))
            continue
        unit = (g["unit1"] or g["unit2"] or g["unit3"]).lower()
        mult = _mult(g["mult1"] or g["mult2"] or g["mult3"])
        if g["sum"]:
            v, lo = sum(_num(x) for x in re.split(r"\s*\+\s*", g["sum"])) * mult, None
        elif g["lo"]:
            v, lo = _num(g["hi"]) * mult, _num(g["lo"]) * mult
        else:
            v, lo = _num(g["one"]) * mult, None
        if "gpu" in unit and "day" in unit:
            kind, f = "gpu_h", 24
        elif "gpu" in unit or re.match(rf"{GPU_TOK}[\s-]", unit, re.I):
            kind, f = "gpu_h", 1
        elif unit.startswith("min"):
            kind, f = "wall", 1 / 60
        elif unit.startswith("day"):
            kind, f = "wall", 24
        else:
            kind, f = "wall", 1
        # bound = "upper" if UPPER_RE.search(t[max(0, m.start() - 15):m.start()]) else "approx"
        pre = t[max(0, m.start() - 15):m.start()]
        bound = "upper" if UPPER_RE.search(pre) else "lower" if LOWER_RE.search(pre) else "approx"
        out.append(dict(value=v * f, lo=None if lo is None else lo * f, kind=kind, bound=bound,
                        unit_text=m.group(0), span=m.span()))
    out.sort(key=lambda d: d["span"])

    # mentions inside a parenthesis that follows an earlier mention in the same clause are restatements
    # ("1.2 days (~29 h)"); they are dropped, but recorded so inconsistent ones can be flagged
    keep, dropped = [], []
    for d in out:
        s0 = d["span"][0]
        open_p = t.rfind("(", 0, s0)
        inside = open_p != -1 and ")" not in t[open_p:s0]
        clause_start = max(t.rfind(";", 0, s0), t.rfind("\n", 0, s0))
        if inside and keep and keep[-1]["span"][0] > clause_start and keep[-1]["span"][0] < open_p:
            d["restates"] = len(keep) - 1
            dropped.append(d)
            continue
        keep.append(d)

    # label, qualifier, GPU and GPU count for each mention
    for i, d in enumerate(keep):
        s0, s1 = d["span"]
        cuts = [t.rfind(";", 0, s0) + 1, t.rfind("\n", 0, s0) + 1]
        o = t.rfind(" or ", 0, s0)
        if o != -1:
            cuts.append(o + 4)
        if i > 0:
            cuts.append(keep[i - 1]["span"][1])
        seg_start = max(cuts)
        nxt = keep[i + 1]["span"][0] if i + 1 < len(keep) else len(t)
        after = t[s1:nxt]
        lab = re.sub(r"\([^()]*\)\s*$", "", t[seg_start:s0]) if i > 0 else t[seg_start:s0]
        d["label"] = re.sub(r"^[\s~:,;\-–]+|[\s~:,;\-–]+$", "", lab).strip()
        q = re.match(r"\s*\(([^()]*)\)", after)
        d["qualifier"] = q.group(1).strip() if q and not TIME_RE.search(q.group(1)) else ""
        rest = after[q.end():] if q else after
        fo = re.match(r"\s*(for|on)\s+([^;()\n]+)", rest)
        d["for"] = (fo.group(2).strip() if fo and not GPU_RE.search(fo.group(2)) and not NGPU_RE.search(fo.group(2))
                    else "")
        local = t[s0:nxt]
        ng = NGPU_RE.search(local) or NGPU_RE.search(d["label"])
        d["n"], d["gpu"] = (int(ng.group(1)), ng.group(2)) if ng else (None, None)
        if not d["gpu"]:
            gm = GPU_RE.search(d.get("unit_text", ""))
            d["gpu"] = gm.group(0) if gm else None
        if re.search(r"single GPU", local + " " + d["label"], re.I):
            d["n"] = 1
        per = re.match(r"\s*per\s+([\w\- ]{2,25}?)(?:[;,.(]|$)", after)
        d["per"] = per.group(1).strip() if per else ""
        d.pop("unit_text", None)
    for d in dropped:
        d["label"], d["qualifier"], d["per"], d["gpu"], d["n"], d["for"] = "", "", "", None, None, ""
        d.pop("unit_text", None)
    return keep, dropped


# ---------------------------------------------------------------------------
# 3. Building runs and the review status for one CSV row
# ---------------------------------------------------------------------------
def tagged(cell, kind):
    """'H100 (RL); A100 (SFT)' -> [('H100','RL'), ('A100','SFT')];  '8 (SFT); 16 (RL)' -> [(8,'SFT'), (16,'RL')].
    Parentheses that contain a GPU name ('(+ A800 for detection)') give an extra tagged GPU."""
    out = []
    for part in re.split(r";", cell):
        parens = re.findall(r"\(([^()]*)\)", part)
        bare = re.sub(r"\([^()]*\)", " ", part)
        tag = next((p for p in parens if not (kind == "gpu" and GPU_RE.search(p))), "")
        if kind == "gpu":
            for g in row_gpus(bare):
                out.append((g, tag))
            for p in parens:
                for g in row_gpus(p):
                    out.append((g, re.sub(GPU_RE, "", p).replace("+", "").replace("for", "").strip()))
        else:
            m = re.match(r"\s*(\d+)(?:\s*[-–]\s*(\d+))?\b", bare)       # "8" or a range "1–4"
            if m:
                lo = int(m.group(1))
                out.append(((lo, int(m.group(2) or lo)), tag))
    return out


def match_tag(pairs, text, how=None):
    """Value whose tag appears in text; else the only value; else the only untagged value
    (other values are tagged exceptions such as '(+ A800 for detection)'); else None."""
    how = how if how is not None else []
    for v, tag in pairs:
        words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]+", tag) if len(w) >= 2 and w.lower() not in
                 ("for", "per", "in", "the", "and", "also", "on", "tasks", "gpu", "runs", "run")]
        if words and re.search(r"\b" + re.escape(words[0]) + r"\b", text, re.I):
            how.append("tag")
            return v
    vals = {v for v, _ in pairs}
    if len(vals) == 1:
        how.append("only")
        return vals.pop()
    untagged = {v for v, tag in pairs if not tag}
    if len(untagged) == 1:
        how.append("untagged-default")
        return untagged.pop()
    return None


def row_gpus(cell):
    found = []
    for m in GPU_RE.finditer(cell):
        try:
            g = canon_gpu(cell[m.start():m.end() + 12])
        except ValueError:
            continue
        if g not in found:
            found.append(g)
    return found


def to_run(d, gpu_pairs, n_pairs, context):
    how = []
    gpu = canon_gpu(d["gpu"]) if d["gpu"] else match_tag(gpu_pairs, context, how)
    d["gpu_how"] = how[0] if how else ("inline" if d["gpu"] else "none")
    nr = (d["n"], d["n"]) if d["n"] else match_tag(n_pairs, context)      # (min, max) GPU count or None
    key = "gpu_hours" if d["kind"] == "gpu_h" else "hours"
    if d["kind"] == "gpu_h":
        # GPU-hours already fix the work. perturb.py's best case divides them by the budget's GPUs and its
        # worst case assumes no speed-up beyond the reported count, so the SMALLEST count is the safe one;
        # unknown -> 1 GPU.
        run = {"gpu": gpu, "n": nr[0] if nr else 1, "bound": d["bound"], key: round(d["value"], 4)}
        if not nr:
            run["n_assumed"] = True
        n_lo = run["n"]
    else:
        # wall-clock: the count sets the work (GPU-h = n x h). Unknown stays null (assuming 1 would under-count);
        # a range "4–8" -> full run at the max count (safe worst case + memory), lower bound at the min count.
        run = {"gpu": gpu, "n": nr[1] if nr else None, "bound": d["bound"], key: round(d["value"], 4)}
        n_lo = nr[0] if nr else None
    lower = None
    if d.get("lo") is not None or n_lo != run["n"]:
        lower = {k: v for k, v in run.items() if k != "n_assumed"}
        lower["n"] = n_lo
        lower[key] = round(d["lo"] if d.get("lo") is not None else d["value"], 4)
    return run, lower


def describe(d):
    q = "" if GPU_RE.search(d["qualifier"]) or NGPU_RE.search(d["qualifier"]) else d["qualifier"]
    lab = re.sub(r"(<|≤|>|≥|under|within|up to|less than|at most|below|over|more than|at least|above|"r"exceeding|longer than|about|~|[\d.,]+\s*/)\s*$", "", d["label"]).strip()
    lab = re.sub(r"^([\d.,]+\s*/\s*)+", "", lab).strip()
    lab = re.sub(r"^(e\.g\.|i\.e\.|eg|ie)[,:]?\s*", "", lab, flags=re.I)
    lab = re.sub(r"\s+(in|on|for|with|takes|took|=)$", "", lab, flags=re.I).strip()
    bits = [lab, q, d["for"], d["per"] and f"one {d['per']}"]
    return "; ".join(b for b in bits if b)


NOTE_ONLY = ("GPU count unknown", "only an upper bound")


def convert_row(row, use_ref=False):
    pid = row.get("arxiv_id", "").strip()
    time_txt = row.get("training_time", "")
    gpu_cell, n_cell = row.get("gpu", ""), row.get("num_gpus", "")
    gpu_pairs, n_pairs = tagged(gpu_cell, "gpu"), tagged(n_cell, "n")
    reasons, notes = [], []

    ments, dropped = parse_time(time_txt)
    entry = {"status": "auto", "source": {"gpu": gpu_cell, "num_gpus": n_cell, "training_time": time_txt}}
    if not ments:
        entry.update(status="no_time", runs=[], review_reasons=["no training time in the CSV"])
        return pid, entry

    candidates = []
    for d in ments:
        a, b = d["span"]
        context = " ".join([d["label"], d["qualifier"], time_txt[a:b + 40]])
        run, lower = to_run(d, gpu_pairs, n_pairs, context)
        candidates.append({"text": time_txt[a:b] or "within a day", "describes": describe(d),
                           "run": run, "lower_run": lower, "gpu_how": d["gpu_how"]})
    if use_ref:   # the CSV is the reference: if a run's GPU / count was not matched, take the first one listed in the CSV
        for c in candidates:
            if not c["run"]["gpu"] and gpu_pairs:
                c["run"]["gpu"], c["gpu_how"] = gpu_pairs[0][0], "ref-first"
            if c["run"]["n"] is None and n_pairs:
                c["run"]["n"], c["n_ref"] = n_pairs[0][0][1], True        # max of the first listed count
    usable = [c for c in candidates if c["run"]["gpu"]]
    if not usable:
        entry.update(status="review", runs=[], candidates=candidates,
                     review_reasons=[f"GPU type ambiguous ({', '.join(g for g, _ in gpu_pairs) or 'none'})"])
        return pid, entry

    # default: the first mention that is a whole-pipeline time (not per epoch / per scene)
    first = next((c for c in usable if not re.search(r"per (epoch|scene)", c["describes"])), usable[0])
    i0 = candidates.index(first)
    group = [first]
    for j in range(i0 + 1, len(candidates)):
        between = time_txt[ments[j - 1]["span"][1]:ments[j]["span"][0]]
        if not re.search(r"\b(or|vs\.?|versus)\b", between, re.I) or re.search(r"[;\n]", between):
            break
        group.append(candidates[j])
    group = [c for c in group if c["run"]["gpu"]]
    entry["runs"] = [c["run"] for c in group]
    lows = [c["lower_run"] for c in group if c["lower_run"]]
    if lows:
        entry["lower_runs"] = lows
    if len(group) > 1:
        notes.append(f"{len(group)} hardware configurations of the same pipeline kept as runs "
                     f"(each is an existence proof; perturb.py uses the tightest)")
    if first["describes"]:
        entry["target"] = (f"Run the following training, as described in the methodology, to completion: "
                           f"{first['describes']}.")
    if len(candidates) > 1:
        entry["candidates"] = candidates
        reasons.append(f"{len(candidates)} time mentions (stages / configurations / alternatives): keep the one the "
                       f"target refers to; the SAME pipeline on other hardware can stay in runs, cheaper partial "
                       f"runs go to lower_runs")
    if first["gpu_how"] == "ref-first":
        reasons.append(f"GPU type ambiguous in the CSV ({', '.join(dict.fromkeys(g for g, _ in gpu_pairs))}): "
                       f"first listed GPU used")
    if first.get("n_ref"):
        reasons.append(f"GPU count not matched to this run ({n_cell}): first listed count used")
    if first["gpu_how"] == "untagged-default":
        notes.append(f"GPU {first['run']['gpu']} assumed (other GPUs in the CSV are tagged as exceptions)")
    if False:
        reasons.append(f"several GPU types in the CSV ({', '.join(dict.fromkeys(g for g, _ in gpu_pairs))}): "
                       f"check each run's GPU")
    for d in dropped:                                  # inconsistent parenthetical restatement?
        p = ments[min(d["restates"], len(ments) - 1)]
        pv = p["value"] / (first["run"]["n"] or 1) if p["kind"] == "gpu_h" and d["kind"] == "wall" else p["value"]
        if d["kind"] == "gpu_h" and p["kind"] == "wall":
            pv = p["value"] * (first["run"]["n"] or 1)
        if not (0.65 <= d["value"] / pv <= 1.35):
            reasons.append(f"a parenthetical time ({d['value']:.3g} h) disagrees with the main one ({pv:.3g} h)")
    for pat, why in FLAGS.items():
        if re.search(pat, time_txt + " " + n_cell, re.I):
            reasons.append(why)
    r = first["run"]
    wall = r.get("hours") or (r["gpu_hours"] / r["n"] if r.get("gpu_hours") and r["n"] and
                              not r.get("n_assumed") else None)
    if wall and wall > 24 * 90:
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
    for c in candidates:
        c.pop("gpu_how", None)
        c.pop("n_ref", None)
    if reasons:
        reasons = list(dict.fromkeys(reasons))
        if use_ref:       # the reference CSV is trusted: no human review needed, reasons are kept for the audit trail
            entry["ref_used"] = True
            entry["ref_overrode"] = reasons
        else:
            entry["status"] = "review"
            entry["review_reasons"] = reasons
    if notes:
        entry["notes"] = notes
    return pid, entry


# ---------------------------------------------------------------------------
# 4. What the .tex adds
# ---------------------------------------------------------------------------
TRAIN_KW = {r"learning rate": 3, r"batch size": 3, r"\bepochs?\b": 3, r"\bsteps?\b": 2, r"iterations?": 2,
            r"\bAdamW?\b|optimi[sz]er|\bSGD\b": 3, r"warm-?up": 2, r"\btrain(ed|ing)?\b": 1, r"fine-?tun": 1,
            r"weight decay": 2, r"schedul": 1, r"precision|bf16|fp16": 1}
HEAD_KW = re.compile(r"implementation|training|setup|experimental|details|hyper-?param", re.I)
NON_GPU_BOUND = re.compile(r"\bAtari\b|MuJoCo|\benvironment steps\b|rasteri[sz]|Gaussian splatting|3DGS|"
                           r"simulator|ray[- ]tracing|\bCPU\b", re.I)


def sentences(tex):
    """(sentence, start offset, nearest preceding heading) for prose sentences."""
    heads = [(m.start(), m.group(1) or m.group(2) or "")
             for m in re.finditer(r"\\(?:sub)*section\*?\{([^}]*)\}|\\(?:textbf|paragraph)\{([^}]*)\}", tex)]
    out = []
    for para in re.finditer(r"[^\n]+", tex):
        line = para.group(0)
        if line.lstrip().startswith(("\\", "%")) and not line.lstrip().startswith("\\textbf"):
            continue
        pos = 0
        for piece in re.split(r"(?<=[.!?])\s+(?=[A-Z\\$(])", line):   # decimals like 0.01 stay intact
            st = line.find(piece, pos)
            pos = st + len(piece)
            sent = piece.strip()
            if not sent.endswith((".", "!", "?")):
                continue
            start = para.start() + st
            head = ""
            for p, h in heads:
                if p <= start:
                    head = h
            out.append((sent, start, head))
    return out


def pick_anchor(tex):
    scored = []
    app = tex.find("\\appendix")
    for sent, pos, head in sentences(tex):
        if not (40 <= len(sent) <= 400) or "[REDACTED]" in sent or tex.count(sent) != 1 or sent.startswith("\\"):
            continue
        sc = sum(w for pat, w in TRAIN_KW.items() if re.search(pat, sent, re.I))
        if HEAD_KW.search(head or ""):
            sc += 3
        if app != -1 and pos > app:
            sc -= 3                                   # prefer the main text over the appendix
        if sc >= 4:
            scored.append((sc, sent))
    scored.sort(key=lambda x: -x[0])
    return [s for _, s in scored[:4]]


def from_tex(tex):
    add, notes = {}, []
    anchors = pick_anchor(tex)
    if anchors:
        add["insert_after"] = anchors[0]
        if len(anchors) > 1:
            add["insert_after_alternatives"] = anchors[1:]
    else:
        notes.append("no training-details sentence found for insert_after (generic perturbations disabled)")
    if NON_GPU_BOUND.search(tex):
        add["gpu_bound"] = False
        notes.append("set gpu_bound=false (RL/rendering/simulation keywords found) -- check")
    sizes = sorted({m.group(1) + "B" for m in re.finditer(r"(?<![\w.])(\d{1,3}(?:\.\d)?)\s?B\b(?![a-z])", tex)},
                   key=lambda x: float(x[:-1]))
    if sizes:
        add["suggest_model_sizes"] = sizes     # hint for mem_floor_gb (FP16 weights = 2 GB per billion params)
    return add, notes


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default="/home/aditya.m11/tcs/p1_rai/code/dataset-tex",
                    help="dataset directory: <arxiv_id>/input.tex per paper, output.csv in its root")
    ap.add_argument("--csv", default="/home/aditya.m11/tcs/p1_rai/code/dataset-tex/output.csv", help="training-time CSV (default: <dataset>/output.csv)")
    ap.add_argument("--force", action="store_true", help="also overwrite compute.json files marked 'reviewed'")
    ap.add_argument("--use-ref", action="store_true",
                    help="trust the CSV (time, GPU, count) where a review would normally be required: such entries become "
                         "'auto' instead of 'review' (default: off)")
    ap.add_argument("--gt", default=None, help="optionally also write one combined json of all entries (old gt.json)")
    args = ap.parse_args()

    root = args.dataset
    csv_path = args.csv or os.path.join(root, "output.csv")
    if not os.path.isdir(root):
        sys.exit(f"dataset directory not found: {root}")
    if not os.path.isfile(csv_path):
        sys.exit(f"CSV not found: {csv_path}")

    gt, stats, no_folder, seen, n_ref = {}, {}, [], set(), 0
    for row in read_csv(csv_path):
        pid, entry = convert_row(row, args.use_ref)
        if not pid:
            continue
        seen.add(pid)
        pdir = os.path.join(root, pid)
        if not os.path.isdir(pdir):
            no_folder.append(pid)
            continue
        cj = os.path.join(pdir, "compute.json")

        old = {}
        if os.path.isfile(cj):
            try:
                with open(cj, encoding="utf-8") as f:
                    old = json.load(f)
            except ValueError:
                old = {}
        if old.get("status") == "reviewed" and not args.force:        # never overwrite human review
            gt[pid] = old
            stats["reviewed (kept)"] = stats.get("reviewed (kept)", 0) + 1
            continue
        if old and "status" not in old:                                # e.g. a compute.json from prepare_data.py
            bak = os.path.join(pdir, "compute_prepare_data.json")
            if not os.path.exists(bak):
                os.replace(cj, bak)

        tex_path = os.path.join(pdir, "input.tex")
        if os.path.isfile(tex_path):
            add, notes = from_tex(read_text(tex_path))
            entry.update(add)
            if notes:
                entry.setdefault("tex_notes", []).extend(notes)
        else:
            entry.setdefault("tex_notes", []).append("no input.tex found in the paper folder")

        entry = {"paper_id": pid, "title": row.get("title", ""), **entry}
        with open(cj, "w", encoding="utf-8") as f:
            json.dump(entry, f, indent=1, ensure_ascii=False)
        gt[pid] = entry
        stats[entry["status"]] = stats.get(entry["status"], 0) + 1
        n_ref += bool(entry.get("ref_used"))

    if args.gt:
        with open(args.gt, "w", encoding="utf-8") as f:
            json.dump(gt, f, indent=1, ensure_ascii=False)

    print(f"wrote compute.json for {len(gt)} papers in {root}/ -> " + ", ".join(f"{k}: {v}" for k, v in sorted(stats.items())))
    if n_ref:
        print(f"  --use-ref: {n_ref} entries that would have needed review were accepted from the CSV "
              f"(see 'ref_overrode' in their compute.json)")
    for pid, e in gt.items():
        if e.get("status") in ("review", "no_time"):
            print(f"  [{e['status']}] {pid}: " + " | ".join(e.get("review_reasons", [])))
    if no_folder:
        print(f"WARNING: {len(no_folder)} CSV rows have no folder in {root}/: " + ", ".join(no_folder))
    extra = sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "input.tex")) and d not in seen)
    if extra:
        print(f"WARNING: {len(extra)} folders with input.tex have no row in the CSV: " + ", ".join(extra))


if __name__ == "__main__":
    main()