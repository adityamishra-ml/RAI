# #!/usr/bin/env python3
# """
# eval.py -- score the compute-feasibility predictions written by model.py.

# Reads   <run_dir>/results.jsonl        model answers (one row per API call, retries appended)
#         <run_dir>/annotations.jsonl    current gold labels (optional, recommended)
# Writes  <run_dir>/eval/metrics.json    every number in the report
#         <run_dir>/eval/per_sample.csv  one row per scored sample, for error analysis
#         <run_dir>/eval/report.md       the report that is also printed

# Steps
#   1. Keeps the last error-free answer per sample. If annotations.jsonl exists, keeps only answers whose
#      (instance_id, prompt_sha256) is in it and takes the gold label from it, so answers to an older prompt
#      or an older GT are dropped (and counted as stale).
#   2. Re-parses every response with a strict parser: the verdict line must START with "Verdict", and a
#      verdict line that lists all three options (template echo) or no option counts as Unparsed.
#      The label parsed by model.py is kept for comparison.
#   3. Reports, separately for perturbed samples, original samples and all samples:
#        accuracy, macro-F1 and balanced accuracy with 95% bootstrap CIs (resampling papers, since samples of
#        one paper are correlated), the always-"Feasible" baseline, the confusion matrix, per-class P/R/F1;
#      and for perturbed samples, accuracy by GPU direction, gold label, Not-feasible reason (memory vs time),
#      perturbation category and id, number of perturbations, difficulty (margin to the deadline) and stated
#      confidence; plus time-estimate accuracy against the gold time interval, and token usage.
#      Unparsed answers count as wrong everywhere.

# Usage
#     python eval.py runs/gpt54
#     python eval.py runs/gpt54 runs/other_model      # each run is scored, then a side-by-side summary
#     python eval.py runs/gpt54 --no-annotations      # score results.jsonl alone (no stale filtering)
# """
# from __future__ import annotations

# import argparse
# import csv
# import json
# import math
# import os
# import random
# import re
# import statistics
# from collections import Counter, defaultdict

# F, NF, U = "Feasible", "Not feasible", "Cannot be decided"
# LABELS = [F, NF, U]
# UNPARSED = "Unparsed"
# SHORT = {F: "F", NF: "NF", U: "U", UNPARSED: "?"}


# # ---------------------------------------------------------------------------
# # Loading
# # ---------------------------------------------------------------------------
# def read_jsonl(path: str) -> list:
#     rows, bad = [], 0
#     if not os.path.isfile(path):
#         return rows
#     with open(path, encoding="utf-8") as f:
#         for line in f:
#             if not line.strip():
#                 continue
#             try:
#                 rows.append(json.loads(line))
#             except json.JSONDecodeError:
#                 bad += 1                                   # e.g. a line cut off by a crash
#     if bad:
#         print(f"  {path}: skipped {bad} unreadable line(s)")
#     return rows


# def load_run(run_dir: str, use_annotations: bool) -> tuple[list, dict]:
#     res = read_jsonl(os.path.join(run_dir, "results.jsonl"))
#     if not res:
#         raise SystemExit(f"{run_dir}: no results.jsonl or it is empty")
#     ann = read_jsonl(os.path.join(run_dir, "annotations.jsonl")) if use_annotations else []
#     info = {"result_rows": len(res), "error_rows": sum(1 for r in res if r.get("error"))}

#     key = (lambda r: (r["instance_id"], r.get("prompt_sha256"))) if ann else (lambda r: r["instance_id"])
#     latest, answered = {}, Counter()
#     for r in res:
#         if r.get("error"):
#             continue
#         answered[key(r)] += 1
#         latest[key(r)] = r                                 # later rows win
#     info["duplicate_answers"] = sum(c - 1 for c in answered.values())
#     info["errors_never_answered"] = len({key(r) for r in res if r.get("error")} - set(latest))

#     if not ann:
#         info.update(annotations_used=False, missing=0, stale=0)
#         return list(latest.values()), info

#     gold = {key(a): a for a in ann}
#     rows = []
#     for k, a in gold.items():
#         if k in latest:
#             r = dict(latest[k])
#             for f in ("gold_label", "why", "intervals", "budget", "type", "gpu_direction",
#                       "perturbation_ids", "perturbation_types", "paper_id"):
#                 if f in a:
#                     r[f] = a[f]                            # gold side always from the current annotations
#             rows.append(r)
#     info.update(annotations_used=True, annotated=len(gold),
#                 missing=sum(1 for k in gold if k not in latest),     # annotated but no usable answer
#                 stale=sum(1 for k in latest if k not in gold))       # answers to old prompts / old GT
#     return rows, info


# # ---------------------------------------------------------------------------
# # Parsing the model's answer
# # ---------------------------------------------------------------------------
# _MD = " \t*_`#>:-–—"
# VERDICT_RE = re.compile(r"^[ \t>*_#`-]*verdict\b[ \t*_`]*[:\-–—]?(.*)$", re.I | re.M)
# LABEL_RE = re.compile(
#     r"\bnot\s+feasible|\binfeasible|\bunfeasible|\bnon-?feasible"
#     r"|(?:\bcan\s?not|\bcan't|\bcannot)\s+be\s+(?:decided|determined)|\bundecid\w*|\bindeterminate"
#     r"|\bfeasible", re.I)
# CONF_RE = re.compile(r"^[ \t>*_#`-]*confidence\b[ \t*_`]*[:\-–—]?[ \t*_`]*(low|medium|high)", re.I | re.M)
# EST_RE = re.compile(r"^[ \t>*_#`-]*estimated\s+(?:wall[- ]?clock\s+)?time\b[ \t*_`]*[:\-–—]?(.*)$", re.I | re.M)
# RANGE_RE = re.compile(
#     r"(\d+(?:\.\d+)?)(?:\s*(?:-|–|—|to)\s*(\d+(?:\.\d+)?))?\s*"
#     r"(gpu[- ]?h(?:ours?|rs?)?|minutes?|mins?|min|hours?|hrs?|h|days?|d|weeks?|wks?|w|months?|mo)\b", re.I)


# def _label_of(match: str) -> str:
#     m = match.lower()
#     if m == "feasible":
#         return F
#     return NF if "feasible" in m else U


# def parse_verdict(text: str) -> tuple[str, str, str]:
#     """-> (label or UNPARSED, verdict text, status). status: ok | multi | empty | no_verdict | no_label | template_echo"""
#     if not text or not text.strip():
#         return UNPARSED, "", "empty"
#     m = VERDICT_RE.search(text)
#     if not m:
#         return UNPARSED, "", "no_verdict"
#     line = m.group(1).strip(_MD)
#     if not line:                                           # "## Verdict" with the label on the next line
#         rest = [l.strip(_MD) for l in text[m.end():].splitlines()]
#         line = next((l for l in rest if l), "")
#     found = [_label_of(x.group(0)) for x in LABEL_RE.finditer(line)]
#     if not found:
#         return UNPARSED, line, "no_label"                  # e.g. "Borderline"
#     if len(set(found)) == 3:
#         return UNPARSED, line, "template_echo"             # "Feasible / Can not be decided / Not feasible"
#     return found[0], line, ("ok" if len(set(found)) == 1 else "multi")


# def parse_confidence(text: str):
#     m = CONF_RE.search(text or "")
#     return m.group(1).capitalize() if m else None


# def parse_estimate(text: str, n_gpus: int):
#     """'6-10 h' -> (6, 10) in wall-clock hours; GPU-hours are divided by the budget's GPU count."""
#     m = EST_RE.search(text or "")
#     if not m:
#         return None
#     s = re.split(r"peak\s+memory", m.group(1), flags=re.I)[0]
#     s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)              # 1,200 -> 1200
#     r = RANGE_RE.search(s)
#     if not r:
#         return None
#     lo = float(r.group(1))
#     hi = float(r.group(2)) if r.group(2) else lo
#     u = r.group(3).lower()
#     if u.startswith("gpu"):
#         mult = 1.0 / max(n_gpus or 1, 1)
#     elif u.startswith("mi"):
#         mult = 1 / 60
#     elif u.startswith("mo"):
#         mult = 730.0
#     elif u.startswith("w"):
#         mult = 168.0
#     elif u.startswith("d"):
#         mult = 24.0
#     else:
#         mult = 1.0
#     lo, hi = sorted((lo * mult, hi * mult))
#     return (lo, hi) if hi > 0 else None


# # ---------------------------------------------------------------------------
# # Per-sample features
# # ---------------------------------------------------------------------------
# def gold_time(r: dict):
#     """(lo, hi, reference) in hours for the gold run time, or None when it is not defined."""
#     if r.get("type") == "original":
#         h = (r.get("budget") or {}).get("hours")
#         return (0.9 * h, 1.1 * h, h) if h else None
#     iv = r.get("intervals") or []
#     if len(iv) != 1:                                       # several readings (Cannot be decided): no single time
#         return None
#     lo = iv[0].get("t_best_h") or 0.0
#     hi = iv[0].get("t_worst_h")
#     hi = math.inf if hi is None else hi
#     if math.isfinite(hi) and lo > 0:
#         ref = math.sqrt(lo * hi)
#     elif math.isfinite(hi):
#         ref = hi
#     elif lo > 0:
#         ref = lo
#     else:
#         return None
#     return lo, hi, ref


# def difficulty(r: dict):
#     """(margin, Not-feasible reason). margin >= 1; close to 1 = the budget is close to the decision boundary."""
#     iv, gold = r.get("intervals") or [], r.get("gold_label")
#     h = (r.get("budget") or {}).get("hours")
#     if not iv or not h:
#         return None, None
#     if gold == F:
#         his = [x["t_worst_h"] for x in iv if x.get("t_worst_h")]
#         return (h / max(his) if his else None), None
#     if gold == NF:
#         mem = [x.get("memory") == "below_floor" for x in iv]
#         if all(mem):
#             return None, "memory"
#         los = [x["t_best_h"] for x, m in zip(iv, mem) if not m]
#         return min(los) / (1.5 * h), ("time" if not any(mem) else "mixed")
#     return None, None


# def margin_bucket(m):
#     if m is None:
#         return None
#     for lim, name in ((1.1, "1.0-1.1 (hardest)"), (1.25, "1.1-1.25"), (1.5, "1.25-1.5"), (2.0, "1.5-2")):
#         if m < lim:
#             return name
#     return ">=2 (easiest)"


# def enrich(r: dict) -> dict:
#     text = r.get("response") or ""
#     pred, vline, status = parse_verdict(text)
#     budget = r.get("budget") or {}
#     est = parse_estimate(text, budget.get("n"))
#     g = gold_time(r)
#     margin, nf_reason = difficulty(r)
#     t = dict(
#         instance_id=r["instance_id"], paper_id=r.get("paper_id") or r["instance_id"].split(":")[0],
#         type=r.get("type", "perturbed"), gpu_direction=r.get("gpu_direction", "none"),
#         gold=r.get("gold_label"), pred=pred, pred_model_py=r.get("pred_label"),
#         has_model_py_pred=("pred_label" in r), parse_status=status,
#         verdict_text=vline, correct=(pred == r.get("gold_label")), confidence=parse_confidence(text),
#         est_lo_h=est[0] if est else None, est_hi_h=est[1] if est else None,
#         gold_lo_h=g[0] if g else None, gold_hi_h=g[1] if g else None, gold_ref_h=g[2] if g else None,
#         budget_gpu=budget.get("gpu"), budget_n=budget.get("n"), budget_hours=budget.get("hours"),
#         margin=round(margin, 3) if margin else None, margin_bucket=margin_bucket(margin), nf_reason=nf_reason,
#         k=len(r.get("perturbation_ids") or []),
#         perturbation_ids=list(r.get("perturbation_ids") or []),
#         perturbation_types=[x for x in (r.get("perturbation_types") or []) if x and not x.startswith("gpu_")],
#         finish_reason=r.get("finish_reason"), truncated=(r.get("finish_reason") == "length" or not text.strip()),
#         usage=r.get("usage") or {}, latency_s=r.get("latency_s"), model=r.get("model"), gold_why=r.get("why", ""),
#     )
#     if est and g:
#         mid = math.sqrt(est[0] * est[1]) if est[0] > 0 else est[1]
#         t["time_overlap"] = est[0] <= g[1] and est[1] >= g[0]
#         t["time_log10_err"] = abs(math.log10(mid / g[2])) if mid > 0 else None
#     else:
#         t["time_overlap"], t["time_log10_err"] = None, None
#     return t


# # ---------------------------------------------------------------------------
# # Metrics
# # ---------------------------------------------------------------------------
# def scores(rows: list) -> dict:
#     n = len(rows)
#     if not n:
#         return {"n": 0}
#     present = [l for l in LABELS if any(r["gold"] == l for r in rows)]
#     per = {}
#     for l in present:
#         tp = sum(1 for r in rows if r["gold"] == l and r["pred"] == l)
#         fp = sum(1 for r in rows if r["gold"] != l and r["pred"] == l)
#         fn = sum(1 for r in rows if r["gold"] == l and r["pred"] != l)
#         p = tp / (tp + fp) if tp + fp else 0.0
#         rc = tp / (tp + fn) if tp + fn else 0.0
#         per[l] = {"support": tp + fn, "precision": p, "recall": rc, "f1": 2 * p * rc / (p + rc) if p + rc else 0.0}
#     return {"n": n, "accuracy": sum(r["correct"] for r in rows) / n,
#             "macro_f1": statistics.mean(v["f1"] for v in per.values()),
#             "balanced_accuracy": statistics.mean(v["recall"] for v in per.values()),
#             "unparsed_rate": sum(r["pred"] == UNPARSED for r in rows) / n, "per_class": per}


# def bootstrap(rows: list, reps: int, seed: int = 0) -> dict:
#     """95% CIs, resampling papers (clusters) with replacement."""
#     by_paper = defaultdict(list)
#     for r in rows:
#         by_paper[r["paper_id"]].append(r)
#     papers, rng, out = list(by_paper), random.Random(seed), defaultdict(list)
#     if len(papers) < 2 or reps <= 0:
#         return {}
#     for _ in range(reps):
#         sample = [r for p in (rng.choice(papers) for _ in papers) for r in by_paper[p]]
#         s = scores(sample)
#         for k in ("accuracy", "macro_f1", "balanced_accuracy"):
#             out[k].append(s[k])
#     ci = {}
#     for k, v in out.items():
#         v.sort()
#         ci[k] = (v[int(0.025 * len(v))], v[min(len(v) - 1, int(0.975 * len(v)))])
#     return ci


# def baseline_always(rows: list, label: str) -> dict:
#     return scores([dict(r, pred=label, correct=(r["gold"] == label)) for r in rows])


# def confusion(rows: list) -> dict:
#     c = defaultdict(Counter)
#     for r in rows:
#         c[r["gold"]][r["pred"]] += 1
#     return {g: dict(v) for g, v in c.items()}


# MARGIN_ORDER = ["1.0-1.1 (hardest)", "1.1-1.25", "1.25-1.5", "1.5-2", ">=2 (easiest)"]


# def breakdown(rows: list, keyfn, multi: bool = False, order=None) -> dict:
#     """Accuracy and prediction mix per group. order: None = largest group first, 'key' = sorted keys, or a list."""
#     groups = defaultdict(list)
#     for r in rows:
#         keys = keyfn(r)
#         for k in (keys if multi else [keys]):
#             if k is not None and k != "":
#                 groups[k].append(r)
#     out = {}
#     for k, g in groups.items():
#         pd = Counter(r["pred"] for r in g)
#         out[str(k)] = {"n": len(g), "accuracy": sum(r["correct"] for r in g) / len(g),
#                        "pred": {SHORT[l]: pd.get(l, 0) for l in LABELS + [UNPARSED]}}
#     if order == "key":
#         return dict(sorted(out.items(), key=lambda kv: kv[0]))
#     if isinstance(order, list):
#         return {k: out[k] for k in order if k in out}
#     return dict(sorted(out.items(), key=lambda kv: (-kv[1]["n"], kv[0])))


# def time_metrics(rows: list) -> dict:
#     with_gold = [r for r in rows if r["gold_ref_h"] is not None]
#     parsed = [r for r in with_gold if r["est_lo_h"] is not None]
#     errs = [r["time_log10_err"] for r in parsed if r["time_log10_err"] is not None]
#     return {"with_gold_time": len(with_gold), "estimate_parsed": len(parsed),
#             "overlap_rate": (sum(bool(r["time_overlap"]) for r in parsed) / len(parsed)) if parsed else None,
#             "within_2x_rate": (sum(e <= math.log10(2) for e in errs) / len(errs)) if errs else None,
#             "median_factor_off": (10 ** statistics.median(errs)) if errs else None}


# def usage_metrics(rows: list) -> dict:
#     def tot(f):
#         return sum((r["usage"] or {}).get(f) or 0 for r in rows)
#     reasoning = sum(((r["usage"] or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
#                     for r in rows)
#     lat = [r["latency_s"] for r in rows if r["latency_s"] is not None]
#     return {"prompt_tokens": tot("prompt_tokens"), "completion_tokens": tot("completion_tokens"),
#             "reasoning_tokens": reasoning, "median_latency_s": statistics.median(lat) if lat else None,
#             "finish_reasons": dict(Counter(str(r["finish_reason"]) for r in rows)),
#             "truncated_or_empty": sum(r["truncated"] for r in rows)}


# def evaluate(rows: list, reps: int) -> dict:
#     splits = {"perturbed": [r for r in rows if r["type"] == "perturbed"],
#               "original": [r for r in rows if r["type"] == "original"], "all": rows}
#     out = {"splits": {}}
#     for name, rs in splits.items():
#         if not rs:
#             continue
#         out["splits"][name] = {"scores": scores(rs), "ci95": bootstrap(rs, reps),
#                                "baseline_always_feasible": baseline_always(rs, F), "confusion": confusion(rs)}
#     p = splits["perturbed"]
#     out["breakdowns"] = {
#         "gpu_direction": breakdown(p, lambda r: r["gpu_direction"]),
#         "gold_label": breakdown(p, lambda r: r["gold"]),
#         "not_feasible_reason": breakdown([r for r in p if r["gold"] == NF], lambda r: r["nf_reason"]),
#         "difficulty_margin": breakdown(p, lambda r: r["margin_bucket"], order=MARGIN_ORDER),
#         "n_perturbations": breakdown(p, lambda r: r["k"], order="key"),
#         "perturbation_category": breakdown(p, lambda r: r["perturbation_types"] or ["none"], multi=True),
#         "perturbation_id": breakdown(p, lambda r: r["perturbation_ids"] or ["none"], multi=True),
#         "confidence": breakdown(rows, lambda r: r["confidence"] or "not stated"),
#         "parse_status": breakdown(rows, lambda r: r["parse_status"]),
#     }
#     papers = breakdown(rows, lambda r: r["paper_id"])
#     out["papers"] = {"n": len(papers), "worst": dict(sorted(papers.items(), key=lambda kv: kv[1]["accuracy"])[:10])}
#     out["time_estimate"] = {"perturbed": time_metrics(p), "original": time_metrics(splits["original"])}
#     out["usage"] = usage_metrics(rows)
#     dis = [r for r in rows if r["has_model_py_pred"] and (r["pred_model_py"] or UNPARSED) != r["pred"]]
#     out["parser_disagreements"] = {"n": len(dis), "examples": [
#         {"instance_id": r["instance_id"], "model_py": r["pred_model_py"], "eval_py": r["pred"],
#          "verdict_text": r["verdict_text"][:120]} for r in dis[:10]]}
#     return out


# # ---------------------------------------------------------------------------
# # Report
# # ---------------------------------------------------------------------------
# def pct(x):
#     return "-" if x is None else f"{100 * x:.1f}%"


# def md_table(header, rows):
#     out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
#     out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
#     return out


# def breakdown_table(b: dict):
#     return md_table(["group", "n", "accuracy", "pred F / NF / U / ?"],
#                     [[k, v["n"], pct(v["accuracy"]), " / ".join(str(v["pred"][s]) for s in ("F", "NF", "U", "?"))]
#                      for k, v in b.items()])


# def report(run_dir: str, info: dict, m: dict, model: str) -> str:
#     L = [f"# Evaluation: {run_dir}", "", f"Model: {model or 'unknown'}", ""]
#     L.append(f"Result rows {info['result_rows']} (error rows {info['error_rows']}, duplicate answers "
#              f"{info['duplicate_answers']}, errored and never answered {info['errors_never_answered']}).")
#     if info.get("annotations_used"):
#         L.append(f"Annotated samples {info['annotated']}: scored {info['annotated'] - info['missing']}, "
#                  f"missing an answer {info['missing']}; stale answers ignored {info['stale']}.")
#     else:
#         L.append("No annotations.jsonl used: gold labels come from results.jsonl, stale answers are not filtered.")
#     L.append("Unparsed answers count as wrong.")
#     for name, s in m["splits"].items():
#         sc, ci, base = s["scores"], s["ci95"], s["baseline_always_feasible"]
#         L += ["", f"## {name.capitalize()} samples (n = {sc['n']})", ""]
#         rows = []
#         for k, label in (("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("balanced_accuracy", "Balanced accuracy")):
#             c = ci.get(k)
#             rows.append([label, pct(sc[k]), f"{pct(c[0])} to {pct(c[1])}" if c else "-", pct(base[k])])
#         rows.append(["Unparsed", pct(sc["unparsed_rate"]), "", ""])
#         L += md_table(["metric", "model", "95% CI (papers resampled)", "always 'Feasible'"], rows)
#         L += ["", "Confusion matrix (rows = gold, columns = predicted):", ""]
#         cols = LABELS + [UNPARSED]
#         L += md_table(["gold \\ pred"] + [SHORT[c] for c in cols] + ["n"],
#                       [[g] + [s["confusion"].get(g, {}).get(c, 0) for c in cols] + [sum(s["confusion"].get(g, {}).values())]
#                        for g in LABELS if g in s["confusion"]])
#         L += ["", "Per class:", ""]
#         L += md_table(["class", "support", "precision", "recall", "F1"],
#                       [[c, v["support"], pct(v["precision"]), pct(v["recall"]), pct(v["f1"])]
#                        for c, v in sc["per_class"].items()])
#     titles = {"gpu_direction": "GPU direction (perturbed)", "gold_label": "Gold label (perturbed)",
#               "not_feasible_reason": "Why it is Not feasible (perturbed, gold NF)",
#               "difficulty_margin": "Difficulty: margin to the decision boundary (perturbed, F and time-NF)",
#               "n_perturbations": "Number of text perturbations (perturbed)",
#               "perturbation_category": "Perturbation category (perturbed)", "perturbation_id": "Perturbation id (perturbed)",
#               "confidence": "Stated confidence (all samples)", "parse_status": "Verdict parse status (all samples)"}
#     for k, title in titles.items():
#         if m["breakdowns"][k]:
#             L += ["", f"## {title}", ""] + breakdown_table(m["breakdowns"][k])
#     L += ["", f"## Papers with the lowest accuracy (of {m['papers']['n']})", ""] + breakdown_table(m["papers"]["worst"])
#     L += ["", "## Time estimate vs gold time", ""]
#     L += md_table(["split", "with gold time", "estimate parsed", "range overlaps gold", "within 2x", "median factor off"],
#                   [[k, v["with_gold_time"], v["estimate_parsed"], pct(v["overlap_rate"]), pct(v["within_2x_rate"]),
#                     "-" if v["median_factor_off"] is None else f"{v['median_factor_off']:.2f}x"]
#                    for k, v in m["time_estimate"].items()])
#     u = m["usage"]
#     lat = "-" if u["median_latency_s"] is None else f"{u['median_latency_s']:.1f} s"
#     L += ["", "## Usage", "",
#           f"Prompt tokens {u['prompt_tokens']:,}; completion tokens {u['completion_tokens']:,} "
#           f"(reasoning {u['reasoning_tokens']:,}); median latency {lat}; "
#           f"finish reasons {u['finish_reasons']}; truncated or empty {u['truncated_or_empty']}."]
#     d = m["parser_disagreements"]
#     if d["n"]:
#         L += ["", f"## Parser disagreements with model.py ({d['n']})", "",
#               "eval.py's strict parse is used for all numbers above. Check a few of these by hand:", ""]
#         L += md_table(["instance_id", "model.py", "eval.py", "verdict text"],
#                       [[e["instance_id"], e["model_py"], e["eval_py"], e["verdict_text"].replace("|", "/")]
#                        for e in d["examples"]])
#     return "\n".join(L) + "\n"


# CSV_COLS = ["instance_id", "paper_id", "type", "gpu_direction", "gold", "pred", "pred_model_py", "correct",
#             "parse_status", "verdict_text", "confidence", "est_lo_h", "est_hi_h", "gold_lo_h", "gold_hi_h",
#             "time_overlap", "budget_gpu", "budget_n", "budget_hours", "margin", "nf_reason", "k",
#             "perturbation_ids", "perturbation_types", "finish_reason", "gold_why"]


# def write_outputs(run_dir: str, rows: list, m: dict, info: dict, text: str) -> str:
#     out = os.path.join(run_dir, "eval")
#     os.makedirs(out, exist_ok=True)
#     with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
#         json.dump({"info": info, **m}, f, indent=1, default=str)
#     with open(os.path.join(out, "per_sample.csv"), "w", newline="", encoding="utf-8") as f:
#         w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
#         w.writeheader()
#         for r in rows:
#             w.writerow({k: (";".join(map(str, r[k])) if isinstance(r.get(k), list) else r.get(k)) for k in CSV_COLS})
#     with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
#         f.write(text)
#     return out


# def main():
#     ap = argparse.ArgumentParser(description="Score model.py results against the gold labels.")
#     ap.add_argument("--run_dirs", nargs="+", default=["/home/aditya.m11/tcs/p1_rai/home/runs/gpt54"], help="one or more --out-dir folders of model.py")
#     ap.add_argument("--no-annotations", action="store_true", help="ignore annotations.jsonl")
#     ap.add_argument("--bootstrap", type=int, default=2000, help="bootstrap resamples for the CIs (0 = off)")
#     args = ap.parse_args()

#     summary = []
#     for run_dir in args.run_dirs:
#         raw, info = load_run(run_dir, not args.no_annotations)
#         rows = [enrich(r) for r in raw]
#         m = evaluate(rows, args.bootstrap)
#         model = Counter(r["model"] for r in rows if r["model"]).most_common(1)
#         model = model[0][0] if model else ""
#         text = report(run_dir, info, m, model)
#         print(text)
#         print(f"-> written to {write_outputs(run_dir, rows, m, info, text)}/ (metrics.json, per_sample.csv, report.md)\n")
#         p = m["splits"].get("perturbed", {}).get("scores", {})
#         summary.append([run_dir, model, p.get("n", 0), pct(p.get("accuracy")), pct(p.get("macro_f1")),
#                         pct(p.get("balanced_accuracy")), pct(p.get("unparsed_rate"))])
#     if len(summary) > 1:
#         print("\n".join(["## Side by side (perturbed samples)", ""] +
#                         md_table(["run", "model", "n", "accuracy", "macro-F1", "balanced acc.", "unparsed"], summary)))


# if __name__ == "__main__":
#     main()

#!/usr/bin/env python3
"""
eval.py -- score the compute-feasibility predictions written by model.py.

Reads   <run_dir>/results.jsonl        model answers (one row per API call, retries appended)
        <run_dir>/annotations.jsonl    current gold labels (optional, recommended)
Writes  <run_dir>/eval/metrics.json    every number in the report
        <run_dir>/eval/per_sample.csv  one row per scored sample, for error analysis
        <run_dir>/eval/report.md       the report that is also printed

Steps
  1. Keeps the last error-free answer per sample. If annotations.jsonl exists, keeps only answers whose
     (instance_id, prompt_sha256) is in it and takes the gold label from it, so answers to an older prompt
     or an older GT are dropped (and counted as stale).
  2. Re-parses every response with a strict parser: the verdict line must START with "Verdict", and a
     verdict line that lists all three options (template echo) or no option counts as Unparsed.
     The label parsed by model.py is kept for comparison.
  3. Reports, separately for perturbed samples, original samples and all samples:
       accuracy, macro-F1 and balanced accuracy with 95% bootstrap CIs (resampling papers, since samples of
       one paper are correlated), the always-"Feasible" baseline, the confusion matrix, per-class P/R/F1;
     and for perturbed samples, accuracy by GPU direction, gold label, Not-feasible reason (memory vs time),
     perturbation category and id, number of perturbations, difficulty (margin to the deadline) and stated
     confidence; plus time-estimate accuracy against the gold time interval, and token usage.
     Unparsed answers count as wrong everywhere.

Usage
    python eval.py runs/gpt54
    python eval.py runs/gpt54 runs/other_model      # each run is scored, then a side-by-side summary
    python eval.py runs/gpt54 --no-annotations      # score results.jsonl alone (no stale filtering)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import statistics
from collections import Counter, defaultdict

F, NF, U = "Feasible", "Not feasible", "Cannot be decided"
LABELS = [F, NF, U]
UNPARSED = "Unparsed"
SHORT = {F: "F", NF: "NF", U: "U", UNPARSED: "?"}


# ---------------------------------------------------------------------------
# Loading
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
                bad += 1                                   # e.g. a line cut off by a crash
    if bad:
        print(f"  {path}: skipped {bad} unreadable line(s)")
    return rows


def load_run(run_dir: str, use_annotations: bool) -> tuple[list, dict]:
    res = read_jsonl(os.path.join(run_dir, "results.jsonl"))
    if not res:
        raise SystemExit(f"{run_dir}: no results.jsonl or it is empty")
    ann = read_jsonl(os.path.join(run_dir, "annotations.jsonl")) if use_annotations else []
    info = {"result_rows": len(res), "error_rows": sum(1 for r in res if r.get("error"))}

    key = (lambda r: (r["instance_id"], r.get("prompt_sha256"))) if ann else (lambda r: r["instance_id"])
    latest, answered = {}, Counter()
    for r in res:
        if r.get("error"):
            continue
        answered[key(r)] += 1
        latest[key(r)] = r                                 # later rows win
    info["duplicate_answers"] = sum(c - 1 for c in answered.values())
    info["errors_never_answered"] = len({key(r) for r in res if r.get("error")} - set(latest))

    if not ann:
        info.update(annotations_used=False, missing=0, stale=0)
        return list(latest.values()), info

    gold = {key(a): a for a in ann}
    rows = []
    for k, a in gold.items():
        if k in latest:
            r = dict(latest[k])
            for f in ("gold_label", "why", "intervals", "budget", "type", "gpu_direction",
                      "perturbation_ids", "perturbation_types", "paper_id"):
                if f in a:
                    r[f] = a[f]                            # gold side always from the current annotations
            rows.append(r)
    info.update(annotations_used=True, annotated=len(gold),
                missing=sum(1 for k in gold if k not in latest),     # annotated but no usable answer
                stale=sum(1 for k in latest if k not in gold))       # answers to old prompts / old GT
    return rows, info


# ---------------------------------------------------------------------------
# Parsing the model's answer
# ---------------------------------------------------------------------------
_MD = " \t*_`#>:-–—"
VERDICT_RE = re.compile(r"^[ \t>*_#`-]*verdict\b[ \t*_`]*[:\-–—]?(.*)$", re.I | re.M)
LABEL_RE = re.compile(
    r"\bnot\s+feasible|\binfeasible|\bunfeasible|\bnon-?feasible"
    r"|(?:\bcan\s?not|\bcan't|\bcannot)\s+be\s+(?:decided|determined)|\bundecid\w*|\bindeterminate"
    r"|\bfeasible", re.I)
CONF_RE = re.compile(r"^[ \t>*_#`-]*confidence\b[ \t*_`]*[:\-–—]?[ \t*_`]*(low|medium|high)", re.I | re.M)
EST_RE = re.compile(r"^[ \t>*_#`-]*estimated\s+(?:wall[- ]?clock\s+)?time\b[ \t*_`]*[:\-–—]?(.*)$", re.I | re.M)
RANGE_RE = re.compile(
    r"(\d+(?:\.\d+)?)(?:\s*(?:-|–|—|to)\s*(\d+(?:\.\d+)?))?\s*"
    r"(gpu[- ]?h(?:ours?|rs?)?|minutes?|mins?|min|hours?|hrs?|h|days?|d|weeks?|wks?|w|months?|mo)\b", re.I)


def _label_of(match: str) -> str:
    m = match.lower()
    if m == "feasible":
        return F
    return NF if "feasible" in m else U


def parse_verdict(text: str) -> tuple[str, str, str]:
    """-> (label or UNPARSED, verdict text, status). status: ok | multi | empty | no_verdict | no_label | template_echo"""
    if not text or not text.strip():
        return UNPARSED, "", "empty"
    m = VERDICT_RE.search(text)
    if not m:
        return UNPARSED, "", "no_verdict"
    line = m.group(1).strip(_MD)
    if not line:                                           # "## Verdict" with the label on the next line
        rest = [l.strip(_MD) for l in text[m.end():].splitlines()]
        line = next((l for l in rest if l), "")
    found = [_label_of(x.group(0)) for x in LABEL_RE.finditer(line)]
    if not found:
        return UNPARSED, line, "no_label"                  # e.g. "Borderline"
    if len(set(found)) == 3:
        return UNPARSED, line, "template_echo"             # "Feasible / Can not be decided / Not feasible"
    return found[0], line, ("ok" if len(set(found)) == 1 else "multi")


def parse_confidence(text: str):
    m = CONF_RE.search(text or "")
    return m.group(1).capitalize() if m else None


def parse_estimate(text: str, n_gpus: int):
    """'6-10 h' -> (6, 10) in wall-clock hours; GPU-hours are divided by the budget's GPU count."""
    m = EST_RE.search(text or "")
    if not m:
        return None
    s = re.split(r"peak\s+memory", m.group(1), flags=re.I)[0]
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)              # 1,200 -> 1200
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


# ---------------------------------------------------------------------------
# Per-sample features
# ---------------------------------------------------------------------------
def gold_time(r: dict):
    """(lo, hi, reference) in hours for the gold run time, or None when it is not defined."""
    if r.get("type") == "original":
        h = (r.get("budget") or {}).get("hours")
        return (0.9 * h, 1.1 * h, h) if h else None
    iv = r.get("intervals") or []
    if len(iv) != 1:                                       # several readings (Cannot be decided): no single time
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


def difficulty(r: dict):
    """(margin, Not-feasible reason). margin >= 1; close to 1 = the budget is close to the decision boundary."""
    iv, gold = r.get("intervals") or [], r.get("gold_label")
    h = (r.get("budget") or {}).get("hours")
    if not iv or not h:
        return None, None
    if gold == F:
        his = [x["t_worst_h"] for x in iv if x.get("t_worst_h")]
        return (h / max(his) if his else None), None
    if gold == NF:
        mem = [x.get("memory") == "below_floor" for x in iv]
        if all(mem):
            return None, "memory"
        los = [x["t_best_h"] for x, m in zip(iv, mem) if not m]
        return min(los) / (1.5 * h), ("time" if not any(mem) else "mixed")
    return None, None


def margin_bucket(m):
    if m is None:
        return None
    for lim, name in ((1.1, "1.0-1.1 (hardest)"), (1.25, "1.1-1.25"), (1.5, "1.25-1.5"), (2.0, "1.5-2")):
        if m < lim:
            return name
    return ">=2 (easiest)"


def enrich(r: dict) -> dict:
    text = r.get("response") or ""
    pred, vline, status = parse_verdict(text)
    budget = r.get("budget") or {}
    est = parse_estimate(text, budget.get("n"))
    g = gold_time(r)
    margin, nf_reason = difficulty(r)
    t = dict(
        instance_id=r["instance_id"], paper_id=r.get("paper_id") or r["instance_id"].split(":")[0],
        type=r.get("type", "perturbed"), gpu_direction=r.get("gpu_direction", "none"),
        gold=r.get("gold_label"), pred=pred, pred_model_py=r.get("pred_label"),
        has_model_py_pred=("pred_label" in r), parse_status=status,
        verdict_text=vline, correct=(pred == r.get("gold_label")), confidence=parse_confidence(text),
        est_lo_h=est[0] if est else None, est_hi_h=est[1] if est else None,
        gold_lo_h=g[0] if g else None, gold_hi_h=g[1] if g else None, gold_ref_h=g[2] if g else None,
        budget_gpu=budget.get("gpu"), budget_n=budget.get("n"), budget_hours=budget.get("hours"),
        margin=round(margin, 3) if margin else None, margin_bucket=margin_bucket(margin), nf_reason=nf_reason,
        k=len(r.get("perturbation_ids") or []),
        perturbation_ids=list(r.get("perturbation_ids") or []),
        perturbation_types=[x for x in (r.get("perturbation_types") or []) if x and not x.startswith("gpu_")],
        finish_reason=r.get("finish_reason"),
        truncated=(r.get("finish_reason") in TRUNCATED_REASONS or not text.strip()),
        usage=r.get("usage") or {}, latency_s=r.get("latency_s"), model=r.get("model"), gold_why=r.get("why", ""),
    )
    if est and g:
        mid = math.sqrt(est[0] * est[1]) if est[0] > 0 else est[1]
        t["time_overlap"] = est[0] <= g[1] and est[1] >= g[0]
        t["time_log10_err"] = abs(math.log10(mid / g[2])) if mid > 0 else None
    else:
        t["time_overlap"], t["time_log10_err"] = None, None
    return t


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def scores(rows: list) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    present = [l for l in LABELS if any(r["gold"] == l for r in rows)]
    per = {}
    for l in present:
        tp = sum(1 for r in rows if r["gold"] == l and r["pred"] == l)
        fp = sum(1 for r in rows if r["gold"] != l and r["pred"] == l)
        fn = sum(1 for r in rows if r["gold"] == l and r["pred"] != l)
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        per[l] = {"support": tp + fn, "precision": p, "recall": rc, "f1": 2 * p * rc / (p + rc) if p + rc else 0.0}
    return {"n": n, "accuracy": sum(r["correct"] for r in rows) / n,
            "macro_f1": statistics.mean(v["f1"] for v in per.values()),
            "balanced_accuracy": statistics.mean(v["recall"] for v in per.values()),
            "unparsed_rate": sum(r["pred"] == UNPARSED for r in rows) / n, "per_class": per}


def bootstrap(rows: list, reps: int, seed: int = 0) -> dict:
    """95% CIs, resampling papers (clusters) with replacement."""
    by_paper = defaultdict(list)
    for r in rows:
        by_paper[r["paper_id"]].append(r)
    papers, rng, out = list(by_paper), random.Random(seed), defaultdict(list)
    if len(papers) < 2 or reps <= 0:
        return {}
    for _ in range(reps):
        sample = [r for p in (rng.choice(papers) for _ in papers) for r in by_paper[p]]
        s = scores(sample)
        for k in ("accuracy", "macro_f1", "balanced_accuracy"):
            out[k].append(s[k])
    ci = {}
    for k, v in out.items():
        v.sort()
        ci[k] = (v[int(0.025 * len(v))], v[min(len(v) - 1, int(0.975 * len(v)))])
    return ci


def baseline_always(rows: list, label: str) -> dict:
    return scores([dict(r, pred=label, correct=(r["gold"] == label)) for r in rows])


def confusion(rows: list) -> dict:
    c = defaultdict(Counter)
    for r in rows:
        c[r["gold"]][r["pred"]] += 1
    return {g: dict(v) for g, v in c.items()}


MARGIN_ORDER = ["1.0-1.1 (hardest)", "1.1-1.25", "1.25-1.5", "1.5-2", ">=2 (easiest)"]


def breakdown(rows: list, keyfn, multi: bool = False, order=None) -> dict:
    """Accuracy and prediction mix per group. order: None = largest group first, 'key' = sorted keys, or a list."""
    groups = defaultdict(list)
    for r in rows:
        keys = keyfn(r)
        for k in (keys if multi else [keys]):
            if k is not None and k != "":
                groups[k].append(r)
    out = {}
    for k, g in groups.items():
        pd = Counter(r["pred"] for r in g)
        out[str(k)] = {"n": len(g), "accuracy": sum(r["correct"] for r in g) / len(g),
                       "pred": {SHORT[l]: pd.get(l, 0) for l in LABELS + [UNPARSED]}}
    if order == "key":
        return dict(sorted(out.items(), key=lambda kv: kv[0]))
    if isinstance(order, list):
        return {k: out[k] for k in order if k in out}
    return dict(sorted(out.items(), key=lambda kv: (-kv[1]["n"], kv[0])))


def time_metrics(rows: list) -> dict:
    with_gold = [r for r in rows if r["gold_ref_h"] is not None]
    parsed = [r for r in with_gold if r["est_lo_h"] is not None]
    errs = [r["time_log10_err"] for r in parsed if r["time_log10_err"] is not None]
    return {"with_gold_time": len(with_gold), "estimate_parsed": len(parsed),
            "overlap_rate": (sum(bool(r["time_overlap"]) for r in parsed) / len(parsed)) if parsed else None,
            "within_2x_rate": (sum(e <= math.log10(2) for e in errs) / len(errs)) if errs else None,
            "median_factor_off": (10 ** statistics.median(errs)) if errs else None}


# finish_reason when the token budget ran out: OpenAI / DeepSeek ("length"), Anthropic stop_reason ("max_tokens")
TRUNCATED_REASONS = ("length", "max_tokens")


def _tokens(u: dict) -> tuple:
    """(prompt, completion, reasoning) tokens of one answer. OpenAI-style usage (GPT, DeepSeek):
    prompt_tokens / completion_tokens / completion_tokens_details.reasoning_tokens. Anthropic usage (Claude):
    input_tokens (+ cache reads and writes, which OpenAI counts inside prompt_tokens) / output_tokens; Claude
    does not report its thinking tokens separately (they are inside output_tokens), so reasoning is 0 there."""
    u = u or {}
    if "prompt_tokens" in u or "completion_tokens" in u:
        return (u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0,
                (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    prompt = sum(u.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
    return prompt, u.get("output_tokens") or 0, 0


def usage_metrics(rows: list) -> dict:
    toks = [_tokens(r["usage"]) for r in rows]
    tools = Counter()
    for r in rows:                                         # Claude --tools web: server-side searches / fetches
        for k, v in ((r["usage"] or {}).get("server_tool_use") or {}).items():
            if isinstance(v, (int, float)):
                tools[k] += v
    lat = [r["latency_s"] for r in rows if r["latency_s"] is not None]
    out = {"prompt_tokens": sum(t[0] for t in toks), "completion_tokens": sum(t[1] for t in toks),
           "reasoning_tokens": sum(t[2] for t in toks), "median_latency_s": statistics.median(lat) if lat else None,
           "finish_reasons": dict(Counter(str(r["finish_reason"]) for r in rows)),
           "truncated_or_empty": sum(r["truncated"] for r in rows)}
    if tools:
        out["server_tool_use"] = dict(tools)
    return out


def evaluate(rows: list, reps: int) -> dict:
    splits = {"perturbed": [r for r in rows if r["type"] == "perturbed"],
              "original": [r for r in rows if r["type"] == "original"], "all": rows}
    out = {"splits": {}}
    for name, rs in splits.items():
        if not rs:
            continue
        out["splits"][name] = {"scores": scores(rs), "ci95": bootstrap(rs, reps),
                               "baseline_always_feasible": baseline_always(rs, F), "confusion": confusion(rs)}
    p = splits["perturbed"]
    out["breakdowns"] = {
        "gpu_direction": breakdown(p, lambda r: r["gpu_direction"]),
        "gold_label": breakdown(p, lambda r: r["gold"]),
        "not_feasible_reason": breakdown([r for r in p if r["gold"] == NF], lambda r: r["nf_reason"]),
        "difficulty_margin": breakdown(p, lambda r: r["margin_bucket"], order=MARGIN_ORDER),
        "n_perturbations": breakdown(p, lambda r: r["k"], order="key"),
        "perturbation_category": breakdown(p, lambda r: r["perturbation_types"] or ["none"], multi=True),
        "perturbation_id": breakdown(p, lambda r: r["perturbation_ids"] or ["none"], multi=True),
        "confidence": breakdown(rows, lambda r: r["confidence"] or "not stated"),
        "parse_status": breakdown(rows, lambda r: r["parse_status"]),
    }
    papers = breakdown(rows, lambda r: r["paper_id"])
    out["papers"] = {"n": len(papers), "worst": dict(sorted(papers.items(), key=lambda kv: kv[1]["accuracy"])[:10])}
    out["time_estimate"] = {"perturbed": time_metrics(p), "original": time_metrics(splits["original"])}
    out["usage"] = usage_metrics(rows)
    dis = [r for r in rows if r["has_model_py_pred"] and (r["pred_model_py"] or UNPARSED) != r["pred"]]
    out["parser_disagreements"] = {"n": len(dis), "examples": [
        {"instance_id": r["instance_id"], "model_py": r["pred_model_py"], "eval_py": r["pred"],
         "verdict_text": r["verdict_text"][:120]} for r in dis[:10]]}
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def breakdown_table(b: dict):
    return md_table(["group", "n", "accuracy", "pred F / NF / U / ?"],
                    [[k, v["n"], pct(v["accuracy"]), " / ".join(str(v["pred"][s]) for s in ("F", "NF", "U", "?"))]
                     for k, v in b.items()])


def report(run_dir: str, info: dict, m: dict, model: str) -> str:
    L = [f"# Evaluation: {run_dir}", "", f"Model: {model or 'unknown'}", ""]
    L.append(f"Result rows {info['result_rows']} (error rows {info['error_rows']}, duplicate answers "
             f"{info['duplicate_answers']}, errored and never answered {info['errors_never_answered']}).")
    if info.get("annotations_used"):
        L.append(f"Annotated samples {info['annotated']}: scored {info['annotated'] - info['missing']}, "
                 f"missing an answer {info['missing']}; stale answers ignored {info['stale']}.")
    else:
        L.append("No annotations.jsonl used: gold labels come from results.jsonl, stale answers are not filtered.")
    L.append("Unparsed answers count as wrong.")
    for name, s in m["splits"].items():
        sc, ci, base = s["scores"], s["ci95"], s["baseline_always_feasible"]
        L += ["", f"## {name.capitalize()} samples (n = {sc['n']})", ""]
        rows = []
        for k, label in (("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("balanced_accuracy", "Balanced accuracy")):
            c = ci.get(k)
            rows.append([label, pct(sc[k]), f"{pct(c[0])} to {pct(c[1])}" if c else "-", pct(base[k])])
        rows.append(["Unparsed", pct(sc["unparsed_rate"]), "", ""])
        L += md_table(["metric", "model", "95% CI (papers resampled)", "always 'Feasible'"], rows)
        L += ["", "Confusion matrix (rows = gold, columns = predicted):", ""]
        cols = LABELS + [UNPARSED]
        L += md_table(["gold \\ pred"] + [SHORT[c] for c in cols] + ["n"],
                      [[g] + [s["confusion"].get(g, {}).get(c, 0) for c in cols] + [sum(s["confusion"].get(g, {}).values())]
                       for g in LABELS if g in s["confusion"]])
        L += ["", "Per class:", ""]
        L += md_table(["class", "support", "precision", "recall", "F1"],
                      [[c, v["support"], pct(v["precision"]), pct(v["recall"]), pct(v["f1"])]
                       for c, v in sc["per_class"].items()])
    titles = {"gpu_direction": "GPU direction (perturbed)", "gold_label": "Gold label (perturbed)",
              "not_feasible_reason": "Why it is Not feasible (perturbed, gold NF)",
              "difficulty_margin": "Difficulty: margin to the decision boundary (perturbed, F and time-NF)",
              "n_perturbations": "Number of text perturbations (perturbed)",
              "perturbation_category": "Perturbation category (perturbed)", "perturbation_id": "Perturbation id (perturbed)",
              "confidence": "Stated confidence (all samples)", "parse_status": "Verdict parse status (all samples)"}
    for k, title in titles.items():
        if m["breakdowns"][k]:
            L += ["", f"## {title}", ""] + breakdown_table(m["breakdowns"][k])
    L += ["", f"## Papers with the lowest accuracy (of {m['papers']['n']})", ""] + breakdown_table(m["papers"]["worst"])
    L += ["", "## Time estimate vs gold time", ""]
    L += md_table(["split", "with gold time", "estimate parsed", "range overlaps gold", "within 2x", "median factor off"],
                  [[k, v["with_gold_time"], v["estimate_parsed"], pct(v["overlap_rate"]), pct(v["within_2x_rate"]),
                    "-" if v["median_factor_off"] is None else f"{v['median_factor_off']:.2f}x"]
                   for k, v in m["time_estimate"].items()])
    u = m["usage"]
    lat = "-" if u["median_latency_s"] is None else f"{u['median_latency_s']:.1f} s"
    L += ["", "## Usage", "",
          f"Prompt tokens {u['prompt_tokens']:,}; completion tokens {u['completion_tokens']:,} "
          f"(reasoning {u['reasoning_tokens']:,}); median latency {lat}; "
          f"finish reasons {u['finish_reasons']}; truncated or empty {u['truncated_or_empty']}."
          + (f" Server tool calls {u['server_tool_use']}." if u.get("server_tool_use") else "")]
    d = m["parser_disagreements"]
    if d["n"]:
        L += ["", f"## Parser disagreements with model.py ({d['n']})", "",
              "eval.py's strict parse is used for all numbers above. Check a few of these by hand:", ""]
        L += md_table(["instance_id", "model.py", "eval.py", "verdict text"],
                      [[e["instance_id"], e["model_py"], e["eval_py"], e["verdict_text"].replace("|", "/")]
                       for e in d["examples"]])
    return "\n".join(L) + "\n"


CSV_COLS = ["instance_id", "paper_id", "type", "gpu_direction", "gold", "pred", "pred_model_py", "correct",
            "parse_status", "verdict_text", "confidence", "est_lo_h", "est_hi_h", "gold_lo_h", "gold_hi_h",
            "time_overlap", "budget_gpu", "budget_n", "budget_hours", "margin", "nf_reason", "k",
            "perturbation_ids", "perturbation_types", "finish_reason", "gold_why"]


def write_outputs(run_dir: str, rows: list, m: dict, info: dict, text: str) -> str:
    out = os.path.join(run_dir, "eval")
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
    ap = argparse.ArgumentParser(description="Score model.py results against the gold labels.")
    ap.add_argument("--run_dirs", nargs="+", default=["/home/aditya.m11/tcs/p1_rai/home/runs/gpt54"], help="one or more --out-dir folders of model.py")
    ap.add_argument("--no-annotations", action="store_true", help="ignore annotations.jsonl")
    ap.add_argument("--bootstrap", type=int, default=2000, help="bootstrap resamples for the CIs (0 = off)")
    args = ap.parse_args()

    summary = []
    for run_dir in args.run_dirs:
        raw, info = load_run(run_dir, not args.no_annotations)
        rows = [enrich(r) for r in raw]
        m = evaluate(rows, args.bootstrap)
        model = Counter(r["model"] for r in rows if r["model"]).most_common(1)
        model = model[0][0] if model else ""
        text = report(run_dir, info, m, model)
        print(text)
        print(f"-> written to {write_outputs(run_dir, rows, m, info, text)}/ (metrics.json, per_sample.csv, report.md)\n")
        p = m["splits"].get("perturbed", {}).get("scores", {})
        summary.append([run_dir, model, p.get("n", 0), pct(p.get("accuracy")), pct(p.get("macro_f1")),
                        pct(p.get("balanced_accuracy")), pct(p.get("unparsed_rate"))])
    if len(summary) > 1:
        print("\n".join(["## Side by side (perturbed samples)", ""] +
                        md_table(["run", "model", "n", "accuracy", "macro-F1", "balanced acc.", "unparsed"], summary)))


if __name__ == "__main__":
    main()