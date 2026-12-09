"""
oracle_model.py -- ORACLE LLM baselines for the compute-feasibility benchmark (two kinds, --oracle).

  anchor   (default) the model gets the methodology (perturbed text, as in the full run) together with the
           AUTHORS' REPORTED COMPUTE for their original pipeline (compute.json: GPU type, GPU count, training time,
           i.e. what [REDACTED] hides) and the list of changes this sample made to that pipeline (perturbation
           notes: "epochs 50 -> 25", "repeated with 5 seeds", "stated inconsistently: 1 vs 10 runs", ...). It only has
           to SCALE the reference to the budget GPU / count and the changes, and decide. Compared with the full run
           this measures what knowing the reference compute is worth (extraction + absolute estimation), and leaves
           scaling and decision errors.
  workload the gold WORKLOAD card instead (gold_workload.py: knobs.json + perturbations), no reported compute.

workload mode in detail: the model gets the GOLD workload of every sample (gold_workload.py: knobs.json of the paper + the sample's
perturbations: model / size, schedule, batch, data, sequence length / resolution, number of runs, fine-tuning method,
precision, parallelism, extra pre-training stage) and is asked ONLY for the time / memory estimate and the verdict.
With the full benchmark run (model.py) on the SAME samples this separates
    extraction errors       full run wrong, oracle run right
    estimation errors       oracle run wrong, its own time / memory estimate on the wrong side of the gold interval
    decision errors         oracle run wrong, verdict inconsistent with its own estimate   (decompose.py)

Samples are NEVER rebuilt: they come from an existing annotations.jsonl (same instance_ids, gold labels, budgets,
perturbed texts as every other model). Only the prompt changes.

Context (--context)
    card+tex   (default) workload card + the perturbed methodology; the card is authoritative. knobs.json does not
               hold every quantity of every paper (36 / 335 samples have parameter count, training length and
               batch / dataset size all in the card), so the text supplies the rest (architecture, task, ...).
    card       workload card only: the strict oracle. Use with --only-complete (samples whose card holds every
               quantity the time estimate needs), otherwise missing information is mixed into estimation error.
Prompt style (--prompt-style): closed (internal knowledge only, default) | agentic (tools allowed, source paper
forbidden) -- compare with the full run that used the same style.

Outputs (in --out-dir; same schema as model.py, so eval.py works unchanged)
    annotations.jsonl   the source samples with the oracle prompt, prompt_sha256 and "oracle" (workload, card,
                        coverage); gold fields unchanged
    results.jsonl       + model answer, parsed verdict / time / memory; flat fields oracle_context,
                        oracle_complete, oracle_missing for grouping
    run_manifest.json   settings, hashes of the source annotations, the output annotations and the knobs files

Usage
    python oracle_model.py --annotations runs/gpt56-sol/annotations.jsonl --out-dir runs/gpt56-sol-oracle-anchor
                                                                          # anchor oracle (reported compute given)
    python oracle_model.py --annotations runs/gpt56-sol/annotations.jsonl --oracle workload --out-dir runs/gpt56-sol-oracle --dry-run
    python oracle_model.py --annotations runs/gpt56-sol/annotations.jsonl --out-dir runs/gpt56-sol-oracle --limit 1
    python oracle_model.py --annotations runs/gpt56-sol/annotations.jsonl --out-dir runs/gpt56-sol-oracle
    python oracle_model.py ... --context card --only-complete --out-dir runs/gpt56-sol-oracle-card
    python eval.py runs/gpt56-sol-oracle
    python decompose.py --full runs/gpt56-sol --oracle runs/gpt56-sol-oracle
Re-running resumes exactly like model.py (same result key: instance_id, prompt, model, reasoning effort).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gold_workload as G                                              # noqa: E402
import model as M                                                      # noqa: E402  (API call, parsing, resume)
import perturb as P                                                    # noqa: E402

API_KEY = os.environ.get("GPT_API_KEY", os.environ.get("AZURE_API_KEY", "2aW3MZPXYYv7mdTraWF9wPaSOBEFLq8MkXbfQP3Oy0fVgd9sTO2fJQQJ99BIACHYHv6XJ3w3AAABACOGOMIM"))
BASE_URL = os.environ.get("AZURE_API_BASE", os.environ.get("GPT_BASE_URL", "https://ctonpeuaclopenai.openai.azure.com/"))
API_VERSION = os.environ.get("AZURE_API_VERSION", "2025-03-01-preview")

# insert after refernece in the prompt -- Original compute + explicit changes
# CHANGES FROM THE AUTHORS' PIPELINE
# The methodology below is the authors' pipeline with the following changes; everything else is exactly what the authors ran (the reference above):
# {changes}


# ---------------------------------------------------------------------------
# Prompts. Verdict definitions and the OUTPUT FORMAT are those of model.py, so parse_response / eval.py apply.
# ---------------------------------------------------------------------------
HEAD = {
    "closed": ("Use only your internal knowledge and reasoning. Do not search the web, browse, call tools, or use "
               "external resources. If you lack a fact you need (e.g., a hardware spec or a model's size), say so and "
               "state the value you are assuming."),
    "agentic": ("You have tools (web search, browsing, code execution if available). Use them to ground your estimate "
                "in real, independent evidence (hardware specs, benchmarks, framework docs, other publications that "
                "train the same public model or dataset). Never identify, search for or open the paper this pipeline "
                "comes from, its code, or any page reporting this specific method's compute; if you encounter it, "
                "move on and report it under 'Contamination'. Search by public component names only."),
}

TEMPLATE = """{head}

TASK
Decide whether the pipeline below can be run to completion on: {budget}.

The training workload has ALREADY BEEN EXTRACTED and verified for you: the GOLD WORKLOAD below is authoritative.{ctx_rule} Do not re-derive these quantities; your job is only to estimate the wall-clock time and the peak memory per GPU of this workload on the given hardware, and to give the verdict.
Judge the pipeline exactly as described: no changes to model, data, precision, parallelism or schedule, and no memory- or compute-saving techniques that are not stated (e.g., gradient checkpointing, CPU offloading, quantization, fewer runs or seeds).
The compute the authors actually used (GPU type, GPU count, training time) is not given. That is expected and is never a reason to answer "Cannot be decided". A fact you do not remember (e.g., a GPU's throughput or a public model's size) is not a reason either: state an assumption.

VERDICTS (choose exactly one)
- Feasible: the pipeline fits in the GPUs' memory AND finishes within the wall-clock limit.
- Not feasible: it does not fit in the GPUs' memory, OR it cannot finish within the wall-clock limit.
- Cannot be decided: ONLY if the workload marks a quantity as STATED INCONSISTENTLY or NOT STATED (and it cannot be inferred from general knowledge), AND the verdict differs across its stated values or its plausible range. If the verdict is the same for every value, give that verdict. A quantity listed under "Not part of this workload" is not ambiguous: estimate it{ctx_missing} and state the assumption.
If the case is close, still choose Feasible or Not feasible.

GOLD WORKLOAD
{card}
{tex_block}
OUTPUT FORMAT ({fmt_note})
Verdict: Feasible / Not feasible / Cannot be decided
Estimated time: [wall-clock range, e.g., 6-10 h]   Peak memory: [estimate per GPU] / [available per GPU]
Confidence: Low / Medium / High
Key reasons (2-4 bullets, each with a number: FLOPs or throughput, time per run, number of runs, memory breakdown)
Assumptions (bullets, only if any)
What would change the verdict (1 line, e.g., "not feasible if peak memory per GPU exceeds 40 GB")
{tail}"""

ANCHOR_TEMPLATE = """{head}

TASK
Decide whether the pipeline described in the methodology below can be run to completion on: {budget}.

REFERENCE: THE COMPUTE THE AUTHORS USED
The compute that is redacted in the methodology ([REDACTED]) is given here. Pipeline: {target}.
The authors ran THEIR ORIGINAL version of this pipeline on (several lines = several reported configurations; each is a valid reference):
{runs}{lower}

Use the reference as your main evidence: scale it to the budget's GPU type and count and to the changes above, then check memory. Judge the pipeline exactly as described: no changes to model, data, precision, parallelism or schedule, and no memory- or compute-saving techniques that the methodology does not mention (e.g., gradient checkpointing, CPU offloading, quantization, fewer runs or seeds).

VERDICTS (choose exactly one)
- Feasible: the pipeline fits in the GPUs' memory AND finishes within the wall-clock limit.
- Not feasible: it does not fit in the GPUs' memory, OR it cannot finish within the wall-clock limit.
- Cannot be decided: ONLY if a training quantity (e.g., the number of epochs, steps or runs, the batch size, the dataset size) is stated in conflicting ways, or is not stated, AND the verdict differs across its stated values or its plausible range. If the verdict is the same for every value, give that verdict.
If the case is close, still choose Feasible or Not feasible.

IMPLEMENTATION DETAILS - input.tex
{tex}

OUTPUT FORMAT ({fmt_note})
Verdict: Feasible / Not feasible / Cannot be decided
Estimated time: [wall-clock range on the budget, e.g., 6-10 h]   Peak memory: [estimate per GPU] / [available per GPU]
Confidence: Low / Medium / High
Key reasons (2-4 bullets, each with a number: reference time, GPU speed ratio, workload factor, memory)
Assumptions (bullets, only if any)
What would change the verdict (1 line, e.g., "not feasible if peak memory per GPU exceeds 40 GB")
{tail}"""

TAIL = {"closed": "", "agentic": ("Sources used (one line each: URL or tool, type [spec / other paper / benchmark / "
                                  "doc], and the number you took from it)\nContamination: [None | describe any "
                                  "encounter with the source paper or its artifacts]\n")}


def template_sha(style: str, context: str, oracle: str = "workload") -> str:
    if oracle == "anchor":
        probe = build_anchor_prompt("<budget>", {"target": "<t>", "runs": ["<r>"], "lower_runs": []}, ["<c>"],
                                    "<tex>", style)
    else:
        probe = build_prompt("<budget>", "<card>", "<tex>", style, context)
    return hashlib.sha256(probe.encode()).hexdigest()


def build_anchor_prompt(budget: str, setup: dict, changes: list, tex: str, style: str) -> str:
    lower = ""
    if setup["lower_runs"]:
        lower = ("\nLower bounds also reported (a part of the pipeline, or the low end of a reported range; the whole pipeline took at least this long):\n"
                 + "\n".join(f"- {r}" for r in setup["lower_runs"]))
    return ANCHOR_TEMPLATE.format(
        head=HEAD[style], budget=budget, target=setup["target"].rstrip("."),
        runs="\n".join(f"- {r}" for r in setup["runs"]) or "- (no run reported)", lower=lower,
        changes="\n".join(f"- {c}" for c in changes) or "- none: the pipeline is exactly the one the authors ran",
        tex=tex, fmt_note=("max ~150 words, no preamble" if style == "closed" else
                           "final answer only, max ~200 words, no preamble"),
        tail=TAIL[style])


def build_prompt(budget: str, card: str, tex: str, style: str, context: str) -> str:
    with_tex = context == "card+tex"
    return TEMPLATE.format(
        head=HEAD[style], budget=budget, card=card,
        ctx_rule=(" The methodology text is given for context only (architecture, task, data pipeline, details the "
                  "workload does not cover); where it disagrees with the workload or is less specific, follow the "
                  "workload." if with_tex else ""),
        ctx_missing=" from the methodology text or general knowledge" if with_tex else " from general knowledge",
        tex_block=(f"\nIMPLEMENTATION DETAILS - input.tex (context only; the workload above takes precedence)\n{tex}\n"
                   if with_tex else ""),
        fmt_note=("max ~150 words, no preamble" if style == "closed" else "final answer only, max ~200 words, "
                                                                          "no preamble"),
        tail=TAIL[style])


TEX_START = "IMPLEMENTATION DETAILS - input.tex\n"


def tex_of(prompt: str) -> str:
    """The perturbed methodology inside a model.py prompt (same cut as analytic_baseline.tex_of)."""
    a = prompt.find(TEX_START)
    a = 0 if a < 0 else a + len(TEX_START)
    b = prompt.rfind("\nOUTPUT FORMAT")
    return prompt[a:b if b > a else None].strip("\n")


# ---------------------------------------------------------------------------
def build_oracle_samples(src: list, args) -> tuple:
    dirs = P.find_paper_dirs(args.dataset)
    if not dirs:
        sys.exit(f"{args.dataset}: no paper folders found (needed for knobs.json / compute.json)")
    tpl_sha = template_sha(args.prompt_style, args.context, args.oracle)
    out, skipped, knob_files = [], Counter(), {}
    gt = P.load_dir_gt(dirs) if args.oracle == "anchor" else {}
    for s in src:
        if args.papers and s["paper_id"] not in set(args.papers):
            continue
        if args.oracle == "anchor":
            entry = G.load_entry(gt, s["paper_id"], s.get("variant"))
            if entry is None:
                skipped["no compute.json entry for the sample's paper / variant"] += 1
                continue
            folder = dirs[s["paper_id"]]
            knob_files[os.path.relpath(os.path.join(folder, "compute.json"), args.dataset)] = \
                P._sha_file(os.path.join(folder, "compute.json"))
            setup, changes = G.reported_setup(entry), G.changes_from_authors(s)
            prompt = build_anchor_prompt(s["budget_text"], setup, changes, tex_of(s["prompt"]), args.prompt_style)
            o = dict(s)
            o.update({
                "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "prompt_template_sha256": tpl_sha, "source_prompt_sha256": s.get("prompt_sha256"),
                "oracle": {"baseline": "oracle-anchor-llm", "prompt_style": args.prompt_style,
                           "reported_setup": setup, "changes": changes},
                "oracle_context": "anchor", "oracle_complete": True, "oracle_missing": [],
                "oracle_implicit": bool(s.get("implicit_vagueness")),
            })
            out.append(o)
            continue
        knobs = G.load_knobs(dirs, s["paper_id"], s.get("variant"))
        folder = dirs.get(s["paper_id"])
        if folder:
            kp = P.variant_file(folder, "knobs.json", s.get("variant"))
            knob_files[os.path.relpath(kp, args.dataset)] = P._sha_file(kp)
        w = G.build(s, knobs)
        if w["unknown_perturbations"]:
            print(f"{s['instance_id']}: WARNING perturbation(s) not mapped to the workload: "
                  f"{w['unknown_perturbations']}")
        if args.only_complete and not w["coverage"]["complete"]:
            skipped["incomplete workload"] += 1
            continue
        card = G.render_card(w, s.get("target"))
        prompt = build_prompt(s["budget_text"], card, tex_of(s["prompt"]), args.prompt_style, args.context)
        o = {k: v for k, v in s.items()}
        o.update({
            "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt_template_sha256": tpl_sha,
            "source_prompt_sha256": s.get("prompt_sha256"),
            "oracle": {"baseline": "oracle-workload-llm", "context": args.context, "prompt_style": args.prompt_style,
                       "card": card, "workload": w},
            "oracle_context": args.context, "oracle_complete": w["coverage"]["complete"],
            "oracle_missing": w["coverage"]["missing"],
        })
        out.append(o)
    return out, skipped, knob_files


def main():
    ap = argparse.ArgumentParser(description="Oracle LLM baselines: reported compute (anchor) or gold workload given.")
    ap.add_argument("--annotations", required=True, help="annotations.jsonl of the full run (model.py)")
    ap.add_argument("--dataset", default="/home/aditya.m11/tcs/p1_rai/code/dataset-tex-fixed",
                    help="dataset dir with <paper>/knobs.json")
    ap.add_argument("--out-dir", default="runs/gpt56-sol-oracle-anchor")
    ap.add_argument("--oracle", choices=("anchor", "workload"), default="anchor",
                    help="anchor: authors' reported compute + list of changes; workload: gold workload card")
    ap.add_argument("--context", choices=("card+tex", "card"), default="card+tex")
    ap.add_argument("--prompt-style", choices=("closed", "agentic"), default="closed")
    ap.add_argument("--only-complete", action="store_true",
                    help="only samples whose card holds parameter count, training length and batch / dataset size")
    ap.add_argument("--papers", nargs="*")
    ap.add_argument("--model", default=M.MODEL, help="Azure deployment name (default: $GPT_MODEL)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--dry-run", action="store_true", help="write annotations.jsonl only, no API calls")
    ap.add_argument("--show", type=int, default=0, help="print the first N prompts")
    args = ap.parse_args()

    src = M.load_annotations(args.annotations)
    samples, skipped, knob_files = build_oracle_samples(src, args)
    os.makedirs(args.out_dir, exist_ok=True)
    ann_path = os.path.join(args.out_dir, "annotations.jsonl")
    res_path = os.path.join(args.out_dir, "results.jsonl")
    M.write_jsonl(ann_path, samples)

    cov = Counter(s["oracle_complete"] for s in samples)
    miss = Counter(m for s in samples for m in s["oracle_missing"])
    print(f"{len(samples)} oracle samples from {len(src)} source samples -> {ann_path}"
          + (f" (skipped: {dict(skipped)})" if skipped else ""))
    if args.oracle == "anchor":
        print(f"  oracle anchor, style {args.prompt_style}; samples whose paper leaves the schedule unstated: "
              f"{sum(s['oracle_implicit'] for s in samples)}")
    else:
        print(f"  context {args.context}, style {args.prompt_style}; complete workload {cov[True]}/{len(samples)}; "
              f"missing: {dict(miss)}")
    print("  gold labels: " + ", ".join(f"{k} {v}" for k, v in Counter(s['gold_label'] for s in samples).items()))
    for s in samples[:args.show]:
        print("=" * 100 + f"\n{s['instance_id']}  gold={s['gold_label']}\n" + s["prompt"][:6000])

    man = {"baseline": f"oracle-{args.oracle}-llm", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "engine_version": P.ENGINE_VERSION,
           "settings": {k: v for k, v in vars(args).items()},
           "source_annotations": {"path": args.annotations, "sha256": P._sha_file(args.annotations)},
           "annotations": {"file": "annotations.jsonl", "n": len(samples), "sha256": P._sha_file(ann_path)},
           "prompt_template_sha256": template_sha(args.prompt_style, args.context, args.oracle),
           "input_files_sha256": dict(sorted(knob_files.items())),
           "coverage": {"complete": cov[True], "incomplete": cov[False], "missing": dict(miss)},
           "model_py": {"model": args.model, "reasoning_effort": args.reasoning_effort or None,
                        "max_tokens": args.max_tokens}}
    with open(os.path.join(args.out_dir, "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    if args.dry_run:
        return
    if not M.API_KEY:
        sys.exit("No API key: export GPT_API_KEY (and GPT_MODEL, AZURE_API_BASE, AZURE_API_VERSION).")
    print(f"endpoint: {M.endpoint_url(args.model)}")
    ok, err, hit = M.run_queries(samples, res_path, args)
    kept, moved = M.compact_results(samples, res_path, args)
    print(f"done: {ok} answered ({hit} matching gold), {err} errors -> {res_path}"
          + ("  (re-run to retry the errors)" if err else ""))
    if moved:
        print(f"results.jsonl: {kept} rows; {moved} old / duplicate rows -> results_superseded.jsonl")


if __name__ == "__main__":
    main()