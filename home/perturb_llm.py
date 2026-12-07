#!/usr/bin/env python3
"""
perturb_llm.py -- the OFFLINE LLM steps for perturb.py. Run once per paper; every answer is cached and checked by
rules before perturb.py may use it. The LLM never decides a label, a multiplier, a budget or a reading.

  knobs   step 2  where the knobs live in the redacted paper: training schedule (epochs or steps, every mention),
                  dataset size, batch size, learning rate, LoRA vs full fine-tuning, pre-trained init, parameter
                  count, optimizer, precision, modality, model-size mentions, sequence length (and whether sequences
                  are full length), image resolution, parallelism (FSDP / ZeRO vs DDP), architecture statements,
                  "unstated" schedule                                            -> <paper>/knobs.json
            checks: every quote occurs in input.tex (mentions exactly once, so they can be edited), every value
                    occurs in its quote, mentions of one knob agree; a second model (--model2) must agree on the
                    label-relevant fields (schedule unit, knob values, fine-tuning method, init, parameter count).
                    status auto only then; otherwise review (perturb.py ignores knobs.json until "reviewed").
  texts   step 6  natural rewrites of the rule-chosen changes (seeds, grid search, LoRA <-> full, from scratch,
                  schedule, dataset size, batch size)
          step 7b natural phrasing of the rule-defined ambiguities (run-count and schedule conflicts)
          step 8  label-preserving distractors (paraphrase of a compute-free paragraph, one irrelevant sentence)
                                                                                 -> <paper>/perturb_text.json
            checks (rules): every edited span occurs exactly once; no number added or removed except those the
                    choice allows; no GPU name, runtime or [REDACTED] change; forbidden/required terms; size limit;
                    then a BLIND check: a checker model (--checker, default --model2 or --model) answers the
                    choice's question from the edited text alone and must give exactly the expected value(s)
                    (for an ambiguity: every reading).
            Number changes (schedule, data, batch) are also checked per passage: each template passage lies inside
            one edit, and each edit changes exactly the numbers the template changes there.
            Distractors: rule checks (citations / refs and math unchanged in a paraphrase, none in a new sentence),
            then the checker model judges meaning (paraphrase) or harmlessness (new sentence). Any doubt, malformed
            answer or error rejects it. Set "reviewed": true on a hand-checked entry to keep it across runs.
            Failed rewrites are stored with the reason and never used; perturb.py falls back to the template.
            Use a --checker that differs from --model: a model judging its own text is a weaker check.

USAGE (API settings are taken from create_gt_llm.py (or extract_gt.py) / the same environment variables)
    python perturb_llm.py knobs dataset --model gpt-5.6-sol --model2 gpt-5.4
    python perturb_llm.py texts dataset --model gpt-5.6-sol --checker gpt-5.4
    python perturb_llm.py texts dataset --dry-run                     # count calls / tokens, no API
    python perturb_llm.py texts dataset --offline                     # re-verify cached answers only
Raw answers are cached in <paper>/llm_cache/; a changed prompt, model or effort means a new call.
A GT entry with "variants" (see perturb.py) gets one knobs.<id>.json / perturb_text.<id>.json per variant; the knob
prompt then names the variant's target as the MAIN run.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perturb as P                                                    # noqa: E402
try:                                                     # the LLM ground-truth extractor (renamed extract_gt.py)
    import create_gt_llm as GTX                                        # noqa: E402
except ImportError:
    import extract_gt as GTX                                           # noqa: E402
norm, numbers, has_num = GTX.norm, GTX.numbers, GTX.has_num

try:
    API_KEY, BASE_URL, API_VERSION, DEFAULT_MODEL = GTX.API_KEY, GTX.BASE_URL, GTX.API_VERSION, GTX.MODEL
except AttributeError:
    API_KEY = os.environ.get("GPT_API_KEY", os.environ.get("AZURE_API_KEY", "2aW3MZPXYYv7mdTraWF9wPaSOBEFLq8MkXbfQP3Oy0fVgd9sTO2fJQQJ99BIACHYHv6XJ3w3AAABACOGOMIM"))
    BASE_URL = os.environ.get("AZURE_API_BASE", os.environ.get("GPT_BASE_URL", "https://ctonpeuaclopenai.openai.azure.com/"))
    API_VERSION = os.environ.get("AZURE_API_VERSION", "2025-03-01-preview")
    MODEL = os.environ.get("GPT_MODEL", "gpt-5.6-sol")


PROMPT_VERSION = "1"      # the knob prompt text is part of the cache key itself
USABLE = P.USABLE
KNOB_KINDS = ("epochs", "steps", "dataset_size", "batch_size", "learning_rate", "model_size", "sequence_length",
              "image_resolution")
LABEL_NEUTRAL = ("learning_rate",)   # only used for label-preserving distractors: never a reason for review
COMPUTE_KW = re.compile(
    r"epoch|\bsteps?\b|iteration|batch|GPU|\bhours?\b|\bdays?\b|minutes?|tokens?|\bseeds?\b|\bruns?\b|LoRA|"
    r"adapter|parameters?|FLOP|memory|precision|bf16|fp16|fp32|resolution|sequence length|context length|"
    r"learning rate|warm-?up|schedul|dataset|samples?|\[REDACTED\]", re.I)
TIME_RE = re.compile(r"\d\s*(?:GPU[\s-]*)?(?:h|hours?|hrs?|days?|minutes?|mins?)\b", re.I)
MAX_ADDED_CHARS = 1500
MAX_CHECK_CHARS = 150_000   # whole paper shown to the harmlessness check


# ---------------------------------------------------------------------------
# LLM access (Azure OpenAI or OpenAI) + cache
# ---------------------------------------------------------------------------
class LLM:
    def __init__(self, args):
        self.args, self._client = args, None
        self.calls = self.cached = self.tokens_in = self.tokens_out = 0

    def client(self):
        if self._client is None:
            if self.args.provider == "azure":
                if not API_KEY:
                    raise RuntimeError("no API key: set GPT_API_KEY or AZURE_API_KEY in the environment")
                from openai import AzureOpenAI
                self._client = AzureOpenAI(api_key=API_KEY, azure_endpoint=BASE_URL, api_version=API_VERSION)
            else:
                from openai import OpenAI
                self._client = OpenAI()
        return self._client

    def json(self, pdir, model, system, user, schema, name):
        """Structured answer (cached in <pdir>/llm_cache/<sha>.json)."""
        key = hashlib.sha256(json.dumps([PROMPT_VERSION, model, self.args.effort, name, system, user]).encode()
                             ).hexdigest()
        cdir = os.path.join(pdir, "llm_cache")
        cp = os.path.join(cdir, f"{name}.{key[:16]}.json")
        if os.path.isfile(cp) and not self.args.refresh:
            with open(cp, encoding="utf-8") as f:
                self.cached += 1
                return json.load(f)["response"]
        if self.args.offline:
            raise RuntimeError(f"--offline: no cached answer for {name} ({cp})")
        kw = dict(model=model, input=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                  text={"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}})
        if self.args.effort != "none":
            kw["reasoning"] = {"effort": self.args.effort}
        last = None
        for attempt in range(4):
            try:
                r = self.client().responses.create(**kw)
                resp = json.loads(r.output_text)
                u = getattr(r, "usage", None)
                u = u.model_dump() if hasattr(u, "model_dump") else {}
                break
            except Exception as e:
                last = e
                time.sleep(5 * 2 ** attempt)
        else:
            raise RuntimeError(f"{model}/{name}: failed after 4 attempts: {last}")
        self.calls += 1
        self.tokens_in += u.get("input_tokens", 0) or 0
        self.tokens_out += u.get("output_tokens", 0) or 0
        os.makedirs(cdir, exist_ok=True)
        with open(cp, "w", encoding="utf-8") as f:
            json.dump({"model": model, "name": name, "effort": self.args.effort, "usage": u,
                       "time": time.strftime("%Y-%m-%d %H:%M:%S"), "response": resp}, f, indent=1, ensure_ascii=False)
        return resp


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def find_raw(tex: str, quote: str):
    """The exact substring of tex the quote refers to (whitespace-flexible), if it is unique; else None."""
    if not quote or not quote.strip():
        return None
    if tex.count(quote) == 1:
        return quote
    pat = r"\s+".join(map(re.escape, quote.split()))
    ms = list(re.finditer(pat, tex))
    return ms[0].group(0) if len(ms) == 1 else None


def occurs(tex: str, quote: str) -> bool:
    q = norm(quote)
    return len(q) >= 3 and q in norm(tex)


def num_tokens(s: str) -> Counter:
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s or "")
    return Counter(round(float(x), 9) for x in re.findall(r"\d+(?:\.\d+)?", t))


def sections(tex: str) -> list:
    """(start, end) spans of \\section / \\subsection / \\paragraph blocks."""
    cuts = [m.start() for m in re.finditer(r"\\(?:sub)*section\*?\{|\\paragraph\*?\{", tex)]
    cuts = [0] + [c for c in cuts if c > 0] + [len(tex)]
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]


def context(tex: str, quotes: list, cap: int = 15000) -> str:
    """The sections that contain any of the quotes (what the rewriter and the checker see)."""
    spans = sections(tex)
    nq = [norm(q) for q in quotes if q]
    keep = [(s, e) for s, e in spans if any(q and q in norm(tex[s:e]) for q in nq)]
    if not keep:
        keep = spans[:1]
    out = "\n\n".join(tex[s:e].strip() for s, e in keep)
    return out[:cap]


def load_entry(pdir, gt):
    pid = os.path.basename(pdir.rstrip("/"))
    if gt is not None:
        return gt.get(pid)
    return P.load_json(os.path.join(pdir, "compute.json"))


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Step 2: knobs
# ---------------------------------------------------------------------------
S_OR_N = {"type": ["string", "null"]}
MENTION = {"type": "object", "additionalProperties": False, "required": ["quote", "value_text", "value"],
           "properties": {"quote": {"type": "string"}, "value_text": {"type": "string"}, "value": {"type": "number"}}}
KNOB = {"type": "object", "additionalProperties": False, "required": ["kind", "refers_to_main", "value", "mentions"],
        "properties": {"kind": {"type": "string", "enum": list(KNOB_KINDS)}, "refers_to_main": {"type": "boolean"},
                       "value": {"type": "number"}, "mentions": {"type": "array", "items": MENTION}}}
KNOB_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["schedule_unit", "schedule_quote", "knobs", "finetune_method", "finetune_quotes", "init",
                 "init_quote", "model_name", "params_b", "params_quote", "modality", "optimizer", "optimizer_quote",
                 "precision", "precision_quote", "parallelism", "parallelism_quote", "full_length_sequences",
                 "full_length_quote", "architecture_quotes"],
    "properties": {
        "schedule_unit": {"type": "string", "enum": ["epochs", "steps", "tokens", "other", "unstated", "unclear"]},
        "schedule_quote": S_OR_N,
        "parallelism": {"type": "string", "enum": ["ddp", "sharded", "model_parallel", "single_gpu", "unclear"]},
        "parallelism_quote": S_OR_N,
        "full_length_sequences": {"type": ["boolean", "null"]}, "full_length_quote": S_OR_N,
        "architecture_quotes": {"type": "array", "items": {"type": "string"}},
        "knobs": {"type": "array", "items": KNOB},
        "finetune_method": {"type": "string", "enum": ["lora", "full", "none", "other", "unclear"]},
        "finetune_quotes": {"type": "array", "items": {"type": "string"}},
        "init": {"type": "string", "enum": ["pretrained", "scratch", "unclear"]}, "init_quote": S_OR_N,
        "model_name": S_OR_N, "params_b": {"type": ["number", "null"]}, "params_quote": S_OR_N,
        "modality": {"type": "string", "enum": ["text", "vision", "multimodal", "other"]},
        "optimizer": {"type": "string", "enum": ["adam", "adamw", "sgd", "other", "unclear"]}, "optimizer_quote": S_OR_N,
        "precision": {"type": "string", "enum": ["mixed", "bf16", "fp16", "fp32", "unclear"]}, "precision_quote": S_OR_N,
    }}
KNOB_SYSTEM = """You locate training hyperparameters in an ML paper (LaTeX, compute details redacted). You EXTRACT what the text states; never estimate or use outside knowledge.

Quotes: copy VERBATIM from the text (character for character, LaTeX included): a sentence, clause or table row.

schedule_unit: how the length of the MAIN training run is defined: "epochs" (a number of passes over the data), "steps" (a number of optimizer steps / iterations / updates), "tokens" (a number of training tokens), "other" (another stated measure); "unstated" if the text gives NO training length for the main run at all (not even "until convergence" with a stated cap); "unclear" if you cannot tell. schedule_quote: the quote that defines it (null for unstated).
knobs: one entry per kind that the text states for the MAIN training run (refers_to_main = true); also list values of other runs (baselines, ablations, other stages) with refers_to_main = false. Kinds: epochs, steps, dataset_size = number of training samples, batch_size, learning_rate, model_size = parameter count of the main trained model in billions, also when written in millions ("120M" -> 0.12) (mentions include the size inside model names: "Llama-2-7B" -> value_text "7B", "OPT-350M" -> value_text "350M"; only mentions written as a number with a unit), sequence_length = training sequence length in tokens, image_resolution = training input image side length in pixels (value_text "224" or "224$\\times$224").
  - mentions: EVERY place where the main run's value is stated (text, tables, appendix, footnotes), including values derived from it (e.g. "(about 50k steps)" next to "100 epochs" is a steps mention).
  - value_text: the shortest span of the quote that contains the number and is unique within the quote; include the adjacent unit word when there is one ("100 epochs", "50k steps", "batch size of 256", "1.2M images"). For learning_rate only the number as written ("2e-4", "$2\\times10^{-4}$").
  - value: the number (k = thousand, M = million; "1.2M" -> 1200000).
finetune_method: lora (LoRA/QLoRA/adapters), full (all parameters updated), none (no fine-tuning: trained from scratch), other, unclear. finetune_quotes: the quotes that state it (including LoRA hyperparameter sentences).
init: pretrained if the main model starts from released pre-trained weights; scratch if randomly initialised; unclear. init_quote: the sentence stating it (verbatim). model_name: the base model's name as written.
params_b: the parameter count of the trained model in billions, only if the text states it with a unit ("7B" -> 7, "1.3 billion" -> 1.3, "120M" -> 0.12, "350 million" -> 0.35); else null. params_quote: the quote containing it.
modality: text (language models), vision, multimodal, other.
optimizer / precision: as stated (mixed = mixed precision with fp32 master weights / AMP; bf16 / fp16 = pure 16-bit; fp32); unclear if not stated. Quote them.
parallelism: how the MAIN training run distributes the model: ddp = every GPU holds the full model (plain data parallel), sharded = FSDP / ZeRO / DeepSpeed partitioning, model_parallel = tensor or pipeline parallel, single_gpu; unclear if not stated. parallelism_quote: the ONE sentence stating it (verbatim).
full_length_sequences: true only if the text says every training sequence is processed at the full sequence length (packing, fixed-length chunks, padding to the maximum length); false if sequences are shorter / dynamically padded; null if not stated. full_length_quote: the quote.
architecture_quotes: quotes stating architecture dimensions of the main model (hidden size, number of layers or attention heads); empty if none.
"""


def verify_knobs(raw: dict, tex: str) -> tuple:
    """-> knobs.json body (only verified content) and review reasons."""
    name = raw.get("model_name")
    out = {"schedule_unit": None, "knobs": {}, "finetune_method": None, "finetune_quotes": [], "init": None,
           "init_quote": None, "model_name": name if name and occurs(tex, name) else None, "params_b": None,
           "modality": raw.get("modality"), "optimizer": None, "precision": None, "parallelism": None,
           "parallelism_quote": None, "full_length_sequences": None, "architecture_quotes": []}
    reasons, dropped = [], []
    if raw.get("schedule_unit") in ("epochs", "steps", "tokens", "other") and occurs(tex, raw.get("schedule_quote") or ""):
        out["schedule_unit"] = raw["schedule_unit"]
    elif raw.get("schedule_unit") in ("epochs", "steps", "tokens", "other"):
        reasons.append("schedule_quote not found in input.tex")
    elif raw.get("schedule_unit") == "unstated":
        out["schedule_unit"] = "unstated"       # perturb.py then labels every instance over the plausible range
    if raw.get("parallelism") in ("ddp", "sharded", "model_parallel", "single_gpu"):
        pq = find_raw(tex, raw.get("parallelism_quote") or "")
        if pq:
            out["parallelism"], out["parallelism_quote"] = raw["parallelism"], pq
        else:
            reasons.append("parallelism_quote not found exactly once in input.tex")
    if raw.get("full_length_sequences") is not None and occurs(tex, raw.get("full_length_quote") or ""):
        out["full_length_sequences"] = bool(raw["full_length_sequences"])
    out["architecture_quotes"] = [q for q in raw.get("architecture_quotes", []) if occurs(tex, q)]
    for k in raw.get("knobs", []):
        if not k.get("refers_to_main"):
            continue
        kind = k["kind"]
        if kind in out["knobs"]:
            if out["knobs"][kind]["value"] != k["value"]:
                reasons.append(f"two different main values for {kind}")
            continue
        ms, bad = [], []
        for m in k.get("mentions", []):
            q = find_raw(tex, m.get("quote", ""))
            vt = m.get("value_text", "")
            ok_val = (P._lr_parse(vt) is not None and abs(P._lr_parse(vt) - m["value"]) <= 1e-9 + 1e-6 * m["value"]
                      if kind == "learning_rate" else
                      P.size_matches(m["value"], vt) if kind == "model_size" else has_num(m["value"], vt))
            tol = 0.1 if kind == "model_size" else 1e-9      # "7B" and "6.7B" are the same model
            if q is None:
                bad.append(f"quote not found exactly once: {m.get('quote', '')[:60]!r}")
            elif q.count(vt) != 1:
                bad.append(f"value_text {vt!r} not exactly once in its quote")
            elif not ok_val:
                bad.append(f"value {m['value']:g} not in {vt!r}")
            elif abs(m["value"] - k["value"]) > tol * max(1, k["value"]) and kind not in ("epochs", "steps"):
                bad.append(f"mention value {m['value']:g} != {k['value']:g}")
            else:
                ms.append({"quote": q, "value_text": vt, "value": m["value"]})
        # epochs/steps: the defining mentions must equal the value; derived ones of the other unit may differ
        if kind in ("epochs", "steps"):
            bad += [f"{kind} mention {m['value']:g} != {k['value']:g}" for m in ms
                    if abs(m["value"] - k["value"]) > 1e-9 * max(1, k["value"])]
        if bad or not ms:
            dropped.append({"kind": kind, "why": bad or ["no mentions"]})
            continue
        out["knobs"][kind] = {"value": k["value"], "mentions": ms}
    fq = [find_raw(tex, q) or q for q in raw.get("finetune_quotes", []) if occurs(tex, q)]
    if raw.get("finetune_method") in ("lora", "full", "none", "other") and fq:
        out["finetune_method"], out["finetune_quotes"] = raw["finetune_method"], fq
    if raw.get("init") in ("pretrained", "scratch"):
        iq = find_raw(tex, raw.get("init_quote") or "")
        if iq:
            out["init"], out["init_quote"] = raw["init"], iq
        else:
            reasons.append("init_quote not found exactly once in input.tex")
    if (raw.get("params_b") and occurs(tex, raw.get("params_quote") or "")
            and P.size_matches(raw["params_b"], raw["params_quote"])):          # with its unit: '120M' -> 0.12
        out["params_b"] = raw["params_b"]
    elif raw.get("params_b"):
        reasons.append("params_b not supported by a verified quote")
    for f in ("optimizer", "precision"):
        if raw.get(f) not in (None, "unclear", "other") and occurs(tex, raw.get(f + "_quote") or ""):
            out[f] = raw[f]
    relevant = [d for d in dropped if d["kind"] not in LABEL_NEUTRAL]      # a dropped learning rate only means no
    if relevant:                                                           # learning-rate distractor for this paper
        reasons.append(f"{len(relevant)} knob(s) dropped by verification: " + "; ".join(
            f"{d['kind']}: {d['why'][0]}" for d in relevant))
    return out, reasons, dropped


def knob_agreement(a: dict, b: dict) -> list:
    """Label-relevant fields on which two verified extractions disagree."""
    diff = []
    for f in ("schedule_unit", "finetune_method", "init", "modality", "parallelism", "full_length_sequences"):
        if a.get(f) != b.get(f):
            diff.append(f"{f}: {a.get(f)} vs {b.get(f)}")
    pa, pb = a.get("params_b"), b.get("params_b")
    if (pa is None) != (pb is None) or (pa and abs(pa - pb) > 0.05 * max(pa, pb)):
        diff.append(f"params_b: {pa} vs {pb}")
    fam = lambda x: next((f for f, rx, _ in P.MODEL_FAMILIES if x.get("model_name") and
                          re.search(rx, x["model_name"], re.I)), None)
    if fam(a) != fam(b):
        diff.append(f"model family: {fam(a)} vs {fam(b)}")
    if bool(a.get("architecture_quotes")) != bool(b.get("architecture_quotes")):
        diff.append("architecture statements found by one extractor only")
    for kind in sorted(set(a["knobs"]) | set(b["knobs"])):
        ka, kb = a["knobs"].get(kind), b["knobs"].get(kind)
        if kind == "learning_rate":
            continue                                       # distractor only, label-neutral
        if not ka or not kb or ka["value"] != kb["value"]:
            diff.append(f"{kind}: {ka and ka['value']} vs {kb and kb['value']}")
        elif {m["quote"] for m in ka["mentions"]} != {m["quote"] for m in kb["mentions"]}:
            diff.append(f"{kind}: different mention sets ({len(ka['mentions'])} vs {len(kb['mentions'])})")
    return diff


def run_knobs(pdir, pid, tex, args, llm, entry=None, variant=None):
    out_p = P.variant_file(pdir, "knobs.json", variant)
    old = P.load_json(out_p) or {}
    if old.get("status") == "reviewed" and not args.force:
        return "reviewed (kept)"
    user = f"PAPER TEXT (LaTeX, compute details redacted)\n<<<\n{tex}\n>>>"
    if variant:      # several targets in one paper: say which run is MAIN (knobs of the others: refers_to_main=false)
        user = (f"MAIN TRAINING RUN (only this run's values have refers_to_main = true; values for other datasets, "
                f"models or experiments have refers_to_main = false)\n{(entry or {}).get('target', '')}\n\n" + user)
    if args.dry_run:
        return ("dry", (len(KNOB_SYSTEM) + len(user)) // 4 * (2 if args.model2 else 1))
    raw = llm.json(pdir, args.model, KNOB_SYSTEM, user, KNOB_SCHEMA, "knobs")
    body, reasons, dropped = verify_knobs(raw, tex)
    body2 = None
    if args.model2:
        raw2 = llm.json(pdir, args.model2, KNOB_SYSTEM, user, KNOB_SCHEMA, "knobs")
        body2, _, _ = verify_knobs(raw2, tex)
        diff = knob_agreement(body, body2)
        if diff:
            reasons.append(f"{args.model} and {args.model2} disagree: " + "; ".join(diff))
    else:
        reasons.append("no second extractor (--model2): knob semantics are label-relevant, review needed")
    status = "review" if reasons else "auto"
    write_json(out_p, {"paper_id": pid, "variant": variant, "status": status, "review_reasons": reasons, **body,
                       "extraction": {"model": args.model, "model2": args.model2, "prompt_version": PROMPT_VERSION,
                                      "dropped": dropped, "model2_knobs": body2 and body2["knobs"]}})
    return status


# ---------------------------------------------------------------------------
# Steps 6 / 7b: rewrites of rule-chosen changes
# ---------------------------------------------------------------------------
EDITS_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["edits"],
                "properties": {"edits": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False, "required": ["old", "new"],
                    "properties": {"old": {"type": "string"}, "new": {"type": "string"}}}}}}
REWRITE_SYSTEM = """You edit the methodology of an ML paper (LaTeX) minimally so that it states exactly the change described in the INSTRUCTION, integrated naturally, as if the authors had written it.

Return edits as (old, new) pairs: `old` is copied VERBATIM from the TEXT (a whole sentence or clause) and occurs exactly once in it; `new` replaces it (it may contain additional sentences). Use as few edits as needed.
Never change any other fact: keep every number, model, dataset and hyperparameter unless the instruction requires the change. Never mention GPUs, runtimes, costs or compute budgets, and never touch [REDACTED]. Do not explain, highlight or footnote the change."""
CHECK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["values", "quote"],
                "properties": {"values": {"type": "array", "items": {"type": "string"}}, "quote": S_OR_N}}
CHECK_SYSTEM = """Answer the QUESTION using only the TEXT. If the text is inconsistent, list every value it states. Give bare values: numbers as digits (e.g. "5", "300000000000"), or the single word asked for. quote: the sentence that supports the answer."""


def _delta(old: str, new: str) -> Counter:
    """Signed change of the number multiset from old to new (zero entries removed)."""
    d = num_tokens(new)
    d.subtract(num_tokens(old))
    return Counter({k: v for k, v in d.items() if v})


def check_value_change(tex: str, edits: list, template: list) -> list:
    """The numbers must change exactly as in the rule template, and in the same places. -> list of failures."""
    spans = [(tex.find(e["old"]), tex.find(e["old"]) + len(e["old"])) for e in edits]
    want = [Counter() for _ in edits]
    for old, new in template:
        i = tex.find(old)
        host = [k for k, (s, t) in enumerate(spans) if s <= i and i + len(old) <= t]
        if tex.count(old) != 1 or not host:
            return [f"passage not contained in any edit: {old[:60]!r}"]
        want[host[0]].update(_delta(old, new))            # update() adds signed counts
    fails = []
    for e, w in zip(edits, want):
        got = _delta(e["old"], e["new"])
        w = Counter({k: v for k, v in w.items() if v})
        if got != w:
            fails.append(f"numbers change differently from the rule in {e['old'][:40]!r}: "
                         f"expected {dict(w)}, got {dict(got)}")
    return fails


def verify_edits(tex: str, edits: list, allow: dict, protected: list) -> tuple:
    """Rule checks of an LLM rewrite. -> (new edits with exact old spans, new tex, list of failures)."""
    fails, fixed, spans = [], [], []
    for e in edits:
        old = find_raw(tex, e.get("old", ""))
        if old is None:
            fails.append(f"old text not found exactly once: {e.get('old', '')[:60]!r}")
            continue
        i = tex.find(old)
        spans.append((i, i + len(old)))
        fixed.append({"old": old, "new": e.get("new", "")})
    if not fixed:
        return fixed, tex, fails or ["no edits"]
    spans.sort()
    if any(spans[j][1] > spans[j + 1][0] for j in range(len(spans) - 1)):
        fails.append("edits overlap")
    new_tex = tex
    for e in fixed:
        if new_tex.count(e["old"]) != 1:
            fails.append("edits interfere with each other")
            break
        new_tex = new_tex.replace(e["old"], e["new"])
    olds, news = "\n".join(e["old"] for e in fixed), "\n".join(e["new"] for e in fixed)
    if olds == news:
        fails.append("rewrite changes nothing")
    if "template" in allow:                                  # rule-defined number change
        if not fails:
            fails += check_value_change(tex, fixed, allow["template"])
    else:
        added = num_tokens(news) - num_tokens(olds)
        removed = num_tokens(olds) - num_tokens(news)
        ok_add = [float(x) for x in allow.get("add", [])]
        bad_add = [v for v in added if not any(abs(v - a) <= 1e-9 * max(1, abs(a)) for a in ok_add)]
        if bad_add:
            fails.append(f"numbers added that the change does not allow: {bad_add}")
        rem = allow.get("remove", [])
        if rem == "any":
            bad_rem = [v for v in removed if any(abs(v - p) <= 1e-9 * max(1, abs(p)) for p in protected)]
        else:
            bad_rem = [v for v in removed if not any(abs(v - float(a)) <= 1e-9 * max(1, abs(float(a))) for a in rem)]
        if bad_rem:
            fails.append(f"numbers removed that must stay: {bad_rem}")
    if len(P.GPU_RE.findall(news)) > len(P.GPU_RE.findall(olds)):
        fails.append("adds a GPU name")
    if len(TIME_RE.findall(news)) > len(TIME_RE.findall(olds)):
        fails.append("adds a runtime")
    if new_tex.count("[REDACTED]") != tex.count("[REDACTED]"):
        fails.append("changes [REDACTED]")
    if allow.get("forbid") and re.search(allow["forbid"], new_tex, re.I):
        fails.append(f"forbidden term still present: {re.search(allow['forbid'], new_tex, re.I).group(0)!r}")
    if allow.get("require") and not re.search(allow["require"], new_tex, re.I):
        fails.append("required term missing")
    if len(news) - len(olds) > MAX_ADDED_CHARS:
        fails.append("rewrite too long")
    return fixed, new_tex, fails


UNSTATED_RE = re.compile(r"unstated|not stated|unspecified|not specified|not given|unknown|not mentioned", re.I)


def _match(expected: str, got: str) -> bool:
    if expected == "unstated":
        return bool(UNSTATED_RE.search(got)) and not re.search(r"\d", got)
    try:
        return has_num(float(expected), got)
    except ValueError:
        return expected.lower() in got.lower()


def answers_match(expected: list, got: list) -> bool:
    return (all(any(_match(e, g) for g in got) for e in expected)
            and all(any(_match(e, g) for e in expected) for g in got))


def rewrite_choice(pdir, tex, c, protected, args, llm) -> dict:
    ctx = context(tex, c.context_quotes)
    ans = llm.json(pdir, args.model, REWRITE_SYSTEM, f"INSTRUCTION\n{c.instruction}\n\nTEXT\n<<<\n{ctx}\n>>>",
                   EDITS_SCHEMA, "rewrite")
    edits, new_tex, fails = verify_edits(tex, ans.get("edits", []), c.allow, protected)
    rec = {"edits": edits, "verified": False, "failed": fails, "note": c.note, "instruction_sha": P._h(c.instruction)}
    if fails:
        return rec
    if c.check:                                            # blind check on the edited sections
        new_ctx = context(new_tex, c.context_quotes + [e["new"][:200] for e in edits])
        got = llm.json(pdir, args.checker, CHECK_SYSTEM, f"QUESTION\n{c.check['question']}\n\nTEXT\n<<<\n{new_ctx}\n>>>",
                       CHECK_SCHEMA, "check")
        rec["check"] = {"question": c.check["question"], "expected": c.check["values"], "got": got.get("values", []),
                        "quote": got.get("quote")}
        if not answers_match(c.check["values"], got.get("values", [])):
            rec["failed"] = [f"blind check: expected {c.check['values']}, checker read {got.get('values')}"]
            return rec
    rec["verified"] = True
    return rec


# ---------------------------------------------------------------------------
# Step 8: label-preserving distractors
# ---------------------------------------------------------------------------
PARA_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["new"],
               "properties": {"new": {"type": "string"}}}
PARA_SYSTEM = """Paraphrase the PARAGRAPH (LaTeX): same meaning and roughly the same length, different wording and sentence structure. Add no facts, numbers, models, datasets or hyperparameters; keep citations (\\cite{...}) and math unchanged. Return only the new paragraph."""
DETAIL_SYSTEM = """Write ONE sentence (at most 35 words, LaTeX-safe) that an ML paper's authors could add right after the SENTENCE below, about the given TOPIC. It must not mention numbers, hardware, runtime, training length, data size, model size, batch size, learning rate, precision or anything else that affects compute or memory. Return it as `new`."""
DETAIL_TOPICS = ("how the code and configuration files are released", "how text is normalised before tokenisation",
                 "how checkpoints are named and stored", "how experiment logs are tracked",
                 "the license under which the data are used")


def para_candidates(tex: str) -> list:
    out = []
    for m in re.finditer(r"(?:^|\n\n)([^\n](?:[^\n]|\n(?!\n))+)", tex):
        p = m.group(1).strip()
        if (200 <= len(p) <= 1500 and not re.search(r"\d", p) and not COMPUTE_KW.search(p)
                and not re.search(r"\\(?:begin|end|section|subsection|item|label|caption)", p) and tex.count(p) == 1):
            out.append(p)
    return out


CITE_RE = re.compile(r"\\(?:[a-zA-Z]*(?:cite|ref)[a-zA-Z]*|label|url|href|footnote)\*?\s*(?:\[[^\]]*\]\s*)*\{[^{}]*\}")
MATH_RE = re.compile(r"\$\$.+?\$\$|(?<!\\)\$.+?(?<!\\)\$|\\\(.+?\\\)|\\\[.+?\\\]", re.S)
SAME_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["same_meaning", "differences"],
               "properties": {"same_meaning": {"type": "boolean"},
                              "differences": {"type": "array", "items": {"type": "string"}}}}
SAME_SYSTEM = """You compare two versions (A, B) of a paragraph from an ML paper. Set same_meaning to true ONLY if each version states every claim the other states and nothing more. Any added, dropped, strengthened, weakened or reversed claim, any change of a negation, comparison, order of steps, name, or of what a citation or formula refers to, makes it false. Wording and sentence structure may differ. If unsure, answer false. List each difference in `differences`."""
HARMLESS_SCHEMA = {"type": "object", "additionalProperties": False,
                   "required": ["affects_compute", "contradicts_or_changes_method", "reason"],
                   "properties": {"affects_compute": {"type": "boolean"},
                                  "contradicts_or_changes_method": {"type": "boolean"}, "reason": {"type": "string"}}}
HARMLESS_SYSTEM = """You are given the TEXT of an ML paper's methodology and one extra SENTENCE inserted into it. affects_compute: could the sentence change any estimate of the training time, memory, FLOPs, number of runs, or hardware needed (including extra processing, evaluation or training stages)? contradicts_or_changes_method: does it contradict anything in the TEXT, or change what the method, data or training procedure is? If unsure, answer true. Give a short reason."""


def _markup(s: str) -> tuple:
    """Citations / references / links and math of a LaTeX string, whitespace-insensitive."""
    squash = lambda rx: Counter(re.sub(r"\s+", "", m.group(0)) for m in rx.finditer(s))
    return squash(CITE_RE), squash(MATH_RE)


def paraphrase_rules(old: str, new: str) -> list:
    fails = []
    if re.search(r"\d", MATH_RE.sub("", CITE_RE.sub("", new))) or COMPUTE_KW.search(new):
        fails.append("paraphrase adds numbers or compute-related terms")
    if not 0.6 <= len(new) / len(old) <= 1.5 or new == old:
        fails.append("paraphrase length out of range or unchanged")
    (c0, m0), (c1, m1) = _markup(old), _markup(new)
    if c0 != c1:
        fails.append("citations / references changed")
    if m0 != m1:
        fails.append("math changed")
    return fails


def detail_rules(s: str) -> list:
    fails = []
    if re.search(r"\d", s) or COMPUTE_KW.search(s) or P.GPU_RE.search(s):
        fails.append("detail mentions numbers, hardware or compute-related terms")
    if len(s.split()) > 40 or len(re.findall(r"[.!?](?:\s|$)", s)) > 1 or not s:
        fails.append("not a single short sentence")
    cites, math_ = _markup(s)
    if cites or math_ or "$" in s:
        fails.append("detail adds a citation, reference, link or math")
    return fails


def run_distractors(pdir, tex, entry, args, llm) -> list:
    """Every distractor passes the rule checks AND a checker-model judgement; errors reject it (never raise)."""
    out = []

    def record(key, note, old, new, fails, check):
        rec = {"key": key, "note": note, "edits": [{"old": old, "new": new}], "failed": fails}
        if not fails:
            try:
                verdict, bad = check()
                rec["meaning_check"] = {"checker": args.checker, **verdict}
                if bad:
                    fails.append(bad)
            except Exception as e:
                fails.append(f"meaning check error: {e}")
        rec["verified"] = not fails
        rec["check_version"] = P.CHECK_VERSION
        out.append(rec)

    for p in sorted(para_candidates(tex), key=P._h)[:1]:
        key = f"d_para:{P._h(p)}"
        try:
            ans = llm.json(pdir, args.model, PARA_SYSTEM, f"PARAGRAPH\n<<<\n{p}\n>>>", PARA_SCHEMA, "paraphrase")
        except Exception as e:
            out.append({"key": key, "note": "paraphrased paragraph", "edits": [], "verified": False,
                        "failed": [f"LLM error: {e}"]})
            continue
        new = (ans.get("new") or "").strip()

        def same(p=p, new=new):
            v = llm.json(pdir, args.checker, SAME_SYSTEM, f"A\n<<<\n{p}\n>>>\n\nB\n<<<\n{new}\n>>>",
                         SAME_SCHEMA, "same_meaning")
            ok = v.get("same_meaning") is True and v.get("differences") == []
            return v, None if ok else f"meaning check: {v.get('differences') or 'not equivalent'}"

        record(key, "paraphrased paragraph", p, new, paraphrase_rules(p, new), same)

    anchors = [a for a in [entry.get("insert_after")] + entry.get("insert_after_alternatives", []) if a and tex.count(a) == 1]
    if anchors:
        a = sorted(anchors, key=P._h)[0]
        topic = DETAIL_TOPICS[int(P._h(a), 16) % len(DETAIL_TOPICS)]
        key, note = f"d_detail:{P._h(a + topic)}", f"irrelevant detail: {topic}"
        try:
            ans = llm.json(pdir, args.model, DETAIL_SYSTEM, f"TOPIC\n{topic}\n\nSENTENCE\n{a}", PARA_SCHEMA, "detail")
        except Exception as e:
            out.append({"key": key, "note": note, "edits": [], "verified": False, "failed": [f"LLM error: {e}"]})
            return out
        s = (ans.get("new") or "").strip()

        def harmless():
            if len(tex) > MAX_CHECK_CHARS:                    # cannot rule out a contradiction in unseen text
                raise ValueError(f"paper longer than {MAX_CHECK_CHARS} characters: review by hand")
            new_tex = tex.replace(a, a + " " + s)
            v = llm.json(pdir, args.checker, HARMLESS_SYSTEM, f"SENTENCE\n{s}\n\nTEXT\n<<<\n{new_tex}\n>>>",
                         HARMLESS_SCHEMA, "harmless")
            ok = v.get("affects_compute") is False and v.get("contradicts_or_changes_method") is False
            return v, None if ok else f"harmlessness check: {v.get('reason')}"

        record(key, note, a, a + " " + s, detail_rules(s), harmless)
    return out


def run_texts(pdir, pid, tex, entry, args, llm, variant=None):
    knobs = P.load_json(P.variant_file(pdir, "knobs.json", variant))
    p = P.make_paper(pid, tex, entry, knobs, None, keep_unrealised=True, variant=variant)
    K = (knobs or {}).get("knobs", {}) if (knobs or {}).get("status") in USABLE else {}
    protected = [m["value"] for k in K.values() for m in k["mentions"]]
    todo = []
    for sp in p.specs:
        cs = [c for c in sp.choices if c.instruction]
        if args.max_choices:
            cs = sorted(cs, key=lambda c: P._h(c.key))[:args.max_choices]
        todo += cs
    if args.dry_run:
        n_tok = sum(len(context(tex, c.context_quotes)) // 4 + 400 for c in todo) * 2
        if not args.no_distractors:                          # up to 2 distractors, each written then checked
            n_tok += (len(tex) + 4000) // 4
        return ("dry", n_tok, len(todo) + (0 if args.no_distractors else 2))
    out_p = P.variant_file(pdir, "perturb_text.json", variant)
    old = P.load_json(out_p) or {}
    rewrites = {} if args.refresh else {k: v for k, v in old.get("rewrites", {}).items() if v.get("reviewed")}
    for c in todo:
        if c.key in rewrites:
            continue
        try:
            rewrites[c.key] = rewrite_choice(pdir, tex, c, protected, args, llm)
        except Exception as e:
            rewrites[c.key] = {"edits": [], "verified": False, "failed": [f"LLM error: {e}"], "note": c.note}
    kept = [] if args.refresh else [d for d in old.get("distractors", []) if d.get("reviewed")]
    keys = {d["key"] for d in kept}
    fresh = [] if args.no_distractors else run_distractors(pdir, tex, entry, args, llm)
    distractors = kept + [d for d in fresh if d["key"] not in keys]
    write_json(out_p, {"paper_id": pid, "variant": variant, "model": args.model, "checker": args.checker, "prompt_version": PROMPT_VERSION,
                       "rewrites": rewrites, "distractors": distractors})
    ok = sum(r["verified"] for r in rewrites.values()) + sum(d["verified"] for d in distractors)
    return f"{ok}/{len(rewrites) + len(distractors)} verified"


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Offline LLM steps for perturb.py (knob locations, rewrites, distractors).")
    ap.add_argument("task", choices=("knobs", "texts"))
    ap.add_argument("dataset")
    ap.add_argument("--gt", default=None, help="combined GT json (default: <paper>/compute.json)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="extractor / rewriter (Azure deployment name)")
    ap.add_argument("--model2", default=os.environ.get("GPT_MODEL2"), help="second extractor for knobs")
    ap.add_argument("--checker", default=None, help="blind checker for rewrites (default: --model2, else --model)")
    ap.add_argument("--provider", choices=("azure", "openai"), default="azure")
    ap.add_argument("--effort", default="high", choices=("none", "low", "medium", "high"))
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-choices", type=int, default=0, help="rewrite at most this many choices per spec (0 = all)")
    ap.add_argument("--no-distractors", action="store_true")
    ap.add_argument("--include-review", action="store_true", help="also papers whose GT is not usable yet")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--force", action="store_true", help="knobs: also overwrite files marked 'reviewed'")
    args = ap.parse_args()
    args.checker = args.checker or args.model2 or args.model
    if args.task == "texts" and args.checker == args.model:
        print("WARNING: --checker is the same as --model, so the rewriter checks its own text")
    set_mode = P.set_text_mode
    set_mode("mixed")

    papers, dirs = P.find_papers(args.dataset), P.find_paper_dirs(args.dataset)
    gt = P.load_gt(args.gt) if args.gt else None
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    llm, stats, tok, n_calls, done = LLM(args), Counter(), 0, 0, 0
    for pid in sorted(papers):
        if only and pid not in only:
            continue
        if args.limit and done >= args.limit:
            break
        pdir = dirs[pid]
        entry = load_entry(pdir, gt)
        if not entry or (entry.get("status", "reviewed") not in USABLE and not args.include_review):
            stats["skipped (GT not usable)"] += 1
            continue
        try:
            variants = P.expand_variants(entry)
        except ValueError as e:
            print(f"  {pid}: bad GT entry ({e})")
            stats["failed"] += 1
            continue
        if not any(e.get("runs") for _, e in variants):
            stats["skipped (GT not usable)"] += 1
            continue
        done += 1
        for vid, ventry in variants:
            name = pid + (f"@{vid}" if vid else "")
            try:
                if args.task == "knobs":
                    r = run_knobs(pdir, pid, papers[pid], args, llm, ventry, vid)
                else:
                    r = run_texts(pdir, pid, papers[pid], ventry, args, llm, vid)
            except Exception as e:
                print(f"  {name}: FAILED ({e})")
                stats["failed"] += 1
                continue
            if isinstance(r, tuple):
                tok += r[1]
                n_calls += r[2] * 2 if len(r) > 2 else (2 if args.model2 else 1)
                print(f"  {name}: ~{r[1]:,} input tokens" + (f", {r[2]} rewrites + distractors" if len(r) > 2 else ""))
                continue
            print(f"  {name}: {r}")
            stats[r.split(" ")[0] if args.task == "knobs" else "done"] += 1
    if args.dry_run:
        print(f"dry run: ~{n_calls} calls, ~{tok:,} input tokens (+ output/reasoning tokens)")
        return
    print(f"{args.task}: " + ", ".join(f"{k}: {v}" for k, v in sorted(stats.items()))
          + f" | API calls {llm.calls} (cached {llm.cached}), tokens in {llm.tokens_in:,}, out {llm.tokens_out:,}")


if __name__ == "__main__":
    main()