#!/usr/bin/env python3
"""
check_leaks.py
--------------
LLM audit of the masked papers produced by prepare_data.py.

For every  <out>/<arxiv_id>/input.tex  it asks the model (default gpt-5.6-sol) to list every
piece of compute information that is still recoverable from the text: hardware type / count /
memory, wall-clock training or inference time, GPU-hours, throughput, cost/energy, and indirect
give-aways (e.g. "effective batch size 3 x 2 x 8 = 48", "$8\\times$[REDACTED]", time-to-accuracy
tables).

Writes
    <out>/<arxiv_id>/leaks.json   per-paper result (cache; reused unless --overwrite)
    <out>/leaks.txt               human-readable list of all leaks, rebuilt from every leaks.json

Usage
    python check_leaks.py                                  # all papers in dataset-tex
    python check_leaks.py --out dataset-tex --workers 4
    python check_leaks.py --ids 2605.28678 2607.15200 --overwrite
    python check_leaks.py --report-only                    # just rebuild leaks.txt from existing leaks.json
"""
import os, re, json, time, argparse, datetime, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

# ----------------------------------------------------------------------------- API config
try:
    import GTX                      # your local config module (API_KEY, BASE_URL, API_VERSION, MODEL)
except ImportError:
    GTX = None

try:
    API_KEY, BASE_URL, API_VERSION, DEFAULT_MODEL = GTX.API_KEY, GTX.BASE_URL, GTX.API_VERSION, GTX.MODEL
except AttributeError:
    API_KEY = os.environ.get("GPT_API_KEY", os.environ.get("AZURE_API_KEY", "2aW3MZPXYYv7mdTraWF9wPaSOBEFLq8MkXbfQP3Oy0fVgd9sTO2fJQQJ99BIACHYHv6XJ3w3AAABACOGOMIM"))
    BASE_URL = os.environ.get("AZURE_API_BASE", os.environ.get("GPT_BASE_URL", "https://ctonpeuaclopenai.openai.azure.com/"))
    API_VERSION = os.environ.get("AZURE_API_VERSION", "2025-03-01-preview")
    MODEL = os.environ.get("GPT_MODEL", "gpt-5.6-sol")

PROMPT_VERSION = "1.0"


def make_client():
    import openai
    if "azure" in BASE_URL.lower() or "/openai/deployments" in BASE_URL:
        return openai.AzureOpenAI(api_key=API_KEY, azure_endpoint=BASE_URL, api_version=API_VERSION)
    return openai.OpenAI(api_key=API_KEY, base_url=BASE_URL or None)


# ----------------------------------------------------------------------------- prompt
SYSTEM_PROMPT = r"""You audit LaTeX papers for COMPUTE LEAKS.

Context: the papers are inputs to a benchmark in which a model must judge whether a paper's method can be
trained on a given GPU within a given time budget. All compute information was supposed to be masked
with the placeholder [REDACTED]. Your job is to find everything the masking missed.

A LEAK is any text from which a reader can recover, directly or with simple arithmetic, any of:
  1. hardware_type   - accelerator model or family (A100, H100, V100, RTX 4090, TPU v4, "Ampere", "NVIDIA GPU" ...)
  2. hardware_count  - number of GPUs/TPUs/nodes ("8 GPUs", "$8\times$[REDACTED]", "4 nodes", "single-GPU", "on one card",
                       world size, --nproc_per_node=8, devices=4)
  3. memory          - accelerator memory (80GB, "40 GB of VRAM", OOM limits tied to a GPU, peak memory usage)
  4. time            - wall-clock training/fine-tuning/inference time ("trains in 18 h", "takes 3 days", "1.2 s/iter",
                       time-to-accuracy numbers, per-epoch time)
  5. gpu_hours       - GPU-hours/days, accelerator-hours, total compute in device-time
  6. throughput      - steps/h, it/s, samples/s, tokens/s, images/s, s/step - anything that, combined with the
                       stated number of steps/epochs, gives the run time
  7. cost_energy     - cloud cost in $, kWh, CO2 estimates that imply compute
  8. indirect        - derivations that reveal one of the above, e.g. "effective batch size 3 x 2 x 8 = 48"
                       (per-device batch x grad-accum x #GPUs), "batch size 32 per GPU, 256 in total",
                       "data-parallel over 8 workers", a table column labelled "Hours to 70% acc.",
                       a [REDACTED] whose surrounding words still give the value away
                       ("$8\times$[REDACTED]", "[REDACTED] (80GB)", "a single [REDACTED]").

NOT leaks (these must stay; do not report them):
  - model size, #parameters, FLOPs/MACs, layers, hidden size, sequence length, resolution
  - dataset size, #epochs, #steps, #iterations, total or per-step batch size on their own, learning rate, optimizer
  - mixed precision / bf16 / gradient checkpointing / FSDP / DeepSpeed / ZeRO mentioned without a device count
  - durations of DATA (e.g. "1000 hours of speech", "3 days of recordings") and human/annotation time
  - compute numbers that clearly describe OTHER papers' models (e.g. "GPT-3 was trained on thousands of GPUs")
  - the [REDACTED] placeholder itself when nothing around it reveals the masked value
  - generic words "GPU"/"accelerator" with no type, count, memory or time attached (report them only if they
    reveal something, e.g. "fits on a single consumer GPU")

Rules:
  - Be exhaustive: check prose, footnotes, captions, tables (header + cells), lists, code/verbatim blocks and appendix.
  - "quote" MUST be copied VERBATIM from the input (exact characters, LaTeX included), and be the shortest
    span that contains the leak (normally one sentence, one table row, or one code line).
    For a table column leak quote the header cell and describe the column in "reveals".
  - "reveals": what a reader learns, concretely (e.g. "8 GPUs", "GPU = NVIDIA A100 80GB",
    "~18.3 h training time (290 steps/h x steps)").
  - "fix": the quote rewritten with the minimal change that removes the leak, using [REDACTED]
    (keep LaTeX valid; for tables, give the fixed cell/row).
  - "severity": "high" if the value is stated or directly computable; "medium" if it needs a reasonable
    assumption; "low" if it only narrows things down (e.g. "consumer GPU").
  - Report each distinct leak once. If there are none, return an empty list.

Return ONLY a JSON object:
{"leaks": [{"quote": "...", "category": "<one of the 8 categories>", "reveals": "...", "fix": "...",
            "severity": "high|medium|low"}]}"""

USER_TMPL = """Paper {pid}{part}. Audit the following input.tex for compute leaks.

<input_tex>
{text}
</input_tex>"""


# ----------------------------------------------------------------------------- helpers
def chunks(text, max_chars):
    """Split at blank lines into pieces of at most ~max_chars (a single huge paragraph stays whole)."""
    if len(text) <= max_chars:
        return [text]
    paras, out, cur = re.split(r"(?<=\n)\n", text), [], ""
    for p in paras:
        if cur and len(cur) + len(p) > max_chars:
            out.append(cur)
            cur = ""
        cur += p + "\n"
    if cur.strip():
        out.append(cur)
    return out


def parse_json(s):
    s = (s or "").strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def _ws(s):
    return re.sub(r"\s+", " ", s).strip()


def locate(quote, text):
    """(verified, line_no) - exact match first, then whitespace-insensitive."""
    q = quote.strip()
    if not q:
        return False, None
    i = text.find(q)
    if i >= 0:
        return True, text.count("\n", 0, i) + 1
    # whitespace-insensitive search: build a regex from the quote's tokens
    toks = [re.escape(t) for t in q.split()]
    if not toks:
        return False, None
    m = re.search(r"\s+".join(toks), text)
    if m:
        return True, text.count("\n", 0, m.start()) + 1
    return False, None


def call_llm(client, model, text, pid, part, opts):
    kwargs = dict(model=model,
                  messages=[{"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": USER_TMPL.format(pid=pid, part=part, text=text)}],
                  max_completion_tokens=opts.max_tokens,
                  response_format={"type": "json_object"})
    if opts.reasoning_effort and opts.reasoning_effort != "none":
        kwargs["reasoning_effort"] = opts.reasoning_effort
    last = None
    for attempt in range(opts.retries):
        try:
            r = client.chat.completions.create(**kwargs)
            content = r.choices[0].message.content
            usage = getattr(r, "usage", None)
            return parse_json(content).get("leaks", []) or [], {
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None)}
        except Exception as e:                      # noqa: BLE001
            last = e
            msg = str(e).lower()
            # deployment does not accept an optional parameter -> drop it and retry immediately
            if "reasoning_effort" in msg and "reasoning_effort" in kwargs:
                kwargs.pop("reasoning_effort")
                continue
            if "response_format" in msg and "response_format" in kwargs:
                kwargs.pop("response_format")
                continue
            time.sleep(min(60, 2 ** attempt * 3))
    raise RuntimeError("LLM call failed after %d attempts: %s" % (opts.retries, last))


def audit_paper(client, pid, out_dir, opts):
    path = os.path.join(out_dir, pid, "input.tex")
    text = open(path, encoding="utf-8").read()
    parts = chunks(text, opts.chunk_chars)
    leaks, usage = [], []
    for k, part_text in enumerate(parts):
        tag = "" if len(parts) == 1 else " (part %d of %d)" % (k + 1, len(parts))
        found, u = call_llm(client, opts.model, part_text, pid, tag, opts)
        usage.append(u)
        leaks += [l for l in found if isinstance(l, dict)]
    # dedupe + verify quotes against the actual file
    seen, clean = set(), []
    for l in leaks:
        q = str(l.get("quote", ""))
        key = _ws(q).lower()
        if not key or key in seen:
            continue
        seen.add(key)
        ok, line = locate(q, text)
        clean.append(dict(quote=q, category=l.get("category", ""), reveals=l.get("reveals", ""),
                          fix=l.get("fix", ""), severity=l.get("severity", ""),
                          line=line, quote_verified=ok))
    rank = {"high": 0, "medium": 1, "low": 2}
    clean.sort(key=lambda l: (l["line"] if l["line"] is not None else 10 ** 9, rank.get(l["severity"], 3)))
    res = dict(paper_id=pid, model=opts.model, prompt_version=PROMPT_VERSION,
               checked_at=datetime.datetime.now().isoformat(timespec="seconds"),
               input_chars=len(text), n_chunks=len(parts), n_leaks=len(clean), leaks=clean, usage=usage)
    with open(os.path.join(out_dir, pid, "leaks.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    return res


# ----------------------------------------------------------------------------- report
def write_report(out_dir, ids, path, model):
    results, missing, failed = [], [], []
    for pid in ids:
        p = os.path.join(out_dir, pid, "leaks.json")
        if os.path.exists(p):
            try:
                results.append(json.load(open(p, encoding="utf-8")))
            except Exception:                       # noqa: BLE001
                failed.append(pid)
        else:
            missing.append(pid)
    leaky = [r for r in results if r["n_leaks"]]
    clean = [r["paper_id"] for r in results if not r["n_leaks"]]
    total = sum(r["n_leaks"] for r in results)
    L = ["# Compute-leak audit of %s/*/input.tex" % out_dir,
         "# model: %s   generated: %s" % (model, datetime.datetime.now().isoformat(timespec="seconds")),
         "# papers checked: %d   with leaks: %d   total leaks: %d   not checked: %d"
         % (len(results), len(leaky), total, len(missing) + len(failed)),
         "# 'UNVERIFIED' = the model's quote was not found verbatim in input.tex (check by hand)", ""]
    for r in leaky:
        L.append("=== %s  (%d leak%s) ===" % (r["paper_id"], r["n_leaks"], "" if r["n_leaks"] == 1 else "s"))
        for i, l in enumerate(r["leaks"], 1):
            where = "line %s" % l["line"] if l["line"] else "line ?"
            flag = "" if l["quote_verified"] else "  UNVERIFIED"
            L.append("[%d] %s | %s | %s%s" % (i, where, l["category"], l["severity"], flag))
            L.append("    quote:   " + _ws(l["quote"]))
            L.append("    reveals: " + _ws(str(l["reveals"])))
            L.append("    fix:     " + _ws(str(l["fix"])))
        L.append("")
    L.append("=== no leaks found (%d) ===" % len(clean))
    L.append(" ".join(clean) if clean else "(none)")
    if missing or failed:
        L += ["", "=== not checked / failed (%d) ===" % (len(missing) + len(failed)), " ".join(missing + failed)]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    return len(results), len(leaky), total


# ----------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset-tex", help="folder produced by prepare_data.py")
    ap.add_argument("--ids", nargs="*", help="only these arxiv ids")
    ap.add_argument("--model", default="gpt-5.6-sol")
    ap.add_argument("--overwrite", action="store_true", help="re-check papers that already have leaks.json")
    ap.add_argument("--workers", type=int, default=16, help="parallel API calls")
    ap.add_argument("--chunk-chars", type=int, default=150_000, help="split longer input.tex into chunks")
    ap.add_argument("--max-tokens", type=int, default=16_000, help="max_completion_tokens (incl. reasoning)")
    ap.add_argument("--reasoning-effort", default="high", help="low|medium|high|none")
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--leaks-file", default="leaks.txt", help="default: <out>/leaks.txt")
    ap.add_argument("--report-only", action="store_true", help="only rebuild leaks.txt from existing leaks.json")
    opts = ap.parse_args()

    ids = opts.ids or sorted(d for d in os.listdir(opts.out)
                             if os.path.isfile(os.path.join(opts.out, d, "input.tex")))
    report = opts.leaks_file or os.path.join(opts.out, "leaks.txt")

    if not opts.report_only:
        todo = [p for p in ids if opts.overwrite or not os.path.exists(os.path.join(opts.out, p, "leaks.json"))]
        print("%d papers, %d to check (%d cached)" % (len(ids), len(todo), len(ids) - len(todo)))
        if todo:
            if not API_KEY:
                raise SystemExit("No API key: set GTX.API_KEY or GPT_API_KEY / AZURE_API_KEY")
            client = make_client()
            try:
                from tqdm import tqdm
                bar = tqdm(total=len(todo))
            except ImportError:
                bar = None
            with ThreadPoolExecutor(max_workers=max(1, opts.workers)) as ex:
                futs = {ex.submit(audit_paper, client, p, opts.out, opts): p for p in todo}
                for fut in as_completed(futs):
                    pid = futs[fut]
                    try:
                        r = fut.result()
                        if r["n_leaks"]:
                            print("  %s: %d leak(s)" % (pid, r["n_leaks"]))
                    except Exception:               # noqa: BLE001
                        print("  %s: FAILED" % pid)
                        traceback.print_exc()
                    if bar:
                        bar.update(1)
            if bar:
                bar.close()

    n, nl, tot = write_report(opts.out, ids, report, opts.model)
    print("Checked %d papers, %d with leaks, %d leaks total -> %s" % (n, nl, tot, report))


if __name__ == "__main__":
    main()