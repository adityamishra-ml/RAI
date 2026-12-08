#!/usr/bin/env python3
"""
fix_leaks.py -- remove the compute leaks that survived redaction in <dataset>/<paper>/input.tex, with the smallest
possible change: an edit may only replace spans of the text with [REDACTED]; nothing else is rewritten.

Loop per paper, until it is clean or --max-rounds is reached:
  1. CHECK   --checker (default gpt-5.4) lists the compute leaks still in input.tex.
             Round 1 can be seeded from an existing check_leaks.py report (--report), which saves one checker call.
  2. FIX     --fixer (default gpt-5.6-sol) answers every leak with edits (old -> new), or declines it with a reason:
             "not_a_leak" (e.g. a training quantity) or "cannot_fix" (only removable by deleting a training quantity).
  3. VERIFY  rules, not the LLM, decide whether an edit is applied. An edit is rejected if
               - `old` does not occur exactly once in input.tex,
               - `new` is not `old` with some spans replaced by [REDACTED] (any other change is refused),
               - a redacted span contains '&', '\\\\', \\begin/\\end, \\cite/\\ref/\\label, a paragraph break,
                 unbalanced braces or '$', or is longer than --max-gap characters,
               - a redacted span removes the value_text of a knobs*.json mention (epochs, steps, batch size,
                 dataset size, ...: the quantities the benchmark perturbs and the evaluated model needs), or cuts
                 across a passage that knobs*.json / compute.json quote.
             Rejected edits go back to the fixer with the reason (--fix-retries times); after that the leak is
             listed as "needs_human".
  4. APPLY   input.tex is rewritten; every quote in knobs*.json and every anchor in compute.json that contains a
             redacted span is rewritten too, so it still occurs exactly once. LLM rewrites in perturb_text*.json
             whose text was touched are marked unverified (rerun `perturb_llm.py texts` afterwards).
  A paper is clean when the checker -- and, unless --no-confirm, the fixer model as a second auditor -- reports no
  leak except those declined with a reason. Declined and needs_human items are listed for a human in the summary.

Files written (in --out-dataset, a copy of --dataset, unless --in-place):
  <paper>/input.tex                    edited text
  <paper>/knobs*.json, compute.json    quotes / anchors kept in step with the text (only if touched)
  <paper>/perturb_text*.json           touched LLM rewrites marked unverified
  <paper>/leakfix/input.orig.tex       the text before the first edit
  <paper>/leakfix/input.diff           unified diff original -> current (review this)
  <paper>/leakfix/state.json           rounds, leaks, fixer answers, applied / rejected edits, waivers
  <out-dataset>/leakfix_summary.txt    per paper: status, edits, remaining / declined leaks
Re-running resumes: papers marked clean are skipped (--force redoes them), LLM answers are cached in
<paper>/llm_cache/ (same prompt + model + effort = no new call).

USAGE (API settings as for perturb_llm.py: GPT_API_KEY / AZURE_API_BASE / AZURE_API_VERSION)
    python fix_leaks.py --dataset dataset-tex --report leaks.txt --dry-run            # plan only, no API
    python fix_leaks.py --dataset dataset-tex --report leaks.txt --papers 2502.18449   # one paper first
    python fix_leaks.py --dataset dataset-tex --report leaks.txt                       # everything
"""
import argparse
import bisect
import difflib
import glob
import json
import os
import re
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perturb as P                      # noqa: E402  (paper discovery)
import perturb_llm as L                  # noqa: E402  (LLM client with retries + cache)

# ---------------------------------------------------------------------------
# API settings (Azure OpenAI) -- environment variables only; never commit keys
# ---------------------------------------------------------------------------
API_KEY = os.environ.get("GPT_API_KEY", os.environ.get("AZURE_API_KEY", "2aW3MZPXYYv7mdTraWF9wPaSOBEFLq8MkXbfQP3Oy0fVgd9sTO2fJQQJ99BIACHYHv6XJ3w3AAABACOGOMIM"))
BASE_URL = os.environ.get("AZURE_API_BASE", os.environ.get("GPT_BASE_URL", "https://ctonpeuaclopenai.openai.azure.com/"))
API_VERSION = os.environ.get("AZURE_API_VERSION", "2025-03-01-preview")

RED = "[REDACTED]"
CATEGORIES = ("time", "gpu_hours", "hardware_type", "hardware_count", "memory", "throughput", "cost_energy",
              "indirect")
SEV = {"low": 0, "medium": 1, "high": 2}

# ---------------------------------------------------------------------------
# Prompts and schemas
# ---------------------------------------------------------------------------
LEAK_DEFINITION = """A COMPUTE LEAK is any text that states, or together with the rest of the paper lets a reader work out or narrow down, the compute the authors used:
- time: wall-clock durations of training, fine-tuning, preprocessing, data generation, evaluation or inference (per run, per epoch, per step, per sample), also vague ones ("multiple days", "within minutes");
- gpu_hours: accelerator-, GPU-, node-, chip- or CPU-hours;
- hardware_type: the accelerator model, family or vendor (A100, RTX, TPU v6e, MI250X, Jetson, ...), also through vendor-only software or interconnects (CUDA, NCCL, NVLink, TensorRT, OptiX) or specification fingerprints (TFLOPS, memory bandwidth, SM counts);
- hardware_count: the number of accelerators, nodes or machines (also "a single", "multi-", "4x");
- memory: accelerator memory size or measured memory use (peak memory, VRAM, "48GB");
- throughput: measured speed (FPS, tokens/s, it/s, samples/s, steps per hour) and speed-up factors of the authors' method;
- cost_energy: money or energy (USD, cloud prices, joules);
- indirect: arithmetic that recovers any of the above (effective batch = per-device batch x accumulation x number of devices; a speed-up factor times a baseline time stated elsewhere).
NOT leaks: the training workload and model facts the task needs -- epochs, steps, iterations, batch sizes, gradient accumulation, dataset sizes, sequence lengths, image resolutions, numbers of runs / seeds / folds, parameter counts, FLOPs or MACs of the model, architecture, optimizer, learning rate, precision, parallelism strategy (DDP, FSDP, ZeRO), library names that do not imply a vendor; text already replaced by [REDACTED] with nothing revealing next to it; numbers about other works that do not reveal the authors' compute."""

CHECK_SYSTEM = f"""You audit a redacted ML paper (LaTeX) for compute leaks. The paper is used in a benchmark in which a model must estimate, from the methodology alone, the compute the authors needed; everything about the compute actually used was meant to be replaced by [REDACTED]. Find what survived.

{LEAK_DEFINITION}

Report every leak once: `quote` = the sentence, clause or table row that contains it, copied exactly from the text (without the line-number prefix); `line` = its line number; `category`; `severity` (high: states the value; medium: a reader can compute or narrow it; low: a vague hint); `reveals` = what it gives away; `fix` = the quote with only the leaking part replaced by [REDACTED]. If there is no leak, return an empty list."""

FIX_SYSTEM = f"""You remove compute leaks from a redacted ML paper (LaTeX) with the SMALLEST possible change.

{LEAK_DEFINITION}

For each numbered leak return one result:
- status "fixed" with `edits`: each edit is (`old`, `new`). `old` is copied VERBATIM from the EXCERPT (without the line-number prefixes) and must occur exactly once in the whole paper -- one sentence, clause or table row is usually right. `new` is `old` with ONLY the leaking spans replaced by [REDACTED]; every other character stays exactly as it is: no rephrasing, no deleted or added words, no changed punctuation.
  Redact the value with its unit ("takes 20 h" -> "takes [REDACTED]", "4 [REDACTED]" -> "[REDACTED] [REDACTED]"). In tables redact inside cells and never remove '&', '\\\\', braces or '$'. Never touch \\cite, \\ref or \\label.
- status "covered" with no edits: the leak is removed by an edit you listed under another leak (use this when several leaks sit in the same sentence or row: put ONE edit under the first of them).
- status "not_a_leak": the item does not fit the definition above (e.g. it is a training quantity); say why.
- status "cannot_fix": the leak can only be removed by deleting a training quantity listed under MUST STAY or one the task needs (e.g. an effective batch size that reveals the device count); say why. Do not redact such quantities.
`reason`: one short sentence."""

LEAK_ITEM = {"type": "object", "additionalProperties": False,
             "required": ["line", "quote", "category", "severity", "reveals", "fix"],
             "properties": {"line": {"type": ["integer", "null"]}, "quote": {"type": "string"},
                            "category": {"type": "string", "enum": list(CATEGORIES)},
                            "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                            "reveals": {"type": "string"}, "fix": {"type": "string"}}}
CHECK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["leaks"],
                "properties": {"leaks": {"type": "array", "items": LEAK_ITEM}}}
EDIT_ITEM = {"type": "object", "additionalProperties": False, "required": ["old", "new"],
             "properties": {"old": {"type": "string"}, "new": {"type": "string"}}}
FIX_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["results"],
              "properties": {"results": {"type": "array", "items": {
                  "type": "object", "additionalProperties": False, "required": ["leak", "status", "reason", "edits"],
                  "properties": {"leak": {"type": "integer"},
                                 "status": {"type": "string",
                                            "enum": ["fixed", "covered", "not_a_leak", "cannot_fix"]},
                                 "reason": {"type": "string"},
                                 "edits": {"type": "array", "items": EDIT_ITEM}}}}}}


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def flex(s: str) -> str:
    """Regex that matches s with any run of whitespace in place of each whitespace run."""
    return r"\s+".join(map(re.escape, s.split()))


def find_unique(tex: str, s: str):
    """(start, end) of s in tex if it occurs exactly once (whitespace-flexible), else None."""
    if not s or not s.strip():
        return None
    if tex.count(s) == 1:
        i = tex.find(s)
        return i, i + len(s)
    ms = list(re.finditer(flex(s), tex))
    return (ms[0].start(), ms[0].end()) if len(ms) == 1 else None


def count_flex(tex: str, s: str) -> int:
    return len(re.findall(flex(s), tex)) if s and s.split() else 0


PREFIX_RE = re.compile(r"^[ \t]*\d+\| ?", re.M)


def strip_prefix(s: str) -> str:
    """Remove 'NNN| ' line prefixes if the model copied them."""
    lines = [x for x in (s or "").split("\n") if x.strip()]
    if lines and all(re.match(r"^[ \t]*\d+\| ?", x) for x in lines):
        return PREFIX_RE.sub("", s)
    return s or ""


def line_starts(tex: str) -> list:
    return [0] + [m.end() for m in re.finditer("\n", tex)]


def line_of(starts: list, pos: int) -> int:
    return bisect.bisect_right(starts, pos)                 # 1-based


def numbered(tex: str, lo: int = 1, hi: int = None) -> str:
    lines = tex.split("\n")
    hi = min(hi or len(lines), len(lines))
    return "\n".join(f"{i}| {lines[i - 1]}" for i in range(max(1, lo), hi + 1))


def redaction_gaps(raw: str, new: str):
    """Spans of raw that new replaces by [REDACTED], if new is raw with spans replaced by [REDACTED] and nothing
    else changed (whitespace runs may differ). None otherwise."""
    parts = new.split(RED)
    if len(parts) == 1:
        return None
    pats = ["".join(r"\s+" if t.isspace() else re.escape(t) for t in re.split(r"(\s+)", p) if t) for p in parts]
    try:
        m = re.fullmatch("(.+?)".join(pats), raw, re.S)
    except re.error:
        return None
    if not m:
        return None
    return [(m.start(i), m.end(i)) for i in range(1, (m.lastindex or 0) + 1)]


def gap_problem(g: str, max_gap: int):
    if not g.strip():
        return "it redacts only whitespace"
    checks = ((r"(?<!\\)&", "a table cell separator '&'"), (r"\\\\", "a row break '\\\\'"),
              (r"\\begin\{|\\end\{", "\\begin / \\end"), (r"\n[ \t]*\n", "a paragraph break"),
              (r"\\(?:[a-zA-Z]*cite[a-zA-Z]*|ref|eqref|cref|Cref|label)\b", "a citation / reference / label"))
    for rx, what in checks:
        if re.search(rx, g):
            return f"the redacted span {g[:80]!r} contains {what}"
    if g.count("{") != g.count("}"):
        return f"the redacted span {g[:80]!r} has unbalanced braces"
    if len(re.findall(r"(?<!\\)\$", g)) % 2:
        return f"the redacted span {g[:80]!r} has an unbalanced '$'"
    if len(g) > max_gap:
        return f"the redacted span is {len(g)} characters long (max {max_gap}): redact only the leaking part"
    return None


def apply_spans(tex: str, spans: list):
    out, pos = [], 0
    for s, e in sorted(spans):
        out += [tex[pos:s], RED]
        pos = e
    out.append(tex[pos:])
    deltas = [(e, len(RED) - (e - s)) for s, e in sorted(spans)]
    return "".join(out), (lambda p: p + sum(d for e, d in deltas if e <= p))


TABLE_ENV = re.compile(r"\\begin\{(table\*?|tabular\*?|tabularx|tabulary|longtable|array)\}")


def enclosing_env(tex: str, a: int, b: int, cap: int):
    """Largest table-like environment around [a, b) that is at most cap characters long."""
    best = None
    for m in TABLE_ENV.finditer(tex, max(0, a - 4 * cap), a + 1):
        end = tex.find("\\end{" + m.group(1) + "}", m.start())
        if end >= b and end + 20 - m.start() <= cap and (best is None or m.start() < best[0]):
            best = (m.start(), end + len(m.group(1)) + 6)
    return best


# ---------------------------------------------------------------------------
# Regions of the text that other files rely on
# ---------------------------------------------------------------------------
class Region:
    """kind: value (never redacted) | quote (may be redacted inside, never across; text written back) |
    soft (an LLM rewrite anchor; touched -> marked unverified) | mark (waiver / fix history, only tracked)."""

    def __init__(self, a, b, kind, label="", setter=None, path=None, **extra):
        self.a, self.b, self.kind, self.label, self.setter, self.path = a, b, kind, label, setter, path
        self.__dict__.update(extra)


def _set(obj, key):
    return lambda txt: obj.__setitem__(key, txt)


def compute_anchor_slots(entry: dict) -> list:
    out = []

    def visit(e):
        if isinstance(e.get("insert_after"), str):
            out.append((e, "insert_after"))
        alts = e.get("insert_after_alternatives") or []
        out.extend((alts, i) for i, x in enumerate(alts) if isinstance(x, str))
        for sp in e.get("specs") or []:
            for c in sp.get("choices", []):
                for ed in c.get("edits", []):
                    out.extend((ed, k) for k in ("old", "anchor", "start", "end") if isinstance(ed.get(k), str))
    visit(entry)
    for v in entry.get("variants") or []:
        visit(v)
    return out


class PaperState:
    def __init__(self, pid: str, pdir: str, args):
        self.pid, self.pdir, self.args = pid, pdir, args
        self.tex_path = os.path.join(pdir, "input.tex")
        with open(self.tex_path, encoding="utf-8") as f:
            self.tex = f.read()
        self.sdir = os.path.join(pdir, "leakfix")
        os.makedirs(self.sdir, exist_ok=True)
        self.orig_path = os.path.join(self.sdir, "input.orig.tex")
        if not os.path.isfile(self.orig_path):
            shutil.copyfile(self.tex_path, self.orig_path)
        self.state_path = os.path.join(self.sdir, "state.json")
        self.log = P.load_json(self.state_path) or {"paper_id": pid, "status": "new", "rounds": [], "edits": [],
                                                    "waivers": [], "history": [], "touched_rewrites": []}
        self.docs, self.dirty, self.regions = {}, set(), []
        self._build_regions()

    # -- regions ------------------------------------------------------------
    def _doc(self, path):
        if path not in self.docs:
            self.docs[path] = P.load_json(path)
        return self.docs[path]

    def _add_quote(self, text, path, setter, label):
        loc = find_unique(self.tex, text)
        if loc:
            self.regions.append(Region(loc[0], loc[1], "quote", label, setter, path))
        return loc

    def _build_regions(self):
        tex = self.tex
        for path in sorted(glob.glob(os.path.join(self.pdir, "knobs*.json"))):
            d = self._doc(path)
            if not d:
                continue
            name = os.path.basename(path)
            for kind, k in (d.get("knobs") or {}).items():
                for m in k.get("mentions", []):
                    loc = self._add_quote(m.get("quote", ""), path, _set(m, "quote"), f"{name} {kind} quote")
                    vt = m.get("value_text") or ""
                    if loc and vt:
                        i = tex[loc[0]:loc[1]].find(vt)
                        if i >= 0:
                            self.regions.append(Region(loc[0] + i, loc[0] + i + len(vt), "value",
                                                       f"the {kind} value {vt!r} ({name})"))
            for f in ("init_quote", "parallelism_quote"):
                if isinstance(d.get(f), str):
                    self._add_quote(d[f], path, _set(d, f), f"{name} {f}")
            for f in ("finetune_quotes", "architecture_quotes"):
                for i, q in enumerate(d.get(f) or []):
                    self._add_quote(q, path, _set(d[f], i), f"{name} {f}")
        cpath = os.path.join(self.pdir, "compute.json")
        c = self._doc(cpath) if os.path.isfile(cpath) else None
        if c:
            for obj, key in compute_anchor_slots(c):
                self._add_quote(obj[key], cpath, _set(obj, key), f"compute.json {key}")
        for path in sorted(glob.glob(os.path.join(self.pdir, "perturb_text*.json"))):
            d = self._doc(path)
            if not d:
                continue
            items = list((d.get("rewrites") or {}).items()) + [(x.get("key"), x) for x in d.get("distractors", [])]
            for key, rec in items:
                for e in rec.get("edits", []):
                    loc = find_unique(tex, e.get("old", ""))
                    if loc:
                        self.regions.append(Region(loc[0], loc[1], "soft", f"{os.path.basename(path)} {key}",
                                                   path=path, rec=rec, key=key))
        for w in self.log["waivers"]:                        # resume: re-locate waivers / fix history
            loc = find_unique(tex, w.get("text", "")) or locate(tex, w.get("quote"), w.get("line"))[0]
            if loc:
                self.regions.append(Region(loc[0], loc[1], "mark", "waiver", ref=w))
        for h in self.log["history"]:
            loc = find_unique(tex, h.get("text", ""))
            if loc:
                self.regions.append(Region(loc[0], loc[1], "mark", "history", ref=h))

    def protected_in(self, a: int, b: int) -> list:
        return [r for r in self.regions if r.kind == "value" and r.a < b and r.b > a]

    # -- edits ----------------------------------------------------------------
    def try_edit(self, old: str, new: str):
        """-> (ok, reason, plan). Rules only; nothing is changed."""
        old, new = strip_prefix(old).strip(), strip_prefix(new).strip()
        loc = find_unique(self.tex, old)
        if loc is None:
            n = count_flex(self.tex, old)
            return False, (f"`old` occurs {n} times in input.tex; it must occur exactly once (copy it verbatim and "
                           f"include more context)" if n else "`old` was not found verbatim in input.tex"), None
        raw = self.tex[loc[0]:loc[1]]
        gaps = redaction_gaps(raw, new)
        if gaps is None:
            return False, ("`new` must be `old` with some spans replaced by [REDACTED] and every other character "
                           "unchanged"), None
        spans = []
        for s, e in gaps:
            g = raw[s:e]
            if g.strip() == RED:
                continue
            prob = gap_problem(g, self.args.max_gap)
            if prob:
                return False, prob, None
            spans.append((loc[0] + s, loc[0] + e))
        if not spans:
            return False, "the edit changes nothing", None
        for r in self.regions:
            for s, e in spans:
                if not (s < r.b and e > r.a):
                    continue
                if r.kind == "value":
                    return False, (f"the span {self.tex[s:e]!r} removes {r.label}, a training quantity the benchmark "
                                   f"uses: keep it (answer cannot_fix if the leak needs it removed)"), None
                if r.kind == "quote" and not (s >= r.a and e <= r.b):
                    return False, (f"the span {self.tex[s:e]!r} cuts across a passage quoted in {r.label} "
                                   f"({self.tex[r.a:r.b][:70]!r}...): redact only inside it"), None
        new_tex, shift = apply_spans(self.tex, spans)
        for r in self.regions:
            if r.kind == "quote" and any(s >= r.a and e <= r.b for s, e in spans):
                q = new_tex[shift(r.a):shift(r.b)]
                if new_tex.count(q) != 1:
                    return False, f"after the edit the passage quoted in {r.label} would no longer be unique", None
        return True, None, (spans, new_tex, shift, loc, raw)

    def commit(self, plan, info: dict):
        spans, new_tex, shift, loc, raw = plan
        keep = []
        for r in self.regions:
            touched = any(s < r.b and e > r.a for s, e in spans)
            r.a, r.b = shift(r.a), shift(r.b)
            if touched and r.kind == "quote":
                r.setter(new_tex[r.a:r.b])
                self.dirty.add(r.path)
            elif touched and r.kind == "soft":
                r.rec["verified"] = False
                r.rec["reviewed"] = False
                r.rec.setdefault("failed", []).append("input.tex changed by fix_leaks.py: rerun perturb_llm.py texts")
                self.dirty.add(r.path)
                self.log["touched_rewrites"].append(r.label)
                continue                                      # anchor gone: stop tracking it
            keep.append(r)
        self.regions = keep
        new_raw = new_tex[shift(loc[0]):shift(loc[1])]
        self.tex = new_tex
        self.log["edits"].append({**info, "line": line_of(line_starts(new_tex), shift(loc[0])),
                                  "old": raw, "new": new_raw})

    # -- waivers / history ----------------------------------------------------
    def waiver_for(self, region, quote: str):
        nq = norm(quote)
        for r in self.regions:
            if r.kind != "mark" or r.label != "waiver":
                continue
            if region:
                ov = min(region[1], r.b) - max(region[0], r.a)
                if ov > 0 and ov >= 0.5 * min(region[1] - region[0], r.b - r.a):
                    return r.ref
            wq = norm(r.ref.get("quote"))
            if len(nq) >= 12 and wq and (nq in wq or wq in nq):
                return r.ref
        return None

    def add_waiver(self, leak: dict, kind: str, reason: str, rnd: int):
        w = {"kind": kind, "reason": reason, "round": rnd, "category": leak.get("category"),
             "severity": leak.get("severity"), "quote": leak.get("quote", ""), "reveals": leak.get("reveals", ""),
             "line": leak.get("line"), "text": ""}
        if leak.get("region"):
            a, b = leak["region"]
            w["text"] = self.tex[a:b]
            self.regions.append(Region(a, b, "mark", "waiver", ref=w))
        self.log["waivers"].append(w)

    def note_fix(self, leak: dict) -> int:
        """Count how often the same place was 'fixed'; returns the count after this attempt."""
        if not leak.get("region"):
            return 1
        a, b = leak["region"]
        for r in self.regions:
            if r.kind == "mark" and r.label == "history" and r.a < b and r.b > a:
                r.ref["count"] += 1
                return r.ref["count"]
        h = {"text": self.tex[a:b], "count": 1}
        self.log["history"].append(h)
        self.regions.append(Region(a, b, "mark", "history", ref=h))
        return 1

    def history_count(self, region) -> int:
        if not region:
            return 0
        return max([r.ref["count"] for r in self.regions if r.kind == "mark" and r.label == "history"
                    and r.a < region[1] and r.b > region[0]] or [0])

    # -- persistence ----------------------------------------------------------
    def save(self):
        for path in self.dirty:
            L.write_json(path, self.docs[path])
        self.dirty.clear()
        with open(self.tex_path, "w", encoding="utf-8") as f:
            f.write(self.tex)
        with open(self.orig_path, encoding="utf-8") as f:
            orig = f.read()
        diff = difflib.unified_diff(orig.splitlines(keepends=True), self.tex.splitlines(keepends=True),
                                    "input.orig.tex", "input.tex", n=0)
        with open(os.path.join(self.sdir, "input.diff"), "w", encoding="utf-8") as f:
            f.writelines(diff)
        L.write_json(self.state_path, self.log)


# ---------------------------------------------------------------------------
# Locating leaks
# ---------------------------------------------------------------------------
def locate(tex: str, quote: str, line):
    """-> ((start, end) or None, verified). Prefers the occurrence nearest to `line`."""
    starts = line_starts(tex)
    q = strip_prefix(quote or "").strip()
    if q and q.split():
        hits = [(m.start(), m.end()) for m in re.finditer(flex(q), tex)]
        if hits:
            if len(hits) == 1 or not line:
                return hits[0], True
            ref = starts[min(max(int(line), 1), len(starts)) - 1]
            return min(hits, key=lambda h: abs(h[0] - ref)), True
    if line and 1 <= int(line) <= len(starts):
        a = starts[int(line) - 1]
        b = starts[int(line)] - 1 if int(line) < len(starts) else len(tex)
        return (a, b), False
    return None, False


def prepare(st: PaperState, leaks: list, args, rnd: int) -> tuple:
    """Locate leaks, drop below --min-severity, empty quotes and declined (waived) ones; leaks fixed
    --max-attempts times already become needs_human. -> (to fix, dropped as waived)"""
    out, waived = [], 0
    for lk in leaks:
        lk = dict(lk)
        lk["quote"] = strip_prefix(lk.get("quote", "")).strip()
        if SEV.get(lk.get("severity"), 2) < SEV[args.min_severity]:
            continue
        if not re.search(r"[A-Za-z0-9]", lk["quote"].replace(RED, "")) and not lk.get("line"):
            continue
        lk["region"], lk["verified"] = locate(st.tex, lk["quote"], lk.get("line"))
        if lk["region"]:
            lk["line"] = line_of(line_starts(st.tex), lk["region"][0])
        if st.waiver_for(lk["region"], lk["quote"]):
            waived += 1
            continue
        if st.history_count(lk["region"]) >= args.max_attempts:
            st.add_waiver(lk, "needs_human", f"reported again after {args.max_attempts} fixes at the same place", rnd)
            continue
        out.append(lk)
    return out, waived


# ---------------------------------------------------------------------------
# Checker and fixer calls
# ---------------------------------------------------------------------------
def check_chunks(tex: str, max_chars: int) -> list:
    lines = tex.split("\n")
    if len(tex) <= max_chars:
        return [(1, len(lines))]
    out, lo, size = [], 1, 0
    for i, ln in enumerate(lines, 1):
        if size + len(ln) > max_chars and i > lo:
            out.append((lo, i - 1))
            lo, size = i, 0
        size += len(ln) + 1
    out.append((lo, len(lines)))
    return out


def run_check(st: PaperState, llm, model: str, name: str, args) -> list:
    acc = ""
    ws = st.log["waivers"]
    if ws:
        acc = ("\n\nALREADY REVIEWED by the editors (do not report these again):\n"
               + "\n".join(f"- line {w.get('line')}: {w.get('quote', '')[:200]!r} -- {w.get('reason', '')[:160]}"
                           for w in ws))
    chunks = check_chunks(st.tex, args.max_check_chars)
    leaks = []
    for i, (lo, hi) in enumerate(chunks):
        head = f"PAPER {st.pid}" + (f" (part {i + 1} of {len(chunks)}: lines {lo}-{hi})" if len(chunks) > 1 else "")
        user = (f"{head}\nEach line starts with its line number and '| ', which is not part of the text.\n"
                f"<<<\n{numbered(st.tex, lo, hi)}\n>>>{acc}")
        leaks += llm.json(st.pdir, model, CHECK_SYSTEM, user, CHECK_SCHEMA, name).get("leaks", [])
    return leaks


def windows(st: PaperState, leaks: list, args) -> list:
    """Group leaks whose excerpts overlap: [(lo_line, hi_line, [leaks])]."""
    starts, n = line_starts(st.tex), st.tex.count("\n") + 1
    spans = []
    for lk in leaks:
        a, b = lk["region"] or (0, 0)
        env = enclosing_env(st.tex, a, b, args.max_window_chars) if lk["region"] else None
        if env:
            lo, hi = line_of(starts, env[0]), line_of(starts, env[1])
        elif lk["region"]:
            lo, hi = max(1, line_of(starts, a) - args.context), min(n, line_of(starts, b) + args.context)
        else:
            lo, hi = 1, min(n, 40)
        spans.append([lo, hi, [lk]])
    spans.sort(key=lambda x: (x[0], x[1]))
    merged = []
    for lo, hi, lks in spans:
        if merged and lo <= merged[-1][1] + 1 and max(hi, merged[-1][1]) - merged[-1][0] < 400:
            merged[-1][1] = max(merged[-1][1], hi)
            merged[-1][2] += lks
        else:
            merged.append([lo, hi, lks])
    return merged


def fix_prompt(st: PaperState, lo: int, hi: int, leaks: list, feedback: str = "") -> str:
    starts = line_starts(st.tex)
    items = []
    for i, lk in enumerate(leaks, 1):
        items.append(f"[{i}] line {lk.get('line')} | {lk.get('category')} | {lk.get('severity')}"
                     + ("" if lk.get("verified") else " | quote not found verbatim")
                     + f"\n    quote:   {lk.get('quote', '')}\n    reveals: {lk.get('reveals', '')}"
                     + (f"\n    auditor's suggested fix (may redact more than needed): {lk['fix']}"
                        if lk.get("fix") else ""))
    a = starts[lo - 1]
    b = starts[hi] if hi < len(starts) else len(st.tex)
    keep = sorted({(line_of(starts, r.a), st.tex[r.a:r.b], r.label) for r in st.protected_in(a, b)})
    must = ("\n\nMUST STAY (training quantities the benchmark uses; never redact them):\n"
            + "\n".join(f"- line {ln}: {t!r} -- {lab}" for ln, t, lab in keep)) if keep else ""
    return (f"PAPER {st.pid}\n\nLEAKS TO FIX\n" + "\n".join(items) + must
            + f"\n\nEXCERPT: lines {lo}-{hi} of input.tex (each line starts with its number and '| ', which is not "
              f"part of the text)\n<<<\n{numbered(st.tex, lo, hi)}\n>>>" + feedback)


def run_fix(st: PaperState, leaks: list, llm, args, rnd: int, rlog: dict):
    for lo, hi, group in windows(st, leaks, args):
        todo, feedback = group, ""
        for attempt in range(args.fix_retries + 1):
            ans = llm.json(st.pdir, args.fixer, FIX_SYSTEM, fix_prompt(st, lo, hi, todo, feedback), FIX_SCHEMA,
                           "leakfix")
            by_id = {}
            for r in ans.get("results", []):
                if isinstance(r.get("leak"), int) and 1 <= r["leak"] <= len(todo):
                    by_id.setdefault(r["leak"], r)
            failed = []
            for i, lk in enumerate(todo, 1):
                r = by_id.get(i)
                entry = {"round": rnd, "attempt": attempt + 1, "quote": lk.get("quote", "")[:300],
                         "category": lk.get("category"), "status": r and r.get("status"),
                         "reason": r and r.get("reason")}
                rlog["fixer"].append(entry)
                if r is None:
                    failed.append((lk, None, "no answer was given for this leak"))
                    continue
                if r["status"] in ("not_a_leak", "cannot_fix"):
                    st.add_waiver(lk, r["status"], r.get("reason", ""), rnd)
                    continue
                if r["status"] == "covered" or not r.get("edits"):
                    continue
                st.note_fix(lk)
                for ed in r["edits"]:
                    ok, why, plan = st.try_edit(ed.get("old", ""), ed.get("new", ""))
                    if ok:
                        st.commit(plan, {"round": rnd, "category": lk.get("category"),
                                         "leak": lk.get("quote", "")[:200]})
                        rlog["applied"] += 1
                    else:
                        failed.append((lk, ed, why))
                        rlog["rejected"].append({"quote": lk.get("quote", "")[:200], "old": ed.get("old", "")[:300],
                                                 "new": ed.get("new", "")[:300], "why": why})
            if not failed:
                break
            if attempt == args.fix_retries:
                for lk, ed, why in failed:
                    st.add_waiver(lk, "needs_human", f"no acceptable edit after {args.fix_retries + 1} tries: {why}",
                                  rnd)
                break
            seen, todo, lines = set(), [], []
            for lk, ed, why in failed:
                if id(lk) not in seen:
                    seen.add(id(lk))
                    todo.append(lk)
                lines.append(f"- leak {todo.index(lk) + 1}: "
                             + (f"edit old={ed.get('old', '')[:300]!r} new={ed.get('new', '')[:300]!r} -> " if ed
                                else "") + why)
            for lk in todo:                                    # the text may have changed: re-locate
                lk["region"], lk["verified"] = locate(st.tex, lk["quote"], lk.get("line"))
            feedback = ("\n\nYOUR PREVIOUS ANSWER FOR THESE LEAKS WAS REJECTED (other edits were applied; the excerpt "
                        "above is the current text):\n" + "\n".join(lines) + "\nAnswer again for these leaks.")


# ---------------------------------------------------------------------------
# One paper
# ---------------------------------------------------------------------------
def process_paper(pid: str, pdir: str, seed: list, llm_fix, llm_check, args) -> dict:
    st = PaperState(pid, pdir, args)
    log = st.log
    if log["status"] in ("clean", "clean_with_waivers") and not args.force:
        return summary_of(st, last=[])
    log["status"], last = "running", []
    try:
        while len(log["rounds"]) < args.max_rounds:
            rnd = len(log["rounds"]) + 1
            rlog = {"round": rnd, "source": None, "found": 0, "to_fix": 0, "applied": 0, "rejected": [],
                    "fixer": []}
            if seed and not log.get("seed_used"):
                raw, rlog["source"] = seed, "report"
                log["seed_used"] = True
            else:
                raw, rlog["source"] = run_check(st, llm_check, args.checker, "leakcheck", args), args.checker
            leaks, _ = prepare(st, raw, args, rnd)
            if not leaks and args.confirm:
                raw = run_check(st, llm_check, args.fixer, "leakconfirm", args)
                rlog["source"] += f" + confirm {args.fixer}"
                leaks, _ = prepare(st, raw, args, rnd)
            rlog["found"], rlog["to_fix"], last = len(raw), len(leaks), leaks
            if not leaks:
                log["rounds"].append(rlog)
                log["status"] = "clean" if not log["waivers"] else "clean_with_waivers"
                break
            n_edits, n_waivers = len(log["edits"]), len(log["waivers"])
            run_fix(st, leaks, llm_fix, args, rnd, rlog)
            log["rounds"].append(rlog)
            st.save()
            if len(log["edits"]) == n_edits and len(log["waivers"]) == n_waivers:
                log["status"] = "stalled"
                break
        else:
            log["status"] = "max_rounds"
    except Exception as e:                                     # keep what was done; a rerun resumes
        log["status"], log["error"] = "error", f"{type(e).__name__}: {e}"
    st.save()
    return summary_of(st, last if log["status"] not in ("clean", "clean_with_waivers") else [])


def summary_of(st: PaperState, last: list) -> dict:
    log = st.log
    return {"paper_id": st.pid, "status": log["status"], "rounds": len(log["rounds"]), "edits": log["edits"],
            "waivers": log["waivers"], "remaining": last, "error": log.get("error"),
            "touched_rewrites": sorted(set(log.get("touched_rewrites", [])))}


# ---------------------------------------------------------------------------
# Report from check_leaks.py (seed for round 1)
# ---------------------------------------------------------------------------
HDR_RE = re.compile(r"^===\s+(\S+)\s+\(\d+\s+leaks?\)\s+===")
ITEM_RE = re.compile(r"^\[(\d+)\]\s+line\s+(\S+)\s*\|\s*([\w-]+)\s*\|\s*([\w-]+)(.*)$")
FIELD_RE = re.compile(r"^\s{2,}(quote|reveals|fix):\s?(.*)$")


def parse_report(path: str) -> dict:
    out, pid, cur, field = {}, None, None, None
    with open(path, encoding="utf-8") as f:
        for line in f.read().split("\n"):
            m = HDR_RE.match(line)
            if m:
                pid, cur, field = m.group(1), None, None
                out.setdefault(pid, [])
                continue
            if line.startswith("==="):
                pid = None
                continue
            if pid is None:
                continue
            m = ITEM_RE.match(line)
            if m:
                cur = {"line": int(m.group(2)) if m.group(2).isdigit() else None, "category": m.group(3),
                       "severity": m.group(4).lower(), "quote": "", "reveals": "", "fix": ""}
                out[pid].append(cur)
                field = None
                continue
            m = FIELD_RE.match(line)
            if m and cur is not None:
                field = m.group(1)
                cur[field] = m.group(2).strip()
                continue
            if cur is not None and field and line.strip():
                cur[field] += "\n" + line.strip()
    return out


# ---------------------------------------------------------------------------
def write_summary(path: str, sums: list, args):
    from collections import Counter
    c = Counter(s["status"] for s in sums)
    lines = [f"# fix_leaks.py   fixer: {args.fixer}   checker: {args.checker}   confirm: {args.confirm}",
             f"# papers: {len(sums)}   " + "   ".join(f"{k}: {v}" for k, v in sorted(c.items())),
             f"# edits: {sum(len(s['edits']) for s in sums)}   declined / needs_human: "
             f"{sum(len(s['waivers']) for s in sums)}", ""]
    for s in sorted(sums, key=lambda x: x["paper_id"]):
        lines.append(f"=== {s['paper_id']}  {s['status']}  (rounds {s['rounds']}, edits {len(s['edits'])}, "
                     f"declined {len(s['waivers'])}) ===")
        if s.get("error"):
            lines.append(f"  ERROR: {s['error']}")
        for e in s["edits"]:
            lines.append(f"  [edit] line {e['line']} | {e.get('category')}\n      - {e['old'][:300]}\n"
                         f"      + {e['new'][:300]}")
        for w in s["waivers"]:
            lines.append(f"  [{w['kind']}] line {w.get('line')} | {w.get('category')} | {w.get('severity')}\n"
                         f"      quote:  {w.get('quote', '')[:300]}\n      reason: {w.get('reason', '')[:300]}")
        for lk in s["remaining"]:
            lines.append(f"  [remaining] line {lk.get('line')} | {lk.get('category')} | {lk.get('severity')}\n"
                         f"      quote:  {lk.get('quote', '')[:300]}\n      reveals: {lk.get('reveals', '')[:300]}")
        if s["touched_rewrites"]:
            lines.append(f"  LLM rewrites marked unverified: {', '.join(s['touched_rewrites'])}")
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="Remove compute leaks from input.tex (fixer LLM + checker LLM loop).")
    ap.add_argument("--dataset", default="/home/aditya.m11/tcs/p1_rai/code/dataset-tex", help="root with <paper>/input.tex")
    ap.add_argument("--out-dataset", default="/home/aditya.m11/tcs/p1_rai/code/dataset-tex-fixed", help="edited copy (default: <dataset>-leakfixed)")
    ap.add_argument("--in-place", action="store_true", help="edit --dataset itself (originals kept in leakfix/)")
    ap.add_argument("--report", default="/home/aditya.m11/tcs/p1_rai/code/leaks.txt", help="check_leaks.py report: seeds round 1 of each paper")
    ap.add_argument("--papers", nargs="*", help="only these paper ids")
    ap.add_argument("--only-reported", action="store_true", help="only papers the report lists with leaks")
    ap.add_argument("--fixer", default="gpt-5.6-sol")
    ap.add_argument("--checker", default="gpt-5.4")
    ap.add_argument("--no-confirm", dest="confirm", action="store_false",
                    help="clean as soon as --checker finds nothing (default: the fixer model must also find nothing)")
    ap.add_argument("--max-rounds", type=int, default=6)
    ap.add_argument("--fix-retries", type=int, default=2, help="re-asks for rejected edits within a round")
    ap.add_argument("--max-attempts", type=int, default=3, help="fixes at the same place before needs_human")
    ap.add_argument("--min-severity", choices=("low", "medium", "high"), default="low")
    ap.add_argument("--effort-fix", choices=("none", "low", "medium", "high"), default="high")
    ap.add_argument("--effort-check", choices=("none", "low", "medium", "high"), default="high")
    ap.add_argument("--provider", choices=("azure", "openai"), default="azure")
    ap.add_argument("--context", type=int, default=6, help="lines of context around a leak for the fixer")
    ap.add_argument("--max-window-chars", type=int, default=12000)
    ap.add_argument("--max-check-chars", type=int, default=400_000, help="longer papers are checked in parts")
    ap.add_argument("--max-gap", type=int, default=400, help="longest span one [REDACTED] may replace")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="also redo papers marked clean")
    ap.add_argument("--offline", action="store_true", help="cached LLM answers only")
    ap.add_argument("--refresh", action="store_true", help="ignore cached LLM answers")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    report = parse_report(args.report) if args.report else {}
    if args.in_place:
        work = args.dataset
    else:
        work = args.out_dataset or args.dataset.rstrip("/") + "-leakfixed"
        if not os.path.isdir(work):
            if args.dry_run:
                work = args.dataset
            else:
                shutil.copytree(args.dataset, work)
                print(f"copied {args.dataset} -> {work} (edits go there)")
    dirs = P.find_paper_dirs(work)
    pids = sorted(dirs)
    if args.papers:
        pids = [p for p in pids if p in set(args.papers)]
    if args.only_reported:
        pids = [p for p in pids if report.get(p)]
    missing = sorted(set(report) - set(dirs))
    if missing:
        print(f"report lists papers not in the dataset (ignored): {', '.join(missing)}")
    n_seed = sum(len(report.get(p, [])) for p in pids)
    print(f"{len(pids)} papers, {n_seed} seeded leaks from the report, fixer {args.fixer}, checker {args.checker}"
          f"{' + confirm by the fixer model' if args.confirm else ''}")
    if args.dry_run:
        for p in pids:
            print(f"  {p}: {len(report.get(p, []))} seeded leaks, {len(open(os.path.join(dirs[p], 'input.tex'), encoding='utf-8').read()):,} chars")
        return

    ns = lambda eff: SimpleNamespace(provider=args.provider, effort=eff, refresh=args.refresh, offline=args.offline)
    llm_fix, llm_check = L.LLM(ns(args.effort_fix)), L.LLM(ns(args.effort_check))
    sums, lock = [], threading.Lock()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_paper, p, dirs[p], report.get(p, []), llm_fix, llm_check, args): p for p in pids}
        for fu in as_completed(futs):
            s = fu.result()
            with lock:
                sums.append(s)
            print(f"  {s['paper_id']}: {s['status']} (rounds {s['rounds']}, edits {len(s['edits'])}, "
                  f"declined {len(s['waivers'])}, remaining {len(s['remaining'])})"
                  + (f" ERROR {s['error']}" if s.get("error") else ""))
    out = os.path.join(work, "leakfix_summary.txt")
    write_summary(out, sums, args)
    calls = llm_fix.calls + llm_check.calls
    print(f"summary -> {out}\nAPI calls {calls} (cached {llm_fix.cached + llm_check.cached}), tokens in "
          f"{llm_fix.tokens_in + llm_check.tokens_in:,}, out {llm_fix.tokens_out + llm_check.tokens_out:,}")
    print("next: review <paper>/leakfix/input.diff, rerun check_leaks.py on the new dataset, then "
          "`perturb_llm.py texts` (rewrites whose text changed were marked unverified) before model.py")


if __name__ == "__main__":
    main()