#!/usr/bin/env python3
"""
prepare_data.py
---------------
For every paper folder in arxiv_papers/<arxiv_id>/ (LaTeX source already
downloaded + extracted), produce:

  input.txt    method + implementation details (model, hyper-params, data,
               optimiser, ...) with ALL hardware / training-time statements
               removed or masked.
  compute.txt  GPU type, GPU features, #GPUs, training hours, memory, ...
               (everything that was kept OUT of input.txt, with section tags)
  extraction_log.json   what was selected / dropped (for auditing)

and one  extraction_summary.csv  in the root folder with warnings per paper.

Usage:
    python prepare_data.py --root arxiv_papers --out data
    python prepare_data.py --root arxiv_papers --ids 2401.00001 2402.12345
    python prepare_data.py --root arxiv_papers --overwrite
"""
import os, re, csv, json, argparse, traceback

# ----------------------------------------------------------------------------
# 0. Small helpers
# ----------------------------------------------------------------------------
def read_text(path):
    raw = open(path, "rb").read()
    for enc in ("utf-8", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def read_braced(s, i):
    """s[i] == '{'. Return (content, index_after_closing_brace)."""
    depth, j, n = 0, i, len(s)
    while j < n:
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    return s[i + 1:], n


def skip_ws(s, i):
    while i < len(s) and s[i].isspace():
        i += 1
    return i


# ----------------------------------------------------------------------------
# 1. Locate main .tex, inline \input / \include, strip comments
# ----------------------------------------------------------------------------
def strip_comments(t):
    t = re.sub(r"\\begin\{comment\}.*?\\end\{comment\}", "", t, flags=re.S)
    t = re.sub(r"\\iffalse.*?\\fi\b", "", t, flags=re.S)
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in t.split("\n"))


INPUT_RE = re.compile(r"\\(?:input|include|subfile)\s*\{([^}]+)\}")
IMPORT_RE = re.compile(r"\\(?:sub)?import\*?\s*\{([^}]*)\}\s*\{([^}]+)\}")


def resolve(name, bases):
    name = name.strip()
    for b in bases:
        for cand in (name, name + ".tex"):
            p = os.path.normpath(os.path.join(b, cand))
            if os.path.isfile(p):
                return p
    return None


def inline_tex(path, root, included, depth=0):
    included.add(os.path.abspath(path))
    t = strip_comments(read_text(path))
    if depth > 12:
        return t
    bases = [os.path.dirname(path), root]

    def r_input(m):
        p = resolve(m.group(1), bases)
        if p and os.path.abspath(p) not in included:
            return "\n" + inline_tex(p, root, included, depth + 1) + "\n"
        return ""

    def r_import(m):
        p = resolve(os.path.join(m.group(1), m.group(2)), bases)
        if p and os.path.abspath(p) not in included:
            return "\n" + inline_tex(p, root, included, depth + 1) + "\n"
        return ""

    t = IMPORT_RE.sub(r_import, t)
    t = INPUT_RE.sub(r_input, t)
    return t


def collect_tex_files(paper_dir):
    out = []
    for dp, dn, fn in os.walk(paper_dir):
        dn[:] = [d for d in dn if not d.startswith(".") and d != "__MACOSX"]
        for f in fn:
            if f.lower().endswith(".tex"):
                out.append(os.path.join(dp, f))
    return sorted(out)


def build_full_text(paper_dir):
    """Return (preamble+body text, main_file, list_of_orphans_used)."""
    files = collect_tex_files(paper_dir)
    if not files:
        raise RuntimeError("no .tex files")
    mains = [f for f in files if re.search(r"\\begin\{document\}", read_text(f))]
    best, best_len, best_inc = None, -1, set()
    for f in mains:
        inc = set()
        txt = inline_tex(f, paper_dir, inc)
        if len(txt) > best_len:
            best, best_len, best_inc, best_txt = f, len(txt), inc, txt
    if best is None:  # no main file: concatenate everything
        txt = "\n\\appendix\n".join(strip_comments(read_text(f)) for f in files)
        return "\\begin{document}\n" + txt + "\n\\end{document}", None, files
    # Orphans: tex files never included and not themselves a standalone paper
    orphans = []
    for f in files:
        if os.path.abspath(f) in best_inc or f in mains:
            continue
        orphans.append(f)
    orph_txt = ""
    for f in orphans:
        orph_txt += "\n" + inline_tex(f, paper_dir, set(best_inc)) + "\n"
    if orph_txt.strip():
        best_txt = best_txt.replace("\\end{document}", "") + "\n\\appendix\n" + orph_txt + "\n\\end{document}"
    return best_txt, os.path.relpath(best, paper_dir), [os.path.relpath(o, paper_dir) for o in orphans]


# ----------------------------------------------------------------------------
# 2. Macros: remove definitions, expand simple zero-argument macros
# ----------------------------------------------------------------------------
MACRO_DEF = re.compile(
    r"\\(?:renewcommand|newcommand|providecommand|DeclareRobustCommand|DeclareMathOperator|def)\*?(?![A-Za-z])")


def extract_macros(text):
    macros, out, pos = {}, [], 0
    while True:
        m = MACRO_DEF.search(text, pos)
        if not m:
            break
        out.append(text[pos:m.start()])
        kind = m.group(0)
        i = skip_ws(text, m.end())
        if i < len(text) and text[i] == "{":
            name, i = read_braced(text, i)
            name = name.strip()
        else:
            mm = re.match(r"\\[A-Za-z@]+|\\.", text[i:])
            if not mm:
                pos = m.end()
                continue
            name, i = mm.group(0), i + len(mm.group(0))
        nargs = 0
        if "def" in kind and "Declare" not in kind:
            mm = re.match(r"(?:#\d)*", text[i:])
            nargs = len(mm.group(0)) // 2
            i += len(mm.group(0))
        else:
            for _ in range(2):
                i = skip_ws(text, i)
                if i < len(text) and text[i] == "[":
                    j = text.find("]", i)
                    if j < 0:
                        break
                    if _ == 0 and text[i + 1:j].strip().isdigit():
                        nargs = int(text[i + 1:j])
                    i = j + 1
        i = skip_ws(text, i)
        body = ""
        if i < len(text) and text[i] == "{":
            body, i = read_braced(text, i)
        if nargs == 0 and re.fullmatch(r"\\[A-Za-z]+", name) and len(body) < 300:
            if "DeclareMathOperator" in kind:
                body = "\\operatorname{" + body.strip() + "}"
            macros[name[1:]] = body.strip()
        pos = i
    out.append(text[pos:])
    return "".join(out), macros


def expand_macros(text, macros):
    if not macros:
        return text
    names = sorted(macros, key=len, reverse=True)
    pat = re.compile(r"\\(" + "|".join(map(re.escape, names)) + r")(?![A-Za-z@])(?:\{\})?")
    for _ in range(3):
        new = pat.sub(lambda m: macros[m.group(1)], text)
        if new == text:
            break
        text = new
    return text


# ----------------------------------------------------------------------------
# 3. LaTeX -> readable text (keeps math as LaTeX)
# ----------------------------------------------------------------------------
TXT_FMT = re.compile(r"\\(?:textbf|textit|emph|texttt|textsc|textrm|textsf|underline|textsl|"
                     r"mbox|hbox|text|uppercase|lowercase|bf|it|tt)\s*\{([^{}]*)\}")


def strip_fmt(s):
    s = re.sub(r"\\multi(?:column|row)\{[^{}]*\}\{[^{}]*\}\{([^{}]*)\}", r"\1", s)
    for _ in range(4):
        n = TXT_FMT.sub(r"\1", s)
        if n == s:
            break
        s = n
    return s


def extract_caption(s):
    m = re.search(r"\\caption\*?\s*(?:\[[^\]]*\])?\s*\{", s)
    if not m:
        return "", s
    cap, end = read_braced(s, m.end() - 1)
    return strip_fmt(cap).strip(), s[:m.start()] + s[end:]


def convert_tabulars(s):
    pat = re.compile(r"\\begin\{(tabular\*?|tabularx|longtable)\}")
    out, pos = [], 0
    while True:
        m = pat.search(s, pos)
        if not m:
            break
        name = m.group(1)
        end_tag = "\\end{" + name + "}"
        e = s.find(end_tag, m.end())
        if e < 0:
            break
        inner = s[m.end():e]
        i = 0
        if name in ("tabular*", "tabularx"):
            i = skip_ws(inner, i)
            if i < len(inner) and inner[i] == "{":
                _, i = read_braced(inner, i)
        i = skip_ws(inner, i)
        if i < len(inner) and inner[i] == "[":
            i = inner.find("]", i) + 1
        i = skip_ws(inner, i)
        if i < len(inner) and inner[i] == "{":
            _, i = read_braced(inner, i)
        inner = inner[i:]
        inner = re.sub(r"\\(?:hline|toprule|midrule|bottomrule|cline\{[^}]*\}|cmidrule(?:\([^)]*\))?\{[^}]*\}|"
                       r"endhead|endfirsthead|endfoot|endlastfoot)", "", inner)
        rows = []
        for row in re.split(r"\\\\(?:\[[^\]]*\])?", inner):
            cells = [strip_fmt(c).strip() for c in re.split(r"(?<!\\)&", row)]
            if any(cells):
                rows.append("| " + " | ".join(cells) + " |")
        out.append(s[pos:m.start()])
        out.append("\n" + "\n".join(rows) + "\n")
        pos = e + len(end_tag)
    out.append(s[pos:])
    return "".join(out)


def clean_latex(t):
    t = re.sub(r"\\begin\{(figure\*?|wrapfigure|SCfigure|tikzpicture)\}.*?\\end\{\1\}", "", t, flags=re.S)

    def tbl(m):
        cap, rest = extract_caption(m.group(3))
        body = convert_tabulars(rest)
        return "\n" + ("Table: " + cap + "\n" if cap else "") + body + "\n"
    t = re.sub(r"\\begin\{(table\*?)\}(\[[^\]]*\])?(.*?)\\end\{\1\}", tbl, t, flags=re.S)
    t = convert_tabulars(t)

    t = re.sub(r"\\(?:cite[a-zA-Z]*|nocite)\*?(?:\[[^\]]*\])*\{[^}]*\}", "", t)
    t = re.sub(r"\\(?:eqref|ref|cref|Cref|autoref|pageref|hyperref)\*?(?:\[[^\]]*\])?\{[^}]*\}", "[ref]", t)
    t = re.sub(r"\\(?:label|vspace|hspace|vskip|hskip|includegraphics|bibliography|bibliographystyle|"
               r"input|include)\*?(?:\[[^\]]*\])?(?:\{[^}]*\})?", "", t)
    t = re.sub(r"\\(?:centering|noindent|newpage|clearpage|small|footnotesize|scriptsize|large|Large|"
               r"normalsize|tiny|xspace|raggedright|bigskip|medskip|smallskip|maketitle|tableofcontents)\b", "", t)
    t = re.sub(r"\\href\{[^}]*\}\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\url\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\footnote\{([^{}]*)\}", r" (\1)", t)
    t = re.sub(r"\\begin\{(?:itemize|enumerate|description)\}(?:\[[^\]]*\])?|\\end\{(?:itemize|enumerate|description)\}", "", t)
    t = re.sub(r"\\item\s*(?:\[([^\]]*)\])?", lambda m: "\n- " + (m.group(1) + ": " if m.group(1) else ""), t)
    t = strip_fmt(t)
    t = t.replace("\\%", "%").replace("\\&", "&").replace("\\_", "_").replace("~", " ")
    t = re.sub(r"\(\s*[,;]?\s*\)", "", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n[ \t]+", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


# ----------------------------------------------------------------------------
# 4. Section splitting & selection
# ----------------------------------------------------------------------------
HEAD_RE = re.compile(r"\\(chapter|section|subsection|subsubsection|paragraph|subparagraph)(\*?)\s*(?:\[[^\]]*\])?\s*\{")
LEVELS = {"chapter": 1, "section": 1, "subsection": 2, "subsubsection": 3, "paragraph": 4, "subparagraph": 5}
APPX_RE = re.compile(r"\\appendix\b|\\begin\{appendices\}|\\(?:sub)?section\*?\s*\{\s*(?:appendix|appendices|supplementary)", re.I)


def split_sections(body):
    app_m = APPX_RE.search(body)
    app_start = app_m.start() if app_m else None
    heads = []
    for m in HEAD_RE.finditer(body):
        title, end = read_braced(body, m.end() - 1)
        heads.append((m.start(), end, LEVELS[m.group(1)], strip_fmt(re.sub(r"\\(?:texorpdfstring)\{([^}]*)\}\{[^}]*\}", r"\1", title)).strip()))
    secs = []
    first = heads[0][0] if heads else len(body)
    secs.append(dict(level=0, title="(front matter)", body=body[:first], appendix=False))
    for k, (s0, e0, lvl, title) in enumerate(heads):
        nxt = heads[k + 1][0] if k + 1 < len(heads) else len(body)
        secs.append(dict(level=lvl, title=title, body=body[e0:nxt],
                         appendix=(app_start is not None and s0 >= app_start)))
    return secs


EXCL_RE = re.compile(r"introduction|related\s+work|prior\s+work|literature|conclusion|concluding|limitation|"
                     r"acknowledg|references|bibliograph|broader\s+impact|ethic|future\s+work|^abstract|societal", re.I)
METHOD_RE = re.compile(r"method|approach|model|architecture|framework|algorithm|propos|formulation|preliminar|"
                       r"background|problem|overview|design|pipeline|technique|network|procedure|notation|"
                       r"objective|loss|our\b|theory|training|inference|system", re.I)
IMPL_RE = re.compile(r"implement|set-?up|setting|detail|hyper-?param|configur|dataset|data\b|training|"
                     r"optimi[sz]|protocol|architecture|parameter|reproduc|baseline", re.I)
RESULT_RE = re.compile(r"result|ablation|analysis|comparison|qualitative|evaluation|discussion|experiment", re.I)

HP_CUES = re.compile(
    r"learning\s*rate|\blr\b|batch\s*size|optimi[sz]er|\bAdam\w*|\bSGD\b|epochs?|warm-?up|weight\s*decay|dropout|"
    r"parameters|\bparams\b|layers?|hidden|embedding|heads?\b|sequence\s*length|context\s*length|resolution|"
    r"\bsteps?\b|iterations?|seeds?|checkpoint|mixed[- ]precision|bf16|fp16|fp32|accumulation|schedul|"
    r"\bmillion\b|\bbillion\b|\d+\s?[MBK]\b|tokens|samples|images|dataset|scheduler|clip|dimension|"
    r"complexity|memory|resnet|transformer|vit\b|bert|llama|gpt|backbone|pre-?trained|fine-?tun|lora|rank\b",
    re.I)


def classify(secs):
    stack, status = [], []
    for s in secs:
        t, lvl = s["title"], s["level"]
        while stack and stack[-1][0] >= lvl:
            stack.pop()
        parent = stack[-1][1] if stack else None
        if lvl == 0:
            st = "drop"
        elif EXCL_RE.search(t) and not IMPL_RE.search(t):
            st = "drop"
        elif IMPL_RE.search(t) or METHOD_RE.search(t):
            st = "keep"
        elif RESULT_RE.search(t):
            st = "partial"
        elif parent == "keep":
            st = "keep"
        elif parent == "drop" and stack and EXCL_RE.search(secs[[i for i, x in enumerate(secs) if x is s][0]]["title"]):
            st = "drop"
        else:
            st = "partial"
        # children of a dropped section (e.g. under Related Work) stay dropped unless clearly impl
        if parent == "drop" and st != "keep":
            st = "drop"
        s["status"] = st
        stack.append((lvl, st))
    return secs


# ----------------------------------------------------------------------------
# 5. Compute-info detection / scrubbing
# ----------------------------------------------------------------------------
NAMES = (r"A100|H100|H200|H800|A800|H20|B200|GH200|V100|P100|K80|T4|A6000|A5000|A40|A10G?|L40S?|"
         r"RTX\s?\d{3,4}\w*|GTX\s?\d{3,4}\w*|Titan\s?(?:X|V|RTX|Xp)?|MI\d{3}X?")
GEN = (r"GPUs?|TPUs?|NPUs?|NVIDIA|GeForce|Quadro|Ampere|Hopper|Blackwell|Gaudi|Trainium|VRAM|"
       r"supercomputer|HPC|SLURM|compute\s+(?:cluster|nodes?)")
HW_RE = re.compile(r"\b(?:" + NAMES + r")\b|\b(?i:" + GEN + r")\b")

TIME_NUM = (r"\d+(?:\.\d+)?(?:\s*[-–~]\s*\d+(?:\.\d+)?)?\s*(?:GPU[- ])?"
            r"(?:hours?|hrs?|days?|weeks?|minutes?|mins?)\b")
TIME_NUM_RE = re.compile(TIME_NUM, re.I)
GPUH_RE = re.compile(r"GPU[- ]?(?:hours?|days?)|core[- ]hours|wall[- ]?clock|petaflop|PFLOP|chip[- ]hours|"
                     r"training\s+(?:time|cost|speed)|time\s+per\s+(?:epoch|iteration|step)|"
                     r"(?:seconds?|s)\s*(?:/|per)\s*(?:it|iter|iteration|step|epoch)|it/s|iters?/s|"
                     r"(?:samples?|tokens?|images?|img)/s", re.I)
TRAIN_RE = re.compile(r"\b(?:train(?:ed|ing|s)?|takes?|took|taking|requires?|required|runs?|ran|running|cost|"
                      r"converge[sd]?|fine-?tun\w*|pre-?train\w*|spent|elapsed|finish(?:es|ed)?|completes?)\b", re.I)
DATA_HOURS = re.compile(r"\d+(?:\.\d+)?\s*k?\s*hours?\s+of\s+(?:speech|audio|video|recordings?|data|footage|"
                        r"labeled|text|music|conversations?|dialogue|driving)", re.I)
MEM_NUM = re.compile(r"\b\d+(?:\.\d+)?\s?(?:GB|GiB|TB)\b")
MEM_WORD = re.compile(r"\b(?:memory|VRAM|RAM)\b", re.I)
TABLE_TIME = re.compile(r"GPU[- ]?(?:hours?|days?)|training\s+(?:time|cost)|wall[- ]?clock|time\s*\(?\s*(?:h|hrs?|hours?|days?|min)\)?|"
                        r"\bhours?\b|throughput|peak\s+memory|gpu\s+memory", re.I)


def is_time(u):
    u2 = DATA_HOURS.sub("", u)
    if GPUH_RE.search(u2):
        return True
    if TIME_NUM_RE.search(u2) and TRAIN_RE.search(u2):
        return True
    if u.lstrip().startswith("|") and TABLE_TIME.search(u):
        return True
    return False


def is_mem(u):
    return bool(MEM_NUM.search(u) and MEM_WORD.search(u))


def is_compute(u):
    return bool(HW_RE.search(u)) or is_time(u) or is_mem(u)


MASK_HW1 = re.compile(r"(?:\d+\s*(?:×|x|\\times|\$\\times\$)\s*)?(?:(?:NVIDIA|Nvidia|Tesla|GeForce)\s+)*(?:" + NAMES +
                      r")(?:\s*\(?\d+\s?GB\)?)?(?:\s+(?:GPUs?|cards?))?")
MASK_HW2 = re.compile(r"(?:\b\d+\s*(?:×|x)?\s*)?\b(?i:GPUs?|TPUs?|NVIDIA|GeForce)\b")
MASK_TIME = re.compile(r"(?:(?:about|approximately|around|roughly|nearly|over|under|~)\s*)?" + TIME_NUM, re.I)
ABBR = ["e.g.", "i.e.", "et al.", "Fig.", "Figs.", "Eq.", "Eqs.", "Sec.", "vs.", "cf.", "approx.", "No.", "Tab.", "Alg."]
SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\\$\[])|\n(?=\||- )|(?<=\|)\n")


def mask(u):
    u = MASK_HW1.sub("[hardware]", u)
    u = MASK_HW2.sub("[hardware]", u)
    u = MASK_TIME.sub("[time]", u)
    return u


def scrub(text):
    """Return (scrubbed_text, [removed_units]). Units that mix compute info with
    hyper-parameters are masked; pure compute statements are dropped."""
    removed, out = [], []
    for para in re.split(r"(\n\s*\n)", text):
        if not para.strip():
            out.append(para)
            continue
        p = para
        for a in ABBR:
            p = p.replace(a, a.replace(".", "\x00"))
        pieces, last = [], 0
        for m in SPLIT_RE.finditer(p):
            pieces.append((p[last:m.start()], p[m.start():m.end()]))
            last = m.end()
        pieces.append((p[last:], ""))
        rebuilt = []
        for unit, sep in pieces:
            if is_compute(unit):
                removed.append(unit.replace("\x00", ".").strip())
                masked = mask(unit)
                if HP_CUES.search(masked) and not is_compute(masked) and not masked.lstrip().startswith("|"):
                    rebuilt.append(masked + sep)
                # else: dropped entirely
            else:
                rebuilt.append(unit + sep)
        out.append("".join(rebuilt).replace("\x00", "."))
    return re.sub(r"\n{3,}", "\n\n", "".join(out)), removed


# ----------------------------------------------------------------------------
# 6. Reference specs (approximate!) for detected GPUs
# ----------------------------------------------------------------------------
SPECS = [
    (r"\bH100\b", "NVIDIA H100: 80 GB HBM3 (SXM) / 80 GB HBM2e (PCIe); ~989 TFLOPS BF16 dense (SXM); ~3.35 TB/s"),
    (r"\bA100\b", "NVIDIA A100: 40 GB or 80 GB HBM2e; 312 TFLOPS BF16/FP16 dense; 1.6-2.0 TB/s"),
    (r"\bV100\b", "NVIDIA V100: 16 GB or 32 GB HBM2; ~125 TFLOPS FP16 tensor; 0.9 TB/s; no BF16"),
    (r"\bP100\b", "NVIDIA P100: 16 GB HBM2; ~21 TFLOPS FP16; no tensor cores"),
    (r"\bT4\b", "NVIDIA T4: 16 GB GDDR6; ~65 TFLOPS FP16 tensor; 320 GB/s"),
    (r"RTX\s?3090", "RTX 3090: 24 GB GDDR6X; ~71 TFLOPS FP16 tensor (FP16 acc); 936 GB/s"),
    (r"RTX\s?4090", "RTX 4090: 24 GB GDDR6X; ~165 TFLOPS FP16 tensor (FP16 acc); 1.0 TB/s"),
    (r"\bA6000\b", "RTX A6000: 48 GB GDDR6; ~155 TFLOPS FP16 tensor dense; 768 GB/s"),
    (r"\bL40S?\b", "NVIDIA L40S: 48 GB GDDR6; ~362 TFLOPS BF16 dense; 864 GB/s"),
    (r"\bA10G?\b", "NVIDIA A10/A10G: 24 GB GDDR6; ~125 TFLOPS BF16 dense; 600 GB/s"),
    (r"TPU[- ]?v?3", "TPU v3: 32 GB HBM per chip (2 cores); ~123 TFLOPS bf16 per chip"),
    (r"TPU[- ]?v?4", "TPU v4: 32 GB HBM per chip; ~275 TFLOPS bf16 per chip"),
]


# ----------------------------------------------------------------------------
# 7. Per-paper pipeline
# ----------------------------------------------------------------------------
def get_title(preamble):
    m = re.search(r"\\title\s*(?:\[[^\]]*\])?\s*\{", preamble)
    if not m:
        return ""
    t, _ = read_braced(preamble, m.end() - 1)
    t = re.sub(r"\\(?:thanks|footnote)\{[^{}]*\}", "", t)
    t = strip_fmt(t).replace("\\\\", " ")
    return re.sub(r"\s+", " ", re.sub(r"\\[a-zA-Z]+", "", t)).strip()


def process_paper(paper_dir, paper_id, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    log = {"paper_id": paper_id, "warnings": []}
    full, main_file, orphans = build_full_text(paper_dir)
    log["main_file"] = main_file
    log["orphans_appended_as_appendix"] = orphans if main_file else []

    full, macros = extract_macros(full)
    full = expand_macros(full, macros)

    b = full.find("\\begin{document}")
    preamble = full[:b] if b >= 0 else ""
    body = full[b + len("\\begin{document}"):] if b >= 0 else full
    body = body.replace("\\end{document}", "")
    title = get_title(preamble)

    secs = classify(split_sections(body))
    compute_units = []  # (section_title, appendix_flag, unit)
    selected, partial_parts, dropped_titles = [], 0, []

    for s in secs:
        s["clean"] = clean_latex(s["body"])
        s["scrubbed"], rem = scrub(s["clean"])
        for u in rem:
            compute_units.append((s["title"], s["appendix"], u))

    def assemble(fallback=False):
        parts = []
        for s in secs:
            st = s["status"]
            if fallback and s["level"] > 0 and st == "drop" and not EXCL_RE.search(s["title"]):
                st = "keep"
            if fallback and st == "partial":
                st = "keep"
            txt = s["scrubbed"]
            if st == "drop" or not txt.strip():
                continue
            if st == "partial":
                paras = [p for p in re.split(r"\n\s*\n", txt) if HP_CUES.search(p)]
                txt = "\n\n".join(paras)
                if not txt.strip():
                    continue
            hdr = "#" * max(1, s["level"]) + " " + s["title"] + (" (Appendix)" if s["appendix"] else "")
            parts.append((s["title"], st, hdr + "\n" + txt.strip()))
        return parts

    parts = assemble()
    total = sum(len(p[2]) for p in parts)
    if total < 1500:
        log["warnings"].append("input_short_fallback_all_sections")
        parts = assemble(fallback=True)
        total = sum(len(p[2]) for p in parts)
    if total < 800:
        log["warnings"].append("input_very_short")

    input_txt = (("TITLE: " + title + "\n\n") if title else "") + "\n\n".join(p[2] for p in parts)

    # final leak audit
    leaks = [ln.strip() for ln in input_txt.split("\n") if is_compute(ln)]
    if leaks:
        log["warnings"].append("residual_compute_in_input:%d" % len(leaks))
        log["residual_lines"] = leaks[:20]

    # ---- compute.txt ----
    seen, hw, tm, mem = set(), [], [], []
    for sec, app, u in compute_units:
        key = re.sub(r"\s+", " ", u)
        if key in seen or not key:
            continue
        seen.add(key)
        tag = "[%s%s] " % (sec, ", appendix" if app else "")
        if HW_RE.search(u):
            hw.append(tag + u)
        if is_time(u):
            tm.append(tag + u)
        if not HW_RE.search(u) and not is_time(u):
            mem.append(tag + u)
    all_c = " ".join(u for _, _, u in compute_units)
    specs = [txt for pat, txt in SPECS if re.search(pat, all_c, re.I)]
    comp = ["PAPER: " + paper_id, "TITLE: " + title, "",
            "== GPU / HARDWARE (as stated in the paper) =="] + (["- " + x for x in hw] or ["- (not stated)"])
    comp += ["", "== TRAINING TIME / COST / THROUGHPUT =="] + (["- " + x for x in tm] or ["- (not stated)"])
    comp += ["", "== OTHER COMPUTE / MEMORY STATEMENTS =="] + (["- " + x for x in mem] or ["- (none)"])
    comp += ["", "== REFERENCE SPECS FOR DETECTED HARDWARE (approximate, verify) =="] + (["- " + x for x in specs] or ["- (none detected)"])
    compute_txt = "\n".join(comp) + "\n"
    if not compute_units:
        log["warnings"].append("no_compute_info_found")

    with open(os.path.join(out_dir, "input.txt"), "w", encoding="utf-8") as f:
        f.write(input_txt.strip() + "\n")
    with open(os.path.join(out_dir, "compute.txt"), "w", encoding="utf-8") as f:
        f.write(compute_txt)

    log.update({
        "n_sections": len(secs),
        "sections": [{"title": s["title"], "level": s["level"], "status": s["status"], "appendix": s["appendix"]} for s in secs],
        "input_chars": len(input_txt),
        "n_compute_units": len(seen),
        "n_macros_expanded": len(macros),
    })
    with open(os.path.join(out_dir, "extraction_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="arxiv_papers", help="folder with downloaded arXiv sources")
    ap.add_argument("--out", default="dataset", help="folder where input.txt / compute.txt are written")
    ap.add_argument("--ids", nargs="*", help="only these arxiv ids")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    ids = args.ids or sorted(d for d in os.listdir(args.root) if os.path.isdir(os.path.join(args.root, d)))
    rows = []
    try:
        from tqdm import tqdm
        it = tqdm(ids)
    except ImportError:
        it = ids
    for pid in it:
        d = os.path.join(args.root, pid)
        od = os.path.join(args.out, pid)
        if not args.overwrite and os.path.exists(os.path.join(od, "input.txt")) and os.path.exists(os.path.join(od, "compute.txt")):
            continue
        try:
            log = process_paper(d, pid, od)
            rows.append([pid, log["main_file"], log["input_chars"], log["n_compute_units"], ";".join(log["warnings"])])
        except Exception as e:
            traceback.print_exc()
            rows.append([pid, "", 0, 0, "FAILED:%s" % e])
    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, "extraction_summary.csv")
    new = not os.path.exists(out)
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["arxiv_id", "main_file", "input_chars", "n_compute_units", "warnings"])
        w.writerows(rows)
    print("Done. Summary ->", out)


if __name__ == "__main__":
    main()