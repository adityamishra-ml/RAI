# #!/usr/bin/env python3
# """
# prepare_data.py  (v2)
# ---------------------
# LaTeX source  ->  structural parsing  ->  input.tex + compute.json (+ log, summary)

# For every  <root>/<arxiv_id>/  folder it writes  <out>/<arxiv_id>/ :

#   input.tex            The paper body as LaTeX (structure preserved: sections, equations,
#                        tables, lists, appendix, supplementary). All compute information is
#                        masked IN PLACE with a placeholder (default "[REDACTED]").
#   compute.json         Structured compute metadata (GPU type / count / memory, training
#                        duration, GPU-hours) + every source statement, harvested from the
#                        WHOLE paper (main text, results, appendix, supplementary, captions,
#                        tables, code listings, checklist).
#   extraction_log.json  Audit trail: sections kept/dropped, masks applied, warnings, hashes.

# and one <out>/extraction_summary.csv (merged/updated across runs).

# Design principle: be conservative about removing method information. Only a small set of
# sections is dropped (references, acknowledgements, checklist, ethics/broader impact,
# author contributions, pure related-work); everything else is kept and only the
# compute-bearing SPANS are masked.

# Section policies (new):
#     --filter-sections  sections whose prose/tables are filtered at sentence level, keeping only
#                        sentences with concrete facts (dataset, model size, hyper-parameters, #seeds ...)
#                        default: abstract,introduction,results      ("none" = keep them in full)
#     --drop-sections    sections removed entirely from input.tex   default: conclusion  ("none" = drop nothing extra)
#     Sections named in neither flag are kept in full. compute.json is NOT affected by either flag:
#     every section is scanned for compute statements before filtering/dropping.

# Usage:
#     python prepare_data.py --root arxiv_papers --out dataset
#     python prepare_data.py --filter-sections none --drop-sections none --out dataset_full       # unfiltered baseline
#     python prepare_data.py --filter-sections abstract,introduction,results --drop-sections conclusion --out dataset_filtered
#     python prepare_data.py --ids 2401.00001 2402.12345 --overwrite
#     python prepare_data.py --keep-related --include-orphans --placeholder "[REDACTED]"
# """
# import os, re, csv, json, argparse, hashlib, traceback

# SCRIPT_VERSION = "2.1"

# # =============================================================================
# # 0. Small helpers
# # =============================================================================
# def read_text(path):
#     raw = open(path, "rb").read()
#     for enc in ("utf-8", "latin-1"):
#         try:
#             return raw.decode(enc)
#         except UnicodeDecodeError:
#             continue
#     return raw.decode("utf-8", errors="replace")


# def read_braced(s, i):
#     """s[i] == '{'. Return (content, index_after_closing_brace)."""
#     depth, j, n = 0, i, len(s)
#     while j < n:
#         c = s[j]
#         if c == "\\":
#             j += 2
#             continue
#         if c == "{":
#             depth += 1
#         elif c == "}":
#             depth -= 1
#             if depth == 0:
#                 return s[i + 1:j], j + 1
#         j += 1
#     return s[i + 1:], n


# def skip_ws(s, i):
#     while i < len(s) and s[i].isspace():
#         i += 1
#     return i


# def find_env_end(s, name, start):
#     """Position (start, end) of the matching \\end{name} for a \\begin{name} that ended at `start`."""
#     pat = re.compile(r"\\(begin|end)\{" + re.escape(name) + r"\}")
#     depth = 1
#     for m in pat.finditer(s, start):
#         depth += 1 if m.group(1) == "begin" else -1
#         if depth == 0:
#             return m.start(), m.end()
#     return None


# # placeholders used to protect regions (math / tables / code) from the sentence scanner.
# # Encoded with letters only so no digit/word regex can ever match inside a token.
# _ENC = "QRSTUVWXYZ"


# def _tok(idx):
#     return "\x01" + "".join(_ENC[int(d)] for d in str(idx)) + "\x02"


# _TOK_RE = re.compile(r"\x01([QRSTUVWXYZ]+)\x02")


# def _restore(text, store):
#     for _ in range(5):
#         new = _TOK_RE.sub(lambda m: store[int("".join(str(_ENC.index(c)) for c in m.group(1)))], text)
#         if new == text:
#             break
#         text = new
#     return text


# # =============================================================================
# # 1. Locate sources, inline \input/\include, strip comments
# # =============================================================================
# def strip_comments(t):
#     t = re.sub(r"\\begin\{comment\}.*?\\end\{comment\}", "", t, flags=re.S)
#     t = re.sub(r"\\iffalse.*?\\fi\b", "", t, flags=re.S)
#     return "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in t.split("\n"))


# INPUT_RE = re.compile(r"\\(?:input|include|subfile)\s*\{([^}]+)\}")
# IMPORT_RE = re.compile(r"\\(?:sub)?import\*?\s*\{([^}]*)\}\s*\{([^}]+)\}")


# def resolve(name, bases):
#     name = name.strip()
#     for b in bases:
#         for cand in (name, name + ".tex"):
#             p = os.path.normpath(os.path.join(b, cand))
#             if os.path.isfile(p):
#                 return p
#     return None


# def inline_tex(path, root, included, missing, depth=0):
#     included.add(os.path.abspath(path))
#     t = strip_comments(read_text(path))
#     if depth > 12:
#         return t
#     bases = [os.path.dirname(path), root]

#     def go(p, name):
#         if p is None:
#             missing.append(name.strip())
#             return ""
#         if os.path.abspath(p) in included:
#             return ""
#         return "\n" + inline_tex(p, root, included, missing, depth + 1) + "\n"

#     t = IMPORT_RE.sub(lambda m: go(resolve(os.path.join(m.group(1), m.group(2)), bases), m.group(2)), t)
#     t = INPUT_RE.sub(lambda m: go(resolve(m.group(1), bases), m.group(1)), t)
#     return t


# def collect_tex_files(paper_dir):
#     out = []
#     for dp, dn, fn in os.walk(paper_dir):
#         dn[:] = sorted(d for d in dn if not d.startswith(".") and d != "__MACOSX")
#         for f in sorted(fn):
#             if f.lower().endswith(".tex"):
#                 out.append(os.path.join(dp, f))
#     return out


# SUPP_RE = re.compile(r"supp|appendi|supplement", re.I)


# def split_doc(txt):
#     b = txt.find("\\begin{document}")
#     e = txt.rfind("\\end{document}")
#     if b < 0:
#         return "", txt, ""
#     if e < b:
#         e = len(txt)
#     return txt[:b], txt[b + len("\\begin{document}"):e], txt[e + len("\\end{document}"):] if e < len(txt) else ""


# def build_full_text(paper_dir, include_orphans=False):
#     """Return dict(text, main_file, supplementary, orphans, missing_inputs, sha256)."""
#     files = collect_tex_files(paper_dir)
#     if not files:
#         raise RuntimeError("no .tex files found")
#     raw = {f: read_text(f) for f in files}
#     mains = [f for f in files if "\\begin{document}" in raw[f]]
#     best = None
#     for f in mains:
#         inc, miss = set(), []
#         txt = inline_tex(f, paper_dir, inc, miss)
#         if best is None or len(txt) > len(best["txt"]):
#             best = dict(file=f, txt=txt, inc=inc, miss=miss)
#     if best is None:  # no \begin{document} anywhere: concatenate everything
#         txt = "\n\\appendix\n".join(strip_comments(raw[f]) for f in files)
#         sha = hashlib.sha256(txt.encode("utf-8", "ignore")).hexdigest()
#         return dict(text="\\begin{document}\n" + txt + "\n\\end{document}", main_file=None,
#                     supplementary=[], orphans=[], missing_inputs=[], sha256=sha)

#     pre, body, _ = split_doc(best["txt"])
#     supp_files, supp_pre, supp_body = [], "", ""
#     for f in mains:
#         if f == best["file"] or os.path.abspath(f) in best["inc"]:
#             continue
#         probe = split_doc(strip_comments(raw[f]))
#         if SUPP_RE.search(os.path.basename(f)) or SUPP_RE.search(probe[0][-3000:]):
#             inc, miss = set(best["inc"]), best["miss"]
#             t = inline_tex(f, paper_dir, inc, miss)
#             p2, b2, _ = split_doc(t)
#             supp_pre += "\n" + p2
#             supp_body += "\n" + b2
#             supp_files.append(os.path.relpath(f, paper_dir))
#     orphans = [os.path.relpath(f, paper_dir) for f in files
#                if os.path.abspath(f) not in best["inc"] and f not in mains]
#     orph_body = ""
#     if include_orphans:
#         for f in files:
#             if os.path.relpath(f, paper_dir) in orphans:
#                 orph_body += "\n" + inline_tex(f, paper_dir, set(best["inc"]), best["miss"]) + "\n"
#     extra = ""
#     if supp_body.strip() or orph_body.strip():
#         extra = "\n\\appendix\n" + supp_body + "\n" + orph_body
#     full = pre + supp_pre + "\\begin{document}" + body + extra + "\\end{document}"
#     sha = hashlib.sha256(full.encode("utf-8", "ignore")).hexdigest()
#     return dict(text=full, main_file=os.path.relpath(best["file"], paper_dir), supplementary=supp_files,
#                 orphans=orphans, missing_inputs=sorted(set(best["miss"])), sha256=sha)


# # =============================================================================
# # 2. Macros: remove definitions, expand simple zero-argument macros
# # =============================================================================
# MACRO_DEF = re.compile(
#     r"\\(?:renewcommand|newcommand|providecommand|DeclareRobustCommand|DeclareMathOperator|def)\*?(?![A-Za-z])")


# def extract_macros(text):
#     macros, out, pos = {}, [], 0
#     while True:
#         m = MACRO_DEF.search(text, pos)
#         if not m:
#             break
#         out.append(text[pos:m.start()])
#         kind = m.group(0)
#         i = skip_ws(text, m.end())
#         if i < len(text) and text[i] == "{":
#             name, i = read_braced(text, i)
#             name = name.strip()
#         else:
#             mm = re.match(r"\\[A-Za-z@]+|\\.", text[i:])
#             if not mm:
#                 pos = m.end()
#                 continue
#             name, i = mm.group(0), i + len(mm.group(0))
#         nargs = 0
#         if "def" in kind and "Declare" not in kind:
#             mm = re.match(r"(?:#\d)*", text[i:])
#             nargs = len(mm.group(0)) // 2
#             i += len(mm.group(0))
#         else:
#             for k in range(2):
#                 i = skip_ws(text, i)
#                 if i < len(text) and text[i] == "[":
#                     j = text.find("]", i)
#                     if j < 0:
#                         break
#                     if k == 0 and text[i + 1:j].strip().isdigit():
#                         nargs = int(text[i + 1:j])
#                     i = j + 1
#         i = skip_ws(text, i)
#         body = ""
#         if i < len(text) and text[i] == "{":
#             body, i = read_braced(text, i)
#         if nargs == 0 and re.fullmatch(r"\\[A-Za-z]+", name) and len(body) < 300:
#             if "DeclareMathOperator" in kind:
#                 body = "\\operatorname{" + body.strip() + "}"
#             macros[name[1:]] = body.strip()
#         pos = i
#     out.append(text[pos:])
#     return "".join(out), macros


# def expand_macros(text, macros):
#     if not macros:
#         return text
#     names = sorted(macros, key=len, reverse=True)
#     pat = re.compile(r"\\(" + "|".join(map(re.escape, names)) + r")(?![A-Za-z@])(?:\{\})?")
#     for _ in range(3):
#         new = pat.sub(lambda m: macros[m.group(1)], text)
#         if new == text:
#             break
#         text = new
#     return text


# # =============================================================================
# # 3. Light structural cleaning (LaTeX is preserved)
# # =============================================================================
# TXT_FMT = re.compile(r"\\(?:textbf|textit|emph|texttt|textsc|textrm|textsf|underline|textsl|"
#                      r"mbox|hbox|text|uppercase|lowercase|bf|it|tt)\s*\{([^{}]*)\}")


# def strip_fmt(s):
#     s = re.sub(r"\\multi(?:column|row)\{[^{}]*\}\{[^{}]*\}\{([^{}]*)\}", r"\1", s)
#     for _ in range(4):
#         n = TXT_FMT.sub(r"\1", s)
#         if n == s:
#             break
#         s = n
#     return s


# def replace_figures(t):
#     """Drop graphics but KEEP captions (they often describe the architecture)."""
#     out, pos = [], 0
#     pat = re.compile(r"\\begin\{(figure\*?|wrapfigure|SCfigure|sidewaysfigure)\}")
#     while True:
#         m = pat.search(t, pos)
#         if not m:
#             break
#         end = find_env_end(t, m.group(1), m.end())
#         if not end:
#             break
#         inner = t[m.end():end[0]]
#         caps = []
#         for cm in re.finditer(r"\\caption\*?\s*(?:\[[^\]]*\])?\s*\{", inner):
#             c, _ = read_braced(inner, cm.end() - 1)
#             caps.append("\\caption{" + c + "}")
#         out.append(t[pos:m.start()])
#         out.append("\\begin{figure}\n" + ("\n".join(caps) if caps else "% [figure omitted]") + "\n\\end{figure}")
#         pos = end[1]
#     out.append(t[pos:])
#     return "".join(out)


# def clean_latex(t):
#     t = replace_figures(t)
#     t = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", "% [tikzpicture omitted]", t, flags=re.S)
#     t = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", "", t, flags=re.S)
#     t = re.sub(r"\\includegraphics\*?(?:\[[^\]]*\])?\{[^}]*\}", "", t)
#     t = re.sub(r"\\bibliography(?:style)?\{[^}]*\}|\\printbibliography(?:\[[^\]]*\])?", "", t)
#     t = re.sub(r"\\(?:vspace|hspace|vskip|hskip)\*?\s*\{[^}]*\}", "", t)
#     t = re.sub(r"\\(?:newpage|clearpage|pagebreak|maketitle|tableofcontents|smallskip|medskip|bigskip)\b", "", t)
#     t = re.sub(r"[ \t]+\n", "\n", t)
#     t = re.sub(r"\n{3,}", "\n\n", t)
#     return t.strip("\n")


# def get_title(preamble):
#     m = re.search(r"\\title\s*(?:\[[^\]]*\])?\s*\{", preamble)
#     if not m:
#         return ""
#     t, _ = read_braced(preamble, m.end() - 1)
#     t = re.sub(r"\\(?:thanks|footnote)\{[^{}]*\}", "", t)
#     return re.sub(r"\s+", " ", t).strip()


# # =============================================================================
# # 4. Sections: split (span-preserving), decide what to drop
# # =============================================================================
# HEAD_RE = re.compile(r"\\(chapter|section|subsection|subsubsection|paragraph|subparagraph)(\*?)\s*(?:\[[^\]]*\])?\s*\{")
# LEVELS = {"chapter": 1, "section": 1, "subsection": 2, "subsubsection": 3, "paragraph": 4, "subparagraph": 5}
# APPX_RE = re.compile(r"\\appendix\b|\\begin\{appendices\}|\\(?:sub)?section\*?\s*\{\s*(?:appendix|appendices|supplementary)", re.I)

# DROP_ALWAYS = re.compile(r"checklist|acknowledg|^\W*references?\W*$|bibliograph|author\s+contribution|contribution\s+statement|"
#                          r"broader\s+impact|societal\s+impact|impact\s+statement|ethic(?:s|al)\b|funding|"
#                          r"conflicts?\s+of\s+interest|competing\s+interests|disclosure", re.I)
# DROP_RELATED = re.compile(r"^\W*(?:related\s+works?|prior\s+works?|previous\s+works?|literature\s+review)"
#                           r"(?:\s+and\s+(?:prior|previous)\s+works?)?\W*$", re.I)


# def plain_title(t):
#     t = re.sub(r"\\texorpdfstring\{([^}]*)\}\{[^}]*\}", r"\1", t)
#     t = strip_fmt(t)
#     t = re.sub(r"\\[a-zA-Z]+\*?", "", t).replace("{", "").replace("}", "")
#     return re.sub(r"\s+", " ", t).strip()


# def split_segments(body):
#     app = APPX_RE.search(body)
#     app_start = app.start() if app else None
#     heads = []
#     for m in HEAD_RE.finditer(body):
#         title, end = read_braced(body, m.end() - 1)
#         heads.append(dict(start=m.start(), brace=m.end() - 1, end=end, level=LEVELS[m.group(1)], title_raw=title))
#     segs = []
#     first = heads[0]["start"] if heads else len(body)
#     segs.append(dict(level=0, title="(front matter)", prefix="", title_raw=None, body=body[:first], appendix=False))
#     for k, h in enumerate(heads):
#         nxt = heads[k + 1]["start"] if k + 1 < len(heads) else len(body)
#         segs.append(dict(level=h["level"], title=plain_title(h["title_raw"]), prefix=body[h["start"]:h["brace"] + 1],
#                          title_raw=h["title_raw"], body=body[h["end"]:nxt],
#                          appendix=(app_start is not None and h["start"] >= app_start)))
#     return segs


# SECTION_ALIASES = {
#     "abstract": r"abstract",
#     "introduction": r"introduction",
#     "conclusion": r"conclusion|concluding",
#     "results": r"results?",
#     "related": r"related\s+works?|prior\s+works?|previous\s+works?|literature\s+review",
#     "discussion": r"discussion",
#     "limitations": r"limitations?",
# }


# def parse_section_names(arg):
#     """'abstract,introduction' -> [(name, regex)]. Unknown names are used as regexes on the section title."""
#     out = []
#     for tok in (arg or "").split(","):
#         tok = tok.strip()
#         if not tok or tok.lower() == "none":
#             continue
#         out.append((tok.lower(), re.compile(SECTION_ALIASES.get(tok.lower(), tok), re.I)))
#     return out


# def seg_matches(seg, pats):
#     if seg["level"] == 0:      # front matter == abstract
#         return any(n == "abstract" for n, _ in pats)
#     return any(rx.search(seg["title"]) for _, rx in pats)


# def decide_drops(segs, keep_related, user_drop=()):
#     cur, cur_rel = None, False
#     for s in segs:
#         s["drop"], s["reason"], s["related"] = False, "", False
#         if s["level"] == 0:
#             if seg_matches(s, user_drop):
#                 s["drop"], s["reason"] = True, "dropped_by_option"
#             continue
#         if cur is not None and s["level"] > cur:
#             s["drop"], s["reason"], s["related"] = True, "child_of_dropped", cur_rel
#             continue
#         cur, cur_rel = None, False
#         why = ""
#         if DROP_ALWAYS.search(s["title"]):
#             why = "excluded_section"
#         elif not keep_related and DROP_RELATED.match(s["title"]):
#             why = "related_work"
#         elif seg_matches(s, user_drop):
#             why = "dropped_by_option"
#         if why:
#             s["drop"], s["reason"], cur, cur_rel = True, why, s["level"], (why == "related_work")
#             s["related"] = cur_rel
#     return segs


# # =============================================================================
# # 5. Compute-information detection
# # =============================================================================
# NAMES = (r"A100|H100|H200|H800|A800|H20|B200|GH200|V100|P100|K80|T4|A6000|A5000|A40|A10G?|L40S?|"
#          r"RTX\s?\d{3,4}\w*|GTX\s?\d{3,4}\w*|Titan\s?(?:X|V|RTX|Xp)?|MI\d{3}X?")
# COUNTWORDS = (r"(?i:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|sixteen|twenty|"
#               r"thirty-two|sixty-four)")
# COUNT = r"(?:\d+|" + COUNTWORDS + r")"
# COUNT_SAFE = r"(?<![\w,.])(?P<c>\d+|" + COUNTWORDS + r")(?!\s?-?GB|[\d,])"
# VENDOR = r"(?:NVIDIA|Nvidia|AMD|Google|Intel|Tesla|GeForce|Quadro|Cloud)"
# SPEC = r"(?:\d+\s?-?GB|SXM\d?|PCIe|HBM\d?\w*|NVLink)"
# SPEC_ANY = r"(?:" + SPEC + r"|\(\s*" + SPEC + r"[^)]{0,25}\))"
# ACC = r"(?:(?:" + NAMES + r")s?|TPU[- ]?v?\d\w*(?:-\d+)?|(?i:GPUs?|TPUs?|NPUs?|accelerators?))"
# GEN = (r"GPUs?|TPUs?|NPUs?|NVIDIA|GeForce|Quadro|DGX|HGX|Ampere|Hopper|Blackwell|Gaudi|Trainium|VRAM|"
#        r"supercomputer|HPC|SLURM|compute\s+(?:cluster|nodes?)")

# HW_RE = re.compile(r"\b(?:" + NAMES + r")s?\b|\bTPU[- ]?v?\d\w*|\b(?i:" + GEN + r")\b")
# HW_SPAN = re.compile(
#     r"(?:(?<![\w,.])\b" + COUNT + r"\s*(?:×|x|-)?\s*)?"
#     r"(?:\b(?i:a|an|single|dual|identical|physical)\s+)*"
#     r"(?:" + VENDOR + r"\s+)*(?:" + SPEC + r"[\s-]+)*"
#     r"\b" + ACC + r"\b"
#     r"(?:[\s-]*" + SPEC_ANY + r")*"
#     r"(?:\s+(?i:GPUs?|TPUs?|cards?|chips?|cores?|pods?|devices?|accelerators?)\b)?")
# GEN_MASK = re.compile(r"\b(?i:" + GEN + r")\b")

# TIME_CORE = (r"(?P<n1>\d+(?:\.\d+)?|(?i:half\s+a|a|an|one|two|three|four|five|six|seven|eight|nine|ten|twelve|twenty))"
#              r"(?:\s*(?:--|-|–|—|to)\s*(?P<n2>\d+(?:\.\d+)?))?\s*[- ]?"
#              r"(?P<u>hours?|hrs?|h|days?|weeks?|minutes?|mins?|months?)\b")
# TIME_RE = re.compile(r"(?:(?:about|approximately|around|roughly|nearly|over|under|within|almost|up\s+to|"
#                      r"less\s+than|more\s+than|~|≈)\s*)?(?<![\w.])" + TIME_CORE, re.I)
# GPUH_RE = re.compile(r"(?:(?:~|≈|about|approximately|around|roughly|nearly|over|under)\s*)?"
#                      r"(?P<n>\d[\d,]*(?:\.\d+)?)\s*(?P<k>[kKM])?\s*"
#                      r"(?:(?:" + NAMES + r")|GPU|TPU|chip|core)s?[- ]?(?:(?:GPU|TPU)[- ]?)?(?P<u>hours?|hrs?|days?)\b")
# THRU_RE = re.compile(r"\d+(?:\.\d+)?\s*[kK]?\s*(?:it/s|iters?/s|"
#                      r"(?:samples?|tokens?|images?|img|steps?)\s*(?:/|per)\s*(?:s|sec|second)\b|s/it\b|s/iter\b|sec/iter\b|"
#                      r"seconds?\s+per\s+(?:iteration|step|epoch|batch))", re.I)
# DATA_SPAN = re.compile(r"\d+(?:\.\d+)?\s*[kKM]?\s*(?:hours?|hrs?|days?|minutes?)\s+(?:of\s+)?(?:speech|audio|video|"
#                        r"recordings?|footage|music|conversations?|dialogues?|driving|sensor|labeled|annotated|data|text|"
#                        r"content|captured|collected|of\s+(?:collection|recording|observation|logs?|history))", re.I)
# TRAIN_RE = re.compile(r"\b(?:train(?:ed|ing|s)?|takes?|took|taking|requires?|required|runs?|ran|running|cost|"
#                       r"converge[sd]?|fine-?tun\w*|pre-?train\w*|spent|elapsed|finish(?:es|ed)?|completes?|"
#                       r"experiments?|optimi[sz]\w*)\b", re.I)
# INFER_RE = re.compile(r"inference|test(?:ing)?\s+time|evaluat|sampling|generation|latency|decod|per\s+image|"
#                       r"per\s+sample|per\s+query", re.I)
# PER_UNIT_RE = re.compile(r"per\s+(?:epoch|iteration|step|batch)|each\s+(?:epoch|iteration|step)|/\s*epoch", re.I)
# MEM_NUM = re.compile(r"\b\d+(?:\.\d+)?\s?(?:GB|GiB|TB)\b")
# MEM_WORD = re.compile(r"\bVRAM\b|\bHBM|GPU\s+memory|device\s+memory|peak\s+(?:GPU\s+)?memory|training\s+memory|"
#                       r"memory\s+per\s+(?:GPU|device)|(?:GPU|device)s?\s+with\s+\d", re.I)
# MEM_CTX = re.compile(r"GPU|memory|VRAM|HBM|card|device|each|per\b", re.I)
# RAM_RE = re.compile(r"\d+(?:\.\d+)?\s?(?:GB|GiB|TB)\s+(?:of\s+)?(?:system\s+|host\s+|CPU\s+)?RAM", re.I)


# def mem_hits(s, hw):
#     hits = []
#     for m in MEM_NUM.finditer(s):
#         win = s[max(0, m.start() - 40):m.end() + 40]
#         if MEM_WORD.search(win) or (hw and MEM_CTX.search(win)):
#             hits.append(m)
#     return hits


# def has_hw(s):
#     return bool(HW_RE.search(s))


# def has_time(s):
#     s2 = DATA_SPAN.sub(" ", s)
#     if GPUH_RE.search(s2) or THRU_RE.search(s2):
#         return True
#     return bool(TIME_RE.search(s2)) and bool(TRAIN_RE.search(s2) or HW_RE.search(s2))


# def has_mem(s):
#     return bool(mem_hits(s, has_hw(s)))


# def norm(u):
#     """Light normalisation for detection/masking (does not touch non-compute text)."""
#     u = re.sub(r"\$\s*\\times\s*\$", "×", u).replace("\\times", "×")
#     for a in ("~", "\\,", "\\;", "\\ "):
#         u = u.replace(a, " ")
#     u = u.replace("\\!", "").replace("\\-", "")
#     return strip_fmt(u)


# def plain(u):
#     u = re.sub(r"\\(?:cite[a-zA-Z]*|ref|eqref|cref|Cref|label)\*?(?:\[[^\]]*\])*\{[^}]*\}", "", u)
#     u = re.sub(r"\\item\s*(?:\[[^\]]*\])?", "", u)
#     u = re.sub(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?", "", u)
#     u = norm(u).replace("\\%", "%").replace("\\&", "&").replace("\\_", "_")
#     u = re.sub(r"\\[a-zA-Z]+\*?", "", u).replace("{", "").replace("}", "").replace("$", "")
#     return re.sub(r"\s+", " ", u).strip()


# def mask_text(n, ph):
#     """Span-level masking of compute info in a normalised statement."""
#     hw, tm = has_hw(n), has_time(n)
#     saved = []

#     def sv(m):
#         saved.append(m.group(0))
#         return "\x05" + "".join(_ENC[int(d)] for d in str(len(saved) - 1)) + "\x06"
#     n = DATA_SPAN.sub(sv, n)
#     n = GPUH_RE.sub(ph, n)
#     n = THRU_RE.sub(ph, n)
#     n = HW_SPAN.sub(ph, n)
#     n = GEN_MASK.sub(ph, n)
#     if tm or hw:
#         n = TIME_RE.sub(ph, n)
#     hits = mem_hits(n, hw)
#     for m in reversed(hits):
#         n = n[:m.start()] + ph + n[m.end():]
#     return re.sub(r"\x05([QRSTUVWXYZ]+)\x06", lambda m: saved[int("".join(str(_ENC.index(c)) for c in m.group(1)))], n)


# def fallback_unit(unit, ph):
#     toks = re.findall(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?|\\item\b", unit)
#     opens = "".join(t + "\n" for t in toks if not t.startswith("\\end"))
#     closes = "".join("\n" + t for t in toks if t.startswith("\\end"))
#     return opens + ph + closes


# class Ctx:
#     def __init__(self, ph):
#         self.ph, self.statements, self.n_spans, self.n_fallback = ph, [], 0, 0

#     def add(self, sec, app, types, norm_text, shown):
#         self.statements.append(dict(section=sec, appendix=app, types=types, norm=norm_text,
#                                     statement=shown, order=len(self.statements)))


# def process_unit(unit, ctx, sec, app):
#     if not unit.strip():
#         return unit
#     n = norm(unit)
#     hw, tm, me = has_hw(n), has_time(n), has_mem(n)
#     if not (hw or tm or me):
#         return unit
#     masked = mask_text(n, ctx.ph)
#     if has_hw(masked) or has_time(masked) or has_mem(masked):
#         masked = fallback_unit(unit, ctx.ph)
#         ctx.n_fallback += 1
#     ctx.n_spans += masked.count(ctx.ph)
#     types = [k for k, v in (("hardware", hw), ("time", tm), ("memory", me)) if v]
#     ctx.add(sec, app, types, plain(n), plain(n))
#     lead = unit[:len(unit) - len(unit.lstrip())]
#     trail = unit[len(unit.rstrip()):]
#     return lead + masked.strip() + trail


# # -------- prose: sentence-level scan, span masking, structure preserved --------
# ABBR = ["e.g.", "i.e.", "et al.", "Fig.", "Figs.", "Eq.", "Eqs.", "Sec.", "vs.", "cf.", "approx.", "No.", "Tab.", "Alg."]
# SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\\$\[])|\n(?=\\item)")


# def process_prose(text, ctx, sec, app):
#     out = []
#     for para in re.split(r"(\n\s*\n)", text):
#         if not para.strip():
#             out.append(para)
#             continue
#         p = para
#         for a in ABBR:
#             p = p.replace(a, a.replace(".", "\x04"))
#         pieces, last = [], 0
#         for m in SPLIT_RE.finditer(p):
#             pieces.append((p[last:m.start()], p[m.start():m.end()]))
#             last = m.end()
#         pieces.append((p[last:], ""))
#         out.append("".join(process_unit(u.replace("\x04", "."), ctx, sec, app) + sep.replace("\x04", ".")
#                            for u, sep in pieces))
#     return "".join(out)


# # -------- code listings --------
# CODE_RE = re.compile(r"\bnum_?gpus?\b|\bn_?gpus?\b|\bgpus?\b|nproc|world[_-]?size|CUDA_VISIBLE_DEVICES|num_?nodes|\bnnodes\b|"
#                      r"sbatch|#SBATCH|--time|--gres|slurm|--mem\b|--partition|\bdevices\s*[:=]\s*\d+|\bnodes\s*[:=]", re.I)


# def process_code(block, ctx, sec, app):
#     lines = block.split("\n")
#     for i, ln in enumerate(lines):
#         if CODE_RE.search(ln) or has_hw(ln):
#             ctx.add(sec, app, ["code"], ln.strip(), ln.strip())
#             lines[i] = re.match(r"\s*", ln).group(0) + ctx.ph
#             ctx.n_spans += 1
#     return "\n".join(lines)


# # -------- tables: column / row / cell masking, LaTeX preserved --------
# RULES = (r"\\(?:hline|toprule|midrule|bottomrule|cline\{[^}]*\}|cmidrule(?:\([^)]*\))?\{[^}]*\}|"
#          r"specialrule\{[^}]*\}\{[^}]*\}\{[^}]*\}|rowcolor(?:\[[^\]]*\])?\{[^}]*\}|noalign\{[^}]*\})")
# HDR_RE = re.compile(r"GPU[- ]?(?:hours?|days?)|(?:training|train)\s+(?:time|cost)|wall[- ]?clock|"
#                     r"time\s*\(\s*(?:h|hrs?|hours?|days?|min)\s*\)|^\s*hours?\s*$|"
#                     r"memory\s*\(\s*(?:GB|GiB|MB)\s*\)|peak\s+(?:GPU\s+)?memory|GPU\s+memory|VRAM|#\s*GPUs?|"
#                     r"^\s*GPUs?\s*$|^\s*hardware\s*$|accelerators?", re.I)
# ROW_RE = re.compile(r"^\s*(?:#\s*)?(?:GPUs?(?:\s*(?:type|model|hours?|days?|memory|count))?|hardware|accelerators?|"
#                     r"compute(?:\s+resources?)?|training\s+(?:time|cost|hours?)|wall[- ]?clock(?:\s+time)?|"
#                     r"total\s+(?:training\s+)?(?:time|compute)|(?:peak\s+)?(?:GPU\s+)?memory|VRAM)\b", re.I)


# def pcell(c):
#     c = re.sub(RULES, "", c)
#     c = strip_fmt(c)
#     c = re.sub(r"\\[a-zA-Z]+\*?", "", c).replace("{", "").replace("}", "").replace("$", "")
#     return re.sub(r"\s+", " ", c).strip()


# def map_cell(c, fn):
#     m = re.match(r"^((?:\s|" + RULES + r")*)(.*?)(\s*)$", c, re.S)
#     pre, core, post = m.group(1), m.group(2), m.group(3)
#     return c if not core.strip() else pre + fn(core) + post


# def process_tabular(block, name, ctx, sec, app):
#     j = len("\\begin{" + name + "}")
#     if name in ("tabular*", "tabularx"):
#         j = skip_ws(block, j)
#         if j < len(block) and block[j] == "{":
#             _, j = read_braced(block, j)
#     j = skip_ws(block, j)
#     if j < len(block) and block[j] == "[":
#         k = block.find("]", j)
#         j = k + 1 if k > 0 else j
#     j = skip_ws(block, j)
#     if j < len(block) and block[j] == "{":
#         _, j = read_braced(block, j)
#     end_tag = "\\end{" + name + "}"
#     prefix, inner = block[:j], block[j:len(block) - len(end_tag)]
#     parts = re.split(r"(\\\\(?:\s*\[[^\]]*\])?)", inner)
#     rows, seps = parts[0::2], parts[1::2]
#     cells = [re.split(r"(?<!\\)&", r) for r in rows]
#     hdr_rows, hdr_cols = [], set()
#     for ri, row in enumerate(cells[:3]):
#         if len(row) > 1 and ROW_RE.match(pcell(row[0])) and any(re.search(r"\d", pcell(c)) for c in row[1:]):
#             continue
#         hit = [ci for ci, c in enumerate(row) if HDR_RE.search(pcell(c))]
#         if hit:
#             hdr_rows.append(ri)
#             hdr_cols.update(hit)
#     last_hdr = max(hdr_rows) if hdr_rows else -1
#     hdr_plain = " | ".join(pcell(c) for c in cells[hdr_rows[0]]) if hdr_rows else ""
#     ph = ctx.ph
#     for ri, row in enumerate(cells):
#         changed = False
#         label_row = (len(row) > 1 and bool(ROW_RE.match(pcell(row[0]))) and ri not in hdr_rows
#                      and any(re.search(r"\d", pcell(c)) for c in row[1:]))
#         for ci in range(len(row)):
#             if ci == 0 and not (len(row) == 1):
#                 pass
#             if (ci in hdr_cols and ri > last_hdr and ci > 0) or (label_row and ci > 0):
#                 new = map_cell(row[ci], lambda core: ph)
#             else:
#                 new = map_cell(row[ci], lambda core: core)
#                 core = pcell(row[ci])
#                 n = norm(row[ci])
#                 if core and not (HDR_RE.search(core) or ROW_RE.match(core)) and (has_hw(n) or has_time(n) or has_mem(n)):
#                     new = map_cell(row[ci], lambda c: mask_text(norm(c), ph) if not (
#                         has_hw(mask_text(norm(c), ph)) or has_time(mask_text(norm(c), ph))) else ph)
#             if new != row[ci]:
#                 row[ci] = new
#                 changed = True
#                 ctx.n_spans += 1
#         if changed:
#             orig_plain = " | ".join(pcell(c) for c in re.split(r"(?<!\\)&", rows[ri]))
#             shown = ("(columns: " + hdr_plain + ") " if hdr_plain else "") + orig_plain
#             ctx.add(sec, app, ["table"], orig_plain, shown)
#     rebuilt = "".join("&".join(row) + (seps[i] if i < len(seps) else "") for i, row in enumerate(cells))
#     return prefix + rebuilt + end_tag


# MATH_RE = re.compile(r"\\begin\{(equation\*?|align\*?|eqnarray\*?|gather\*?|multline\*?|displaymath|flalign\*?)\}.*?\\end\{\1\}"
#                      r"|\$\$.*?\$\$|\\\[.*?\\\]", re.S)
# CODE_ENV_RE = re.compile(r"\\begin\{(verbatim\*?|lstlisting|minted|Verbatim|alltt)\}(?:\[[^\]]*\])?(?:\{[^}]*\})?.*?\\end\{\1\}", re.S)
# TAB_BEGIN = re.compile(r"\\begin\{(tabular\*?|tabularx|longtable)\}")


# def process_text(text, ctx, sec, app):
#     store = []

#     def keep(s):
#         store.append(s)
#         return _tok(len(store) - 1)

#     text = CODE_ENV_RE.sub(lambda m: keep(process_code(m.group(0), ctx, sec, app)), text)
#     out, pos = [], 0
#     while True:
#         m = TAB_BEGIN.search(text, pos)
#         if not m:
#             break
#         end = find_env_end(text, m.group(1), m.end())
#         if not end:
#             break
#         out.append(text[pos:m.start()])
#         out.append(keep(process_tabular(text[m.start():end[1]], m.group(1), ctx, sec, app)))
#         pos = end[1]
#     out.append(text[pos:])
#     text = "".join(out)
#     text = MATH_RE.sub(lambda m: keep(m.group(0)), text)
#     text = process_prose(text, ctx, sec, app)
#     return _restore(text, store)


# # =============================================================================
# # 6. Structured compute metadata  ->  compute.json
# # =============================================================================
# W2N = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
#        "ten": 10, "eleven": 11, "twelve": 12, "sixteen": 16, "twenty": 20, "thirty-two": 32, "sixty-four": 64,
#        "a": 1, "an": 1, "half a": 0.5}
# UNIT_H = {"h": 1, "hr": 1, "hrs": 1, "hour": 1, "hours": 1, "day": 24, "days": 24, "week": 168, "weeks": 168,
#           "minute": 1 / 60, "minutes": 1 / 60, "min": 1 / 60, "mins": 1 / 60, "month": 720, "months": 720}


# def to_num(tok):
#     tok = re.sub(r"\s+", " ", tok.strip().lower())
#     if tok in W2N:
#         return W2N[tok]
#     try:
#         return float(tok)
#     except ValueError:
#         return None


# def canon_gpu(tok):
#     t = re.sub(r"\s+", " ", tok.strip())
#     m = re.match(r"RTX ?(\d{3,4}\w*)", t)
#     if m:
#         return "NVIDIA GeForce RTX " + m.group(1)
#     m = re.match(r"GTX ?(\d{3,4}\w*)", t)
#     if m:
#         return "NVIDIA GeForce GTX " + m.group(1)
#     if t.startswith("Titan"):
#         return "NVIDIA " + t
#     if t.startswith("MI"):
#         return "AMD Instinct " + t
#     if t in ("A6000", "A5000"):
#         return "NVIDIA RTX " + t
#     return "NVIDIA " + t


# NAME_TOK = re.compile(r"\b(" + NAMES + r")s?\b")
# TPU_TOK = re.compile(r"\bTPU[- ]?v?(\d\w*)(?:-\d+)?")
# HWTOK = r"(?:" + VENDOR + r"\s+)*(?:" + SPEC + r"[\s-]+)*"
# NUM_GPU = [
#     re.compile(COUNT_SAFE + r"\s*(?:×|x|-)?\s*(?:(?i:a|an|single|dual|identical|physical)\s+)*" + HWTOK +
#                r"(?:(?:" + NAMES + r")s?[\s-]*(?:" + SPEC_ANY + r"[\s-]*)*)?(?i:GPUs?|cards?|accelerators?)\b"),
#     re.compile(COUNT_SAFE + r"\s*(?:×|x|-)\s*" + HWTOK + r"(?:" + NAMES + r")s?\b"),
#     re.compile(COUNT_SAFE + r"\s+" + HWTOK + r"(?:" + NAMES + r")s\b"),
# ]
# SINGLE_GPU = re.compile(r"\b(?i:a|one|single)\s+(?:(?i:single)\s+)?" + HWTOK + r"(?:(?:" + NAMES + r")\s+)?(?i:GPU|card)\b|"
#                         r"\b(?i:single)\s+" + HWTOK + r"(?:" + NAMES + r")\b")
# NUM_TPU = re.compile(r"\b(?P<c>\d+)\s*(?:×|x)?\s*(?:Cloud\s+)?TPUs?\b", re.I)


# def prio(sec, app):
#     if re.search(r"checklist", sec, re.I):
#         return 3
#     if re.search(r"implement|set-?up|setting|detail|hyper|training|experiment|reproduc|compute|resource", sec, re.I):
#         return 0
#     return 1 if app else 2


# def fmt_num(x):
#     return ("%g" % x)


# def build_compute_json(paper_id, statements):
#     st = sorted(statements, key=lambda s: (prio(s["section"], s["appendix"]), s["order"]))
#     gpus, tpus, nums, ntpu, mems, durs, gph = [], [], [], [], [], [], []

#     def add(lst, v):
#         if v is not None and v not in lst:
#             lst.append(v)

#     for s in st:
#         n = s["norm"]
#         for m in NAME_TOK.finditer(n):
#             add(gpus, canon_gpu(m.group(1)))
#         for m in TPU_TOK.finditer(n):
#             add(tpus, "Google TPU v" + m.group(1))
#         for rx in NUM_GPU:
#             for m in rx.finditer(n):
#                 c = to_num(m.group("c"))
#                 if c and c == int(c) and 1 <= c <= 100000:
#                     add(nums, int(c))
#         if SINGLE_GPU.search(n):
#             add(nums, 1)
#         for m in NUM_TPU.finditer(n):
#             add(ntpu, int(m.group("c")))
#         if has_hw(n) and not RAM_RE.search(n):
#             for m in mem_hits(n, True):
#                 if re.search(r"(?i)peak|usage|consum|footprint|occup|requir|uses?", n[max(0, m.start() - 25):m.start()]):
#                     continue
#                 add(mems, re.sub(r"\s+", " ", m.group(0).replace("GiB", "GB")).replace("GB", " GB").replace("  ", " ").strip())
#         for m in re.finditer(r"GPU[- ]?(?P<u>hours?|days?)\s*\|\s*(?P<n>\d[\d,]*(?:\.\d+)?)", n, re.I):
#             v = float(m.group("n").replace(",", "")) * (24 if m.group("u").lower().startswith("day") else 1)
#             add(gph, int(v) if v == int(v) else round(v, 2))
#         n2 = DATA_SPAN.sub(" ", n)
#         for m in GPUH_RE.finditer(n2):
#             v = float(m.group("n").replace(",", ""))
#             v *= {"k": 1e3, "K": 1e3, "M": 1e6}.get(m.group("k") or "", 1)
#             if m.group("u").lower().startswith("day"):
#                 v *= 24
#             add(gph, int(v) if v == int(v) else round(v, 2))
#         rest = GPUH_RE.sub(" ", n2)
#         if (INFER_RE.search(rest) and not re.search(r"\btrain", rest, re.I)) or PER_UNIT_RE.search(rest):
#             continue
#         if TIME_RE.search(rest) and (TRAIN_RE.search(rest) or has_hw(rest)):
#             for m in TIME_RE.finditer(rest):
#                 n1, n2_, u = to_num(m.group("n1")), m.group("n2"), m.group("u").lower()
#                 if n1 is None or u not in UNIT_H:
#                     continue
#                 hi = float(n2_) if n2_ else n1
#                 unit = u if u in ("h", "hr", "hrs") and False else u
#                 canon_u = {"h": "hours", "hr": "hours", "hrs": "hours", "mins": "minutes", "min": "minutes"}.get(u, u)
#                 txt = (fmt_num(n1) + ("-" + fmt_num(hi) if n2_ else "") + " " + canon_u)
#                 if not any(d["text"] == txt for d in durs):
#                     durs.append(dict(text=txt, hours=round(hi * UNIT_H[u], 3), section=s["section"]))

#     flags = []
#     prim_gpu = gpus[:1] if False else gpus
#     num_gpus = nums[0] if nums else None
#     duration = durs[0] if durs else None
#     gpu_hours, derived = (gph[0] if gph else None), False
#     if gpu_hours is None and num_gpus and len(durs) == 1 and len(nums) == 1:
#         gpu_hours, derived = round(num_gpus * durs[0]["hours"], 2), True
#         gpu_hours = int(gpu_hours) if gpu_hours == int(gpu_hours) else gpu_hours
#     if len(gpus) > 1: flags.append("multiple_gpu_types")
#     if len(nums) > 1: flags.append("multiple_num_gpus")
#     if len(durs) > 1: flags.append("multiple_durations")
#     if len(gph) > 1: flags.append("multiple_gpu_hours")
#     if derived: flags.append("gpu_hours_derived")
#     if not gpus and not tpus: flags.append("no_accelerator_named")
#     if num_gpus is None and not ntpu: flags.append("no_device_count")
#     if duration is None and gpu_hours is None: flags.append("no_training_time")
#     seen, source = set(), []
#     for s in sorted(statements, key=lambda s: s["order"]):
#         key = re.sub(r"\s+", " ", s["statement"]).lower()
#         if key in seen or not key:
#             continue
#         seen.add(key)
#         source.append(dict(section=s["section"], statement=s["statement"], types=s["types"], appendix=s["appendix"]))
#     needs_review = bool(set(flags) & {"multiple_gpu_types", "multiple_num_gpus", "multiple_durations",
#                                       "multiple_gpu_hours", "no_accelerator_named", "no_training_time",
#                                       "no_device_count"})
#     return {
#         "paper_id": paper_id,
#         "hardware": {
#             "gpu": gpus,
#             "num_gpus": num_gpus,
#             "memory": mems[0] if mems else None,
#             "tpu": tpus,
#             "num_tpus": ntpu[0] if ntpu else None,
#         },
#         "training": {
#             "duration": duration["text"] if duration else None,
#             "duration_hours": duration["hours"] if duration else None,
#             "gpu_hours": gpu_hours,
#             "gpu_hours_derived": derived,
#         },
#         "source": source,
#         "candidates": {"num_gpus": nums, "memory": mems, "durations": durs, "gpu_hours": gph},
#         "flags": flags,
#         "needs_manual_review": needs_review,
#     }


# # =============================================================================
# # 7. Validation helpers
# # =============================================================================
# def brace_delta(t):
#     t = re.sub(r"\\[{}]", "", t)
#     return t.count("{") - t.count("}")


# def env_imbalance(t):
#     c = {}
#     for m in re.finditer(r"\\(begin|end)\{([^}]*)\}", t):
#         c[m.group(2)] = c.get(m.group(2), 0) + (1 if m.group(1) == "begin" else -1)
#     return sorted(k for k, v in c.items() if v != 0)


# def leak_audit(text, ph):
#     """Scan final text sentence-by-sentence for anything compute-like that survived."""
#     res = []
#     scan = MATH_RE.sub(" ", text)
#     for ln in scan.split("\n"):
#         for unit in SPLIT_RE.split(ln):
#             u = norm(unit.replace(ph, ""))
#             if ph in unit:      # generic words next to a placeholder (e.g. a "GPU hours" row label) are fine
#                 u = GEN_MASK.sub("", u)
#             if u.strip() and (has_hw(u) or has_time(u) or has_mem(u)):
#                 res.append(unit.strip()[:200])
#     return res


# # =============================================================================
# # 7b. --filter-sections : sentence-level relevance filter (LaTeX structure preserved)
# # =============================================================================
# FILTER_EXEMPT = re.compile(r"implement|set-?up|setting|detail|hyper-?param|configur|dataset|training|architecture|"
#                            r"baseline|protocol", re.I)

# # a sentence is kept if it carries a concrete fact that matters for compute estimation
# FACT_RE = re.compile(
#     r"learning\s*rate|\blr\b|batch\s*size|optimi[sz]|\bAdam\w*|\bSGD\b|epochs?|warm-?up|weight\s*decay|dropout|schedul|"
#     r"gradient\s+(?:clip|accum|checkpoint)|mixed[- ]precision|\bbf16\b|\bfp16\b|\bfp32\b|\bseeds?\b|"
#     r"parameters|\bparams\b|layers?\b|hidden|embedding|\bheads?\b|dimension|\bdim\b|width|depth|"
#     r"sequence\s*length|context\s*length|vocab|resolution|patch\s*size|kernel|channels|"
#     r"backbone|architecture|encoder|decoder|transformer|\bU-?Net\b|ResNet|\bViT\b|BERT|LLaMA|GPT|diffusion|LoRA|"
#     r"pre-?train|fine-?tun|checkpoint|"
#     r"data\s?sets?|benchmarks?|corpus|corpora|"
#     r"consists?\s+of|contains?|comprises?|composed\s+of|collected|annotated|"
#     r"\d[\d,.]*\s*[kKMBG]?\s*(?:images?|samples?|examples?|tokens?|sentences?|documents?|classes|categories|videos?|"
#     r"clips?|frames|pairs|queries|users?|items?|nodes|edges|molecules|proteins|steps|iterations)\b|"
#     r"averaged\s+over|\d+\s+(?:runs|trials|seeds|random)|ablat|vary(?:ing)?|scal(?:e|ing)\b|"
#     r"FLOPs?|\bMACs?\b", re.I)
# # tables are kept only if a header / first-column cell looks like a size or hyper-parameter
# TABLE_KEEP_RE = re.compile(
#     r"param|layers?|\bheads?\b|hidden|\bdim|width|depth|learning\s*rate|\blr\b|batch|epochs?|steps?|iterations?|optimi|"
#     r"weight\s*decay|dropout|warm-?up|schedul|seq(?:uence)?\.?\s*len|context|resolution|vocab|rank|size|samples|images|"
#     r"tokens|classes|data\s?set|hyper|seeds?|FLOPs?|\bMACs?\b|statistics|#\s*(?:train|test|val)", re.I)
# CAPTION_KEEP_RE = re.compile(r"hyper-?param|configuration|architecture|data\s?set\s+(?:statistics|details)|statistics|"
#                              r"model\s+(?:size|details)|settings?|implementation", re.I)
# STRUCT_RE = re.compile(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?|\\item\b|\\appendix\b|\\label\{[^}]*\}")
# FIG_ENV_RE = re.compile(r"\\begin\{figure\}.*?\\end\{figure\}", re.S)
# TABLE_ENV_RE = re.compile(r"\\begin\{(table\*?)\}.*?\\end\{\1\}", re.S)


# def assign_policies(segs, filter_pats):
#     """Set s['policy'] to keep / filter / drop. Children of a filtered section are filtered too,
#     except implementation-like subsections (setup, details, hyper-parameters, datasets ...)."""
#     cur = None
#     for s in segs:
#         if s["level"] and cur is not None and s["level"] <= cur and not seg_matches(s, filter_pats):
#             cur = None
#         if s["drop"]:
#             s["policy"] = "drop"
#             continue
#         s["policy"] = "keep"
#         if s["level"] == 0:
#             if seg_matches(s, filter_pats):
#                 s["policy"] = "filter"
#             continue
#         if seg_matches(s, filter_pats):
#             s["policy"], cur = "filter", s["level"]
#         elif cur is not None and not FILTER_EXEMPT.search(s["title"]):
#             s["policy"] = "filter"
#     return segs


# def captions_of(block):
#     caps = []
#     for cm in re.finditer(r"\\caption\*?\s*(?:\[[^\]]*\])?\s*\{", block):
#         c, _ = read_braced(block, cm.end() - 1)
#         caps.append(c)
#     return caps


# def tabular_cells(block, name):
#     j = len("\\begin{" + name + "}")
#     if name in ("tabular*", "tabularx"):
#         j = skip_ws(block, j)
#         if j < len(block) and block[j] == "{":
#             _, j = read_braced(block, j)
#     j = skip_ws(block, j)
#     if j < len(block) and block[j] == "[":
#         k = block.find("]", j)
#         j = k + 1 if k > 0 else j
#     j = skip_ws(block, j)
#     if j < len(block) and block[j] == "{":
#         _, j = read_braced(block, j)
#     inner = re.sub(RULES, "", block[j:len(block) - len("\\end{" + name + "}")])
#     return [re.split(r"(?<!\\)&", r) for r in re.split(r"\\\\(?:\s*\[[^\]]*\])?", inner)]


# def table_is_relevant(block):
#     if any(CAPTION_KEEP_RE.search(plain(c)) for c in captions_of(block)):
#         return True
#     for m in TAB_BEGIN.finditer(block):
#         end = find_env_end(block, m.group(1), m.end())
#         if not end:
#             continue
#         rows = tabular_cells(block[m.start():end[1]], m.group(1))
#         probe = rows[:2] + [[r[0]] for r in rows[2:]]          # header rows + first column
#         if any(TABLE_KEEP_RE.search(pcell(c)) for row in probe for c in row):
#             return True
#     return False


# def filter_relevant(text):
#     """Sentence-level relevance filter. Returns (new_text, [(kind, snippet), ...] of removed items).
#     Figures / tables / equations / code are handled as atomic blocks; LaTeX environments are preserved."""
#     removed, store = [], []

#     def keep(x):
#         store.append(x)
#         return _tok(len(store) - 1)

#     def fig(m):
#         cap = " ".join(plain(c) for c in captions_of(m.group(0)))
#         if FACT_RE.search(cap):
#             return keep(m.group(0))
#         removed.append(("figure", cap[:200]))
#         return ""

#     def tab(m):
#         blk = m.group(0)
#         if table_is_relevant(blk):
#             return keep(blk)
#         removed.append(("table", " ".join(plain(c) for c in captions_of(blk))[:200] or "(no caption)"))
#         return ""

#     text = FIG_ENV_RE.sub(fig, text)
#     text = TABLE_ENV_RE.sub(tab, text)
#     out, pos = [], 0
#     while True:                                                  # bare tabulars outside a table env
#         m = TAB_BEGIN.search(text, pos)
#         if not m:
#             break
#         end = find_env_end(text, m.group(1), m.end())
#         if not end:
#             break
#         blk = text[m.start():end[1]]
#         out.append(text[pos:m.start()])
#         if table_is_relevant(blk):
#             out.append(keep(blk))
#         else:
#             removed.append(("table", "(bare tabular)"))
#         pos = end[1]
#     out.append(text[pos:])
#     text = "".join(out)
#     text = CODE_ENV_RE.sub(lambda m: keep(m.group(0)), text)
#     text = MATH_RE.sub(lambda m: keep(m.group(0)), text)

#     res = []
#     for para in re.split(r"(\n\s*\n)", text):
#         if not para.strip():
#             res.append(para)
#             continue
#         p = para
#         for a in ABBR:
#             p = p.replace(a, a.replace(".", "\x04"))
#         pieces, last = [], 0
#         for m in SPLIT_RE.finditer(p):
#             pieces.append((p[last:m.start()], p[m.start():m.end()]))
#             last = m.end()
#         pieces.append((p[last:], ""))
#         rebuilt = []
#         for u, sep in pieces:
#             u, sep = u.replace("\x04", "."), sep.replace("\x04", ".")
#             core = _TOK_RE.sub("", STRUCT_RE.sub("", u)).strip()
#             if not core or FACT_RE.search(plain(u)):
#                 rebuilt.append(u + sep)
#             else:
#                 removed.append(("sentence", plain(u)[:200]))
#                 toks = [t for t in STRUCT_RE.findall(u) if not t.startswith(("\\item", "\\label"))]
#                 rebuilt.append("".join(toks) + sep)
#         res.append("".join(rebuilt))
#     text = _restore("".join(res), store)
#     text = re.sub(r"\\begin\{(itemize|enumerate|description|abstract)\}\s*\\end\{\1\}", "", text)
#     text = re.sub(r"[ \t]+\n", "\n", text)
#     text = re.sub(r"\n{3,}", "\n\n", text)
#     return text, removed


# # =============================================================================
# # 8. Per-paper pipeline
# # =============================================================================
# def process_paper(paper_dir, paper_id, out_dir, opts):
#     os.makedirs(out_dir, exist_ok=True)
#     ph = opts.placeholder
#     log = {"paper_id": paper_id, "script_version": SCRIPT_VERSION, "warnings": []}
#     src = build_full_text(paper_dir, opts.include_orphans)
#     log.update(main_file=src["main_file"], supplementary_files=src["supplementary"],
#                unincluded_tex_files=src["orphans"], unresolved_inputs=src["missing_inputs"],
#                source_sha256=src["sha256"])
#     if src["orphans"] and not opts.include_orphans:
#         log["warnings"].append("unincluded_tex_files:%d" % len(src["orphans"]))
#     if src["missing_inputs"]:
#         log["warnings"].append("unresolved_inputs:%d" % len(src["missing_inputs"]))

#     full, macros = extract_macros(src["text"])
#     full = expand_macros(full, macros)
#     pre, body, _ = split_doc(full)
#     title = get_title(pre)
#     body = clean_latex(body)

#     segs = decide_drops(split_segments(body), opts.keep_related, parse_section_names(opts.drop_sections))
#     assign_policies(segs, parse_section_names(opts.filter_sections))
#     ctx = Ctx(ph)
#     kept_pre, kept_post, pieces = [], [], []
#     filtered_out = []

#     # title is scanned/masked too
#     title_m = process_unit(title, ctx, "(title)", False) if title else ""

#     for s in segs:
#         sec = s["title"] if s["level"] else "Abstract / front matter"
#         # statements in "Related Work" describe OTHER papers -> not recorded in compute.json
#         c = Ctx(ph) if s["related"] else ctx
#         masked_title = process_unit(s["title_raw"], c, sec, s["appendix"]) if s["title_raw"] else None
#         masked_body = process_text(s["body"], c, sec, s["appendix"])        # every section is scanned
#         if s["drop"]:
#             if APPX_RE.search(s["body"]):
#                 pieces.append("\n\\appendix\n")
#             continue
#         if s["policy"] == "filter":                 # --filter-sections (after masking, so compute.json is unaffected)
#             new_body, removed = filter_relevant(masked_body)
#             if brace_delta(new_body) != brace_delta(masked_body) or env_imbalance(new_body) != env_imbalance(masked_body):
#                 s["filter_note"] = "aborted_unbalanced"        # keep the section unfiltered rather than break LaTeX
#             else:
#                 masked_body = new_body
#                 s["filter_removed"] = len(removed)
#                 filtered_out += [dict(section=sec, kind=k, text=t) for k, t in removed]
#                 if not masked_body.strip():
#                     s["filter_note"] = "emptied_by_filter"
#                     continue
#         seg_txt = (s["prefix"] + masked_title + "}" if masked_title is not None else "") + masked_body
#         pieces.append(seg_txt)
#         kept_pre.append((s["prefix"] + s["title_raw"] + "}" if s["title_raw"] is not None else "") + s["body"])
#         kept_post.append(seg_txt)

#     header = "%% paper_id: %s\n%% compute information is masked as %s\n" % (paper_id, ph)
#     input_tex = header + ("\\title{" + title_m + "}\n\n" if title_m else "") + "".join(pieces).strip() + "\n"
#     input_tex = re.sub(r"\n{3,}", "\n\n", input_tex)

#     # ---- validation ----
#     if brace_delta("".join(kept_pre)) != brace_delta("".join(kept_post)):
#         log["warnings"].append("brace_balance_changed_by_masking")
#     bad = env_imbalance(input_tex)
#     if bad:
#         log["warnings"].append("unbalanced_envs:" + ",".join(bad[:5]))
#     leaks = leak_audit(input_tex, ph)
#     if leaks:
#         log["warnings"].append("residual_compute_in_input:%d" % len(leaks))
#         log["residual_lines"] = leaks[:20]
#     if ctx.n_fallback:
#         log["warnings"].append("sentence_fallback_masks:%d" % ctx.n_fallback)
#     if len(input_tex) < 3000:
#         log["warnings"].append("input_short")
#     n_abort = sum(1 for s in segs if s.get("filter_note") == "aborted_unbalanced")
#     if n_abort:
#         log["warnings"].append("filter_aborted_sections:%d" % n_abort)

#     cj = build_compute_json(paper_id, ctx.statements)
#     if not ctx.statements:
#         log["warnings"].append("no_compute_info_found")
#     if cj["needs_manual_review"]:
#         log["warnings"].append("compute_needs_review")

#     with open(os.path.join(out_dir, "input.tex"), "w", encoding="utf-8") as f:
#         f.write(input_tex)
#     with open(os.path.join(out_dir, "compute.json"), "w", encoding="utf-8") as f:
#         json.dump(cj, f, indent=2, ensure_ascii=False)
#     log.update({
#         "options": {"filter_sections": opts.filter_sections, "drop_sections": opts.drop_sections},
#         "sections": [{"title": s["title"], "level": s["level"], "appendix": s["appendix"],
#                       "policy": s["policy"], "kept": not s["drop"] and s.get("filter_note") != "emptied_by_filter",
#                       "drop_reason": s["reason"], "filter_removed": s.get("filter_removed", 0),
#                       "filter_note": s.get("filter_note", ""), "chars": len(s["body"])} for s in segs],
#         "filtered_out_total": len(filtered_out),
#         "filtered_out": filtered_out[:500],
#         "input_chars": len(input_tex),
#         "n_compute_statements": len(cj["source"]),
#         "n_masked_spans": ctx.n_spans,
#         "n_macros_expanded": len(macros),
#     })
#     with open(os.path.join(out_dir, "extraction_log.json"), "w", encoding="utf-8") as f:
#         json.dump(log, f, indent=2, ensure_ascii=False)
#     return log, cj


# # =============================================================================
# # 9. CLI
# # =============================================================================
# COLS = ["arxiv_id", "main_file", "input_chars", "n_compute_statements", "gpu", "num_gpus", "duration",
#         "gpu_hours", "needs_manual_review", "flags", "warnings"]


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--root", default="arxiv_papers", help="folder with downloaded arXiv sources")
#     ap.add_argument("--out", default="dataset-tex", help="folder for input.tex / compute.json / logs")
#     ap.add_argument("--ids", nargs="*", help="only these arxiv ids")
#     ap.add_argument("--overwrite", action="store_true")
#     ap.add_argument("--keep-related", action="store_true", help="do not drop pure 'Related Work' sections")
#     ap.add_argument("--include-orphans", action="store_true", help="append .tex files never \\input'ed to the appendix")
#     ap.add_argument("--placeholder", default="[REDACTED]")
#     ap.add_argument("--filter-sections", default="abstract,introduction,results",
#                     help="comma-separated sections to filter at sentence level (keep only fact-bearing sentences/tables); "
#                          "'none' keeps them in full. Names: abstract, introduction, results, or any title regex")
#     ap.add_argument("--drop-sections", default="conclusion",
#                     help="comma-separated sections removed entirely; 'none' = nothing extra. Sections in neither flag are kept in full")
#     opts = ap.parse_args()

#     ids = opts.ids or sorted(d for d in os.listdir(opts.root) if os.path.isdir(os.path.join(opts.root, d)))
#     os.makedirs(opts.out, exist_ok=True)
#     csv_path = os.path.join(opts.out, "extraction_summary.csv")
#     rows = {}
#     if os.path.exists(csv_path):
#         with open(csv_path, newline="", encoding="utf-8") as f:
#             for r in csv.DictReader(f):
#                 rows[r["arxiv_id"]] = r
#     try:
#         from tqdm import tqdm
#         it = tqdm(ids)
#     except ImportError:
#         it = ids
#     for pid in it:
#         d, od = os.path.join(opts.root, pid), os.path.join(opts.out, pid)
#         if not opts.overwrite and all(os.path.exists(os.path.join(od, f)) for f in ("input.tex", "compute.json")):
#             continue
#         try:
#             log, cj = process_paper(d, pid, od, opts)
#             rows[pid] = dict(arxiv_id=pid, main_file=log["main_file"], input_chars=log["input_chars"],
#                              n_compute_statements=log["n_compute_statements"], gpu=";".join(cj["hardware"]["gpu"] + cj["hardware"]["tpu"]),
#                              num_gpus=cj["hardware"]["num_gpus"], duration=cj["training"]["duration"],
#                              gpu_hours=cj["training"]["gpu_hours"], needs_manual_review=cj["needs_manual_review"],
#                              flags=";".join(cj["flags"]), warnings=";".join(log["warnings"]))
#         except Exception as e:
#             traceback.print_exc()
#             rows[pid] = dict(arxiv_id=pid, warnings="FAILED:%s" % e)
#     with open(csv_path, "w", newline="", encoding="utf-8") as f:
#         w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
#         w.writeheader()
#         for k in sorted(rows):
#             w.writerow(rows[k])
#     print("Done. Summary ->", csv_path)


# if __name__ == "__main__":
#     main()

#!/usr/bin/env python3
"""
prepare_data.py  (v2.2)
-----------------------
LaTeX source  ->  structural parsing  ->  input.tex (+ extraction log, summary)

For every  <root>/<arxiv_id>/  folder it writes  <out>/<arxiv_id>/ :

  input.tex            The paper body as LaTeX (structure preserved: sections, equations,
                       tables, lists, appendix, supplementary). All compute information is
                       masked IN PLACE with a placeholder (default "[REDACTED]").
  extraction_log.json  Audit trail: sections kept/dropped, masks applied, warnings, hashes.

and one <out>/extraction_summary.csv (merged/updated across runs).

(Structured compute metadata / compute.json is produced by a separate script.)

Design principle: be conservative about removing method information. Only a small set of
sections is dropped (references, acknowledgements, checklist, ethics/broader impact,
author contributions, pure related-work); everything else is kept and only the
compute-bearing SPANS are masked.

Section policies:
    --filter-sections  sections whose prose/tables are filtered at sentence level, keeping only
                       sentences with concrete facts (dataset, model size, hyper-parameters, #seeds ...)
                       default: abstract,introduction,results      ("none" = keep them in full)
    --drop-sections    sections removed entirely from input.tex   default: conclusion  ("none" = drop nothing extra)
    Sections named in neither flag are kept in full. Masking is applied to every section before
    filtering/dropping.

Usage:
    python prepare_data.py --root arxiv_papers --out dataset
    python prepare_data.py --filter-sections none --drop-sections none --out dataset_full       # unfiltered baseline
    python prepare_data.py --filter-sections abstract,introduction,results --drop-sections conclusion --out dataset_filtered
    python prepare_data.py --ids 2401.00001 2402.12345 --overwrite
    python prepare_data.py --keep-related --include-orphans --placeholder "[REDACTED]"
"""
import os, re, csv, json, argparse, hashlib, traceback

SCRIPT_VERSION = "2.2"

# =============================================================================
# 0. Small helpers
# =============================================================================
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


def find_env_end(s, name, start):
    """Position (start, end) of the matching \\end{name} for a \\begin{name} that ended at `start`."""
    pat = re.compile(r"\\(begin|end)\{" + re.escape(name) + r"\}")
    depth = 1
    for m in pat.finditer(s, start):
        depth += 1 if m.group(1) == "begin" else -1
        if depth == 0:
            return m.start(), m.end()
    return None


# placeholders used to protect regions (math / tables / code) from the sentence scanner.
# Encoded with letters only so no digit/word regex can ever match inside a token.
_ENC = "QRSTUVWXYZ"


def _tok(idx):
    return "\x01" + "".join(_ENC[int(d)] for d in str(idx)) + "\x02"


_TOK_RE = re.compile(r"\x01([QRSTUVWXYZ]+)\x02")


def _restore(text, store):
    for _ in range(5):
        new = _TOK_RE.sub(lambda m: store[int("".join(str(_ENC.index(c)) for c in m.group(1)))], text)
        if new == text:
            break
        text = new
    return text


# =============================================================================
# 1. Locate sources, inline \input/\include, strip comments
# =============================================================================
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


def inline_tex(path, root, included, missing, depth=0):
    included.add(os.path.abspath(path))
    t = strip_comments(read_text(path))
    if depth > 12:
        return t
    bases = [os.path.dirname(path), root]

    def go(p, name):
        if p is None:
            missing.append(name.strip())
            return ""
        if os.path.abspath(p) in included:
            return ""
        return "\n" + inline_tex(p, root, included, missing, depth + 1) + "\n"

    t = IMPORT_RE.sub(lambda m: go(resolve(os.path.join(m.group(1), m.group(2)), bases), m.group(2)), t)
    t = INPUT_RE.sub(lambda m: go(resolve(m.group(1), bases), m.group(1)), t)
    return t


def collect_tex_files(paper_dir):
    out = []
    for dp, dn, fn in os.walk(paper_dir):
        dn[:] = sorted(d for d in dn if not d.startswith(".") and d != "__MACOSX")
        for f in sorted(fn):
            if f.lower().endswith(".tex"):
                out.append(os.path.join(dp, f))
    return out


SUPP_RE = re.compile(r"supp|appendi|supplement", re.I)


def split_doc(txt):
    b = txt.find("\\begin{document}")
    e = txt.rfind("\\end{document}")
    if b < 0:
        return "", txt, ""
    if e < b:
        e = len(txt)
    return txt[:b], txt[b + len("\\begin{document}"):e], txt[e + len("\\end{document}"):] if e < len(txt) else ""


def build_full_text(paper_dir, include_orphans=False):
    """Return dict(text, main_file, supplementary, orphans, missing_inputs, sha256)."""
    files = collect_tex_files(paper_dir)
    if not files:
        raise RuntimeError("no .tex files found")
    raw = {f: read_text(f) for f in files}
    mains = [f for f in files if "\\begin{document}" in raw[f]]
    best = None
    for f in mains:
        inc, miss = set(), []
        txt = inline_tex(f, paper_dir, inc, miss)
        if best is None or len(txt) > len(best["txt"]):
            best = dict(file=f, txt=txt, inc=inc, miss=miss)
    if best is None:  # no \begin{document} anywhere: concatenate everything
        txt = "\n\\appendix\n".join(strip_comments(raw[f]) for f in files)
        sha = hashlib.sha256(txt.encode("utf-8", "ignore")).hexdigest()
        return dict(text="\\begin{document}\n" + txt + "\n\\end{document}", main_file=None,
                    supplementary=[], orphans=[], missing_inputs=[], sha256=sha)

    pre, body, _ = split_doc(best["txt"])
    supp_files, supp_pre, supp_body = [], "", ""
    for f in mains:
        if f == best["file"] or os.path.abspath(f) in best["inc"]:
            continue
        probe = split_doc(strip_comments(raw[f]))
        if SUPP_RE.search(os.path.basename(f)) or SUPP_RE.search(probe[0][-3000:]):
            inc, miss = set(best["inc"]), best["miss"]
            t = inline_tex(f, paper_dir, inc, miss)
            p2, b2, _ = split_doc(t)
            supp_pre += "\n" + p2
            supp_body += "\n" + b2
            supp_files.append(os.path.relpath(f, paper_dir))
    orphans = [os.path.relpath(f, paper_dir) for f in files
               if os.path.abspath(f) not in best["inc"] and f not in mains]
    orph_body = ""
    if include_orphans:
        for f in files:
            if os.path.relpath(f, paper_dir) in orphans:
                orph_body += "\n" + inline_tex(f, paper_dir, set(best["inc"]), best["miss"]) + "\n"
    extra = ""
    if supp_body.strip() or orph_body.strip():
        extra = "\n\\appendix\n" + supp_body + "\n" + orph_body
    full = pre + supp_pre + "\\begin{document}" + body + extra + "\\end{document}"
    sha = hashlib.sha256(full.encode("utf-8", "ignore")).hexdigest()
    return dict(text=full, main_file=os.path.relpath(best["file"], paper_dir), supplementary=supp_files,
                orphans=orphans, missing_inputs=sorted(set(best["miss"])), sha256=sha)


# =============================================================================
# 2. Macros: remove definitions, expand simple zero-argument macros
# =============================================================================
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
            for k in range(2):
                i = skip_ws(text, i)
                if i < len(text) and text[i] == "[":
                    j = text.find("]", i)
                    if j < 0:
                        break
                    if k == 0 and text[i + 1:j].strip().isdigit():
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


# =============================================================================
# 3. Light structural cleaning (LaTeX is preserved)
# =============================================================================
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


def replace_figures(t):
    """Drop graphics but KEEP captions (they often describe the architecture)."""
    out, pos = [], 0
    pat = re.compile(r"\\begin\{(figure\*?|wrapfigure|SCfigure|sidewaysfigure)\}")
    while True:
        m = pat.search(t, pos)
        if not m:
            break
        end = find_env_end(t, m.group(1), m.end())
        if not end:
            break
        inner = t[m.end():end[0]]
        caps = []
        for cm in re.finditer(r"\\caption\*?\s*(?:\[[^\]]*\])?\s*\{", inner):
            c, _ = read_braced(inner, cm.end() - 1)
            caps.append("\\caption{" + c + "}")
        out.append(t[pos:m.start()])
        out.append("\\begin{figure}\n" + ("\n".join(caps) if caps else "% [figure omitted]") + "\n\\end{figure}")
        pos = end[1]
    out.append(t[pos:])
    return "".join(out)


def clean_latex(t):
    t = replace_figures(t)
    t = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", "% [tikzpicture omitted]", t, flags=re.S)
    t = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", "", t, flags=re.S)
    t = re.sub(r"\\includegraphics\*?(?:\[[^\]]*\])?\{[^}]*\}", "", t)
    t = re.sub(r"\\bibliography(?:style)?\{[^}]*\}|\\printbibliography(?:\[[^\]]*\])?", "", t)
    t = re.sub(r"\\(?:vspace|hspace|vskip|hskip)\*?\s*\{[^}]*\}", "", t)
    t = re.sub(r"\\(?:newpage|clearpage|pagebreak|maketitle|tableofcontents|smallskip|medskip|bigskip)\b", "", t)
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip("\n")


def get_title(preamble):
    m = re.search(r"\\title\s*(?:\[[^\]]*\])?\s*\{", preamble)
    if not m:
        return ""
    t, _ = read_braced(preamble, m.end() - 1)
    t = re.sub(r"\\(?:thanks|footnote)\{[^{}]*\}", "", t)
    return re.sub(r"\s+", " ", t).strip()


# =============================================================================
# 4. Sections: split (span-preserving), decide what to drop
# =============================================================================
HEAD_RE = re.compile(r"\\(chapter|section|subsection|subsubsection|paragraph|subparagraph)(\*?)\s*(?:\[[^\]]*\])?\s*\{")
LEVELS = {"chapter": 1, "section": 1, "subsection": 2, "subsubsection": 3, "paragraph": 4, "subparagraph": 5}
APPX_RE = re.compile(r"\\appendix\b|\\begin\{appendices\}|\\(?:sub)?section\*?\s*\{\s*(?:appendix|appendices|supplementary)", re.I)

DROP_ALWAYS = re.compile(r"checklist|acknowledg|^\W*references?\W*$|bibliograph|author\s+contribution|contribution\s+statement|"
                         r"broader\s+impact|societal\s+impact|impact\s+statement|ethic(?:s|al)\b|funding|"
                         r"conflicts?\s+of\s+interest|competing\s+interests|disclosure", re.I)
DROP_RELATED = re.compile(r"^\W*(?:related\s+works?|prior\s+works?|previous\s+works?|literature\s+review)"
                          r"(?:\s+and\s+(?:prior|previous)\s+works?)?\W*$", re.I)


def plain_title(t):
    t = re.sub(r"\\texorpdfstring\{([^}]*)\}\{[^}]*\}", r"\1", t)
    t = strip_fmt(t)
    t = re.sub(r"\\[a-zA-Z]+\*?", "", t).replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", t).strip()


def split_segments(body):
    app = APPX_RE.search(body)
    app_start = app.start() if app else None
    heads = []
    for m in HEAD_RE.finditer(body):
        title, end = read_braced(body, m.end() - 1)
        heads.append(dict(start=m.start(), brace=m.end() - 1, end=end, level=LEVELS[m.group(1)], title_raw=title))
    segs = []
    first = heads[0]["start"] if heads else len(body)
    segs.append(dict(level=0, title="(front matter)", prefix="", title_raw=None, body=body[:first], appendix=False))
    for k, h in enumerate(heads):
        nxt = heads[k + 1]["start"] if k + 1 < len(heads) else len(body)
        segs.append(dict(level=h["level"], title=plain_title(h["title_raw"]), prefix=body[h["start"]:h["brace"] + 1],
                         title_raw=h["title_raw"], body=body[h["end"]:nxt],
                         appendix=(app_start is not None and h["start"] >= app_start)))
    return segs


SECTION_ALIASES = {
    "abstract": r"abstract",
    "introduction": r"introduction",
    "conclusion": r"conclusion|concluding",
    "results": r"results?",
    "related": r"related\s+works?|prior\s+works?|previous\s+works?|literature\s+review",
    "discussion": r"discussion",
    "limitations": r"limitations?",
}


def parse_section_names(arg):
    """'abstract,introduction' -> [(name, regex)]. Unknown names are used as regexes on the section title."""
    out = []
    for tok in (arg or "").split(","):
        tok = tok.strip()
        if not tok or tok.lower() == "none":
            continue
        out.append((tok.lower(), re.compile(SECTION_ALIASES.get(tok.lower(), tok), re.I)))
    return out


def seg_matches(seg, pats):
    if seg["level"] == 0:      # front matter == abstract
        return any(n == "abstract" for n, _ in pats)
    return any(rx.search(seg["title"]) for _, rx in pats)


def decide_drops(segs, keep_related, user_drop=()):
    cur, cur_rel = None, False
    for s in segs:
        s["drop"], s["reason"], s["related"] = False, "", False
        if s["level"] == 0:
            if seg_matches(s, user_drop):
                s["drop"], s["reason"] = True, "dropped_by_option"
            continue
        if cur is not None and s["level"] > cur:
            s["drop"], s["reason"], s["related"] = True, "child_of_dropped", cur_rel
            continue
        cur, cur_rel = None, False
        why = ""
        if DROP_ALWAYS.search(s["title"]):
            why = "excluded_section"
        elif not keep_related and DROP_RELATED.match(s["title"]):
            why = "related_work"
        elif seg_matches(s, user_drop):
            why = "dropped_by_option"
        if why:
            s["drop"], s["reason"], cur, cur_rel = True, why, s["level"], (why == "related_work")
            s["related"] = cur_rel
    return segs


# =============================================================================
# 5. Compute-information detection + masking
# =============================================================================
NAMES = (r"A100|H100|H200|H800|A800|H20|B200|GH200|V100|P100|K80|T4|A6000|A5000|A40|A10G?|L40S?|"
         r"RTX\s?\d{3,4}\w*|GTX\s?\d{3,4}\w*|Titan\s?(?:X|V|RTX|Xp)?|MI\d{3}X?")
COUNTWORDS = (r"(?i:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|sixteen|twenty|"
              r"thirty-two|sixty-four)")
COUNT = r"(?:\d+|" + COUNTWORDS + r")"
VENDOR = r"(?:NVIDIA|Nvidia|AMD|Google|Intel|Tesla|GeForce|Quadro|Cloud)"
SPEC = r"(?:\d+\s?-?GB|SXM\d?|PCIe|HBM\d?\w*|NVLink)"
SPEC_ANY = r"(?:" + SPEC + r"|\(\s*" + SPEC + r"[^)]{0,25}\))"
ACC = r"(?:(?:" + NAMES + r")s?|TPU[- ]?v?\d\w*(?:-\d+)?|(?i:GPUs?|TPUs?|NPUs?|accelerators?))"
GEN = (r"GPUs?|TPUs?|NPUs?|NVIDIA|GeForce|Quadro|DGX|HGX|Ampere|Hopper|Blackwell|Gaudi|Trainium|VRAM|"
       r"supercomputer|HPC|SLURM|compute\s+(?:cluster|nodes?)")

HW_RE = re.compile(r"\b(?:" + NAMES + r")s?\b|\bTPU[- ]?v?\d\w*|\b(?i:" + GEN + r")\b")
HW_SPAN = re.compile(
    r"(?:(?<![\w,.])\b" + COUNT + r"\s*(?:×|x|-)?\s*)?"
    r"(?:\b(?i:a|an|single|dual|identical|physical)\s+)*"
    r"(?:" + VENDOR + r"\s+)*(?:" + SPEC + r"[\s-]+)*"
    r"\b" + ACC + r"\b"
    r"(?:[\s-]*" + SPEC_ANY + r")*"
    r"(?:\s+(?i:GPUs?|TPUs?|cards?|chips?|cores?|pods?|devices?|accelerators?)\b)?")
GEN_MASK = re.compile(r"\b(?i:" + GEN + r")\b")

TIME_CORE = (r"(?P<n1>\d+(?:\.\d+)?|(?i:half\s+a|a|an|one|two|three|four|five|six|seven|eight|nine|ten|twelve|twenty))"
             r"(?:\s*(?:--|-|–|—|to)\s*(?P<n2>\d+(?:\.\d+)?))?\s*[- ]?"
             r"(?P<u>hours?|hrs?|h|days?|weeks?|minutes?|mins?|months?)\b")
TIME_RE = re.compile(r"(?:(?:about|approximately|around|roughly|nearly|over|under|within|almost|up\s+to|"
                     r"less\s+than|more\s+than|~|≈)\s*)?(?<![\w.])" + TIME_CORE, re.I)
GPUH_RE = re.compile(r"(?:(?:~|≈|about|approximately|around|roughly|nearly|over|under)\s*)?"
                     r"(?P<n>\d[\d,]*(?:\.\d+)?)\s*(?P<k>[kKM])?\s*"
                     r"(?:(?:" + NAMES + r")|GPU|TPU|chip|core)s?[- ]?(?:(?:GPU|TPU)[- ]?)?(?P<u>hours?|hrs?|days?)\b")
THRU_RE = re.compile(r"\d+(?:\.\d+)?\s*[kK]?\s*(?:it/s|iters?/s|"
                     r"(?:samples?|tokens?|images?|img|steps?)\s*(?:/|per)\s*(?:s|sec|second)\b|s/it\b|s/iter\b|sec/iter\b|"
                     r"seconds?\s+per\s+(?:iteration|step|epoch|batch))", re.I)
DATA_SPAN = re.compile(r"\d+(?:\.\d+)?\s*[kKM]?\s*(?:hours?|hrs?|days?|minutes?)\s+(?:of\s+)?(?:speech|audio|video|"
                       r"recordings?|footage|music|conversations?|dialogues?|driving|sensor|labeled|annotated|data|text|"
                       r"content|captured|collected|of\s+(?:collection|recording|observation|logs?|history))", re.I)
TRAIN_RE = re.compile(r"\b(?:train(?:ed|ing|s)?|takes?|took|taking|requires?|required|runs?|ran|running|cost|"
                      r"converge[sd]?|fine-?tun\w*|pre-?train\w*|spent|elapsed|finish(?:es|ed)?|completes?|"
                      r"experiments?|optimi[sz]\w*)\b", re.I)
MEM_NUM = re.compile(r"\b\d+(?:\.\d+)?\s?(?:GB|GiB|TB)\b")
MEM_WORD = re.compile(r"\bVRAM\b|\bHBM|GPU\s+memory|device\s+memory|peak\s+(?:GPU\s+)?memory|training\s+memory|"
                      r"memory\s+per\s+(?:GPU|device)|(?:GPU|device)s?\s+with\s+\d", re.I)
MEM_CTX = re.compile(r"GPU|memory|VRAM|HBM|card|device|each|per\b", re.I)


def mem_hits(s, hw):
    hits = []
    for m in MEM_NUM.finditer(s):
        win = s[max(0, m.start() - 40):m.end() + 40]
        if MEM_WORD.search(win) or (hw and MEM_CTX.search(win)):
            hits.append(m)
    return hits


def has_hw(s):
    return bool(HW_RE.search(s))


def has_time(s):
    s2 = DATA_SPAN.sub(" ", s)
    if GPUH_RE.search(s2) or THRU_RE.search(s2):
        return True
    return bool(TIME_RE.search(s2)) and bool(TRAIN_RE.search(s2) or HW_RE.search(s2))


def has_mem(s):
    return bool(mem_hits(s, has_hw(s)))


def norm(u):
    """Light normalisation for detection/masking (does not touch non-compute text)."""
    u = re.sub(r"\$\s*\\times\s*\$", "×", u).replace("\\times", "×")
    for a in ("~", "\\,", "\\;", "\\ "):
        u = u.replace(a, " ")
    u = u.replace("\\!", "").replace("\\-", "")
    return strip_fmt(u)


def plain(u):
    u = re.sub(r"\\(?:cite[a-zA-Z]*|ref|eqref|cref|Cref|label)\*?(?:\[[^\]]*\])*\{[^}]*\}", "", u)
    u = re.sub(r"\\item\s*(?:\[[^\]]*\])?", "", u)
    u = re.sub(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?", "", u)
    u = norm(u).replace("\\%", "%").replace("\\&", "&").replace("\\_", "_")
    u = re.sub(r"\\[a-zA-Z]+\*?", "", u).replace("{", "").replace("}", "").replace("$", "")
    return re.sub(r"\s+", " ", u).strip()


def mask_text(n, ph):
    """Span-level masking of compute info in a normalised statement."""
    hw, tm = has_hw(n), has_time(n)
    saved = []

    def sv(m):
        saved.append(m.group(0))
        return "\x05" + "".join(_ENC[int(d)] for d in str(len(saved) - 1)) + "\x06"
    n = DATA_SPAN.sub(sv, n)
    n = GPUH_RE.sub(ph, n)
    n = THRU_RE.sub(ph, n)
    n = HW_SPAN.sub(ph, n)
    n = GEN_MASK.sub(ph, n)
    if tm or hw:
        n = TIME_RE.sub(ph, n)
    hits = mem_hits(n, hw)
    for m in reversed(hits):
        n = n[:m.start()] + ph + n[m.end():]
    return re.sub(r"\x05([QRSTUVWXYZ]+)\x06", lambda m: saved[int("".join(str(_ENC.index(c)) for c in m.group(1)))], n)


def fallback_unit(unit, ph):
    toks = re.findall(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?|\\item\b", unit)
    opens = "".join(t + "\n" for t in toks if not t.startswith("\\end"))
    closes = "".join("\n" + t for t in toks if t.startswith("\\end"))
    return opens + ph + closes


class Ctx:
    def __init__(self, ph):
        self.ph, self.statements, self.n_spans, self.n_fallback = ph, [], 0, 0

    def add(self, sec, app, types, norm_text, shown):
        self.statements.append(dict(section=sec, appendix=app, types=types, norm=norm_text,
                                    statement=shown, order=len(self.statements)))


def count_unique_statements(statements):
    """Number of distinct masked compute statements (whitespace/case-insensitive)."""
    seen = set()
    for s in statements:
        key = re.sub(r"\s+", " ", s["statement"]).lower()
        if key:
            seen.add(key)
    return len(seen)


def process_unit(unit, ctx, sec, app):
    if not unit.strip():
        return unit
    n = norm(unit)
    hw, tm, me = has_hw(n), has_time(n), has_mem(n)
    if not (hw or tm or me):
        return unit
    masked = mask_text(n, ctx.ph)
    if has_hw(masked) or has_time(masked) or has_mem(masked):
        masked = fallback_unit(unit, ctx.ph)
        ctx.n_fallback += 1
    ctx.n_spans += masked.count(ctx.ph)
    types = [k for k, v in (("hardware", hw), ("time", tm), ("memory", me)) if v]
    ctx.add(sec, app, types, plain(n), plain(n))
    lead = unit[:len(unit) - len(unit.lstrip())]
    trail = unit[len(unit.rstrip()):]
    return lead + masked.strip() + trail


# -------- prose: sentence-level scan, span masking, structure preserved --------
ABBR = ["e.g.", "i.e.", "et al.", "Fig.", "Figs.", "Eq.", "Eqs.", "Sec.", "vs.", "cf.", "approx.", "No.", "Tab.", "Alg."]
SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\\$\[])|\n(?=\\item)")


def process_prose(text, ctx, sec, app):
    out = []
    for para in re.split(r"(\n\s*\n)", text):
        if not para.strip():
            out.append(para)
            continue
        p = para
        for a in ABBR:
            p = p.replace(a, a.replace(".", "\x04"))
        pieces, last = [], 0
        for m in SPLIT_RE.finditer(p):
            pieces.append((p[last:m.start()], p[m.start():m.end()]))
            last = m.end()
        pieces.append((p[last:], ""))
        out.append("".join(process_unit(u.replace("\x04", "."), ctx, sec, app) + sep.replace("\x04", ".")
                           for u, sep in pieces))
    return "".join(out)


# -------- code listings --------
CODE_RE = re.compile(r"\bnum_?gpus?\b|\bn_?gpus?\b|\bgpus?\b|nproc|world[_-]?size|CUDA_VISIBLE_DEVICES|num_?nodes|\bnnodes\b|"
                     r"sbatch|#SBATCH|--time|--gres|slurm|--mem\b|--partition|\bdevices\s*[:=]\s*\d+|\bnodes\s*[:=]", re.I)


def process_code(block, ctx, sec, app):
    lines = block.split("\n")
    for i, ln in enumerate(lines):
        if CODE_RE.search(ln) or has_hw(ln):
            ctx.add(sec, app, ["code"], ln.strip(), ln.strip())
            lines[i] = re.match(r"\s*", ln).group(0) + ctx.ph
            ctx.n_spans += 1
    return "\n".join(lines)


# -------- tables: column / row / cell masking, LaTeX preserved --------
RULES = (r"\\(?:hline|toprule|midrule|bottomrule|cline\{[^}]*\}|cmidrule(?:\([^)]*\))?\{[^}]*\}|"
         r"specialrule\{[^}]*\}\{[^}]*\}\{[^}]*\}|rowcolor(?:\[[^\]]*\])?\{[^}]*\}|noalign\{[^}]*\})")
HDR_RE = re.compile(r"GPU[- ]?(?:hours?|days?)|(?:training|train)\s+(?:time|cost)|wall[- ]?clock|"
                    r"time\s*\(\s*(?:h|hrs?|hours?|days?|min)\s*\)|^\s*hours?\s*$|"
                    r"memory\s*\(\s*(?:GB|GiB|MB)\s*\)|peak\s+(?:GPU\s+)?memory|GPU\s+memory|VRAM|#\s*GPUs?|"
                    r"^\s*GPUs?\s*$|^\s*hardware\s*$|accelerators?", re.I)
ROW_RE = re.compile(r"^\s*(?:#\s*)?(?:GPUs?(?:\s*(?:type|model|hours?|days?|memory|count))?|hardware|accelerators?|"
                    r"compute(?:\s+resources?)?|training\s+(?:time|cost|hours?)|wall[- ]?clock(?:\s+time)?|"
                    r"total\s+(?:training\s+)?(?:time|compute)|(?:peak\s+)?(?:GPU\s+)?memory|VRAM)\b", re.I)


def pcell(c):
    c = re.sub(RULES, "", c)
    c = strip_fmt(c)
    c = re.sub(r"\\[a-zA-Z]+\*?", "", c).replace("{", "").replace("}", "").replace("$", "")
    return re.sub(r"\s+", " ", c).strip()


def map_cell(c, fn):
    m = re.match(r"^((?:\s|" + RULES + r")*)(.*?)(\s*)$", c, re.S)
    pre, core, post = m.group(1), m.group(2), m.group(3)
    return c if not core.strip() else pre + fn(core) + post


def process_tabular(block, name, ctx, sec, app):
    j = len("\\begin{" + name + "}")
    if name in ("tabular*", "tabularx"):
        j = skip_ws(block, j)
        if j < len(block) and block[j] == "{":
            _, j = read_braced(block, j)
    j = skip_ws(block, j)
    if j < len(block) and block[j] == "[":
        k = block.find("]", j)
        j = k + 1 if k > 0 else j
    j = skip_ws(block, j)
    if j < len(block) and block[j] == "{":
        _, j = read_braced(block, j)
    end_tag = "\\end{" + name + "}"
    prefix, inner = block[:j], block[j:len(block) - len(end_tag)]
    parts = re.split(r"(\\\\(?:\s*\[[^\]]*\])?)", inner)
    rows, seps = parts[0::2], parts[1::2]
    cells = [re.split(r"(?<!\\)&", r) for r in rows]
    hdr_rows, hdr_cols = [], set()
    for ri, row in enumerate(cells[:3]):
        if len(row) > 1 and ROW_RE.match(pcell(row[0])) and any(re.search(r"\d", pcell(c)) for c in row[1:]):
            continue
        hit = [ci for ci, c in enumerate(row) if HDR_RE.search(pcell(c))]
        if hit:
            hdr_rows.append(ri)
            hdr_cols.update(hit)
    last_hdr = max(hdr_rows) if hdr_rows else -1
    hdr_plain = " | ".join(pcell(c) for c in cells[hdr_rows[0]]) if hdr_rows else ""
    ph = ctx.ph
    for ri, row in enumerate(cells):
        changed = False
        label_row = (len(row) > 1 and bool(ROW_RE.match(pcell(row[0]))) and ri not in hdr_rows
                     and any(re.search(r"\d", pcell(c)) for c in row[1:]))
        for ci in range(len(row)):
            if (ci in hdr_cols and ri > last_hdr and ci > 0) or (label_row and ci > 0):
                new = map_cell(row[ci], lambda core: ph)
            else:
                new = map_cell(row[ci], lambda core: core)
                core = pcell(row[ci])
                n = norm(row[ci])
                if core and not (HDR_RE.search(core) or ROW_RE.match(core)) and (has_hw(n) or has_time(n) or has_mem(n)):
                    new = map_cell(row[ci], lambda c: mask_text(norm(c), ph) if not (
                        has_hw(mask_text(norm(c), ph)) or has_time(mask_text(norm(c), ph))) else ph)
            if new != row[ci]:
                row[ci] = new
                changed = True
                ctx.n_spans += 1
        if changed:
            orig_plain = " | ".join(pcell(c) for c in re.split(r"(?<!\\)&", rows[ri]))
            shown = ("(columns: " + hdr_plain + ") " if hdr_plain else "") + orig_plain
            ctx.add(sec, app, ["table"], orig_plain, shown)
    rebuilt = "".join("&".join(row) + (seps[i] if i < len(seps) else "") for i, row in enumerate(cells))
    return prefix + rebuilt + end_tag


MATH_RE = re.compile(r"\\begin\{(equation\*?|align\*?|eqnarray\*?|gather\*?|multline\*?|displaymath|flalign\*?)\}.*?\\end\{\1\}"
                     r"|\$\$.*?\$\$|\\\[.*?\\\]", re.S)
CODE_ENV_RE = re.compile(r"\\begin\{(verbatim\*?|lstlisting|minted|Verbatim|alltt)\}(?:\[[^\]]*\])?(?:\{[^}]*\})?.*?\\end\{\1\}", re.S)
TAB_BEGIN = re.compile(r"\\begin\{(tabular\*?|tabularx|longtable)\}")


def process_text(text, ctx, sec, app):
    store = []

    def keep(s):
        store.append(s)
        return _tok(len(store) - 1)

    text = CODE_ENV_RE.sub(lambda m: keep(process_code(m.group(0), ctx, sec, app)), text)
    out, pos = [], 0
    while True:
        m = TAB_BEGIN.search(text, pos)
        if not m:
            break
        end = find_env_end(text, m.group(1), m.end())
        if not end:
            break
        out.append(text[pos:m.start()])
        out.append(keep(process_tabular(text[m.start():end[1]], m.group(1), ctx, sec, app)))
        pos = end[1]
    out.append(text[pos:])
    text = "".join(out)
    text = MATH_RE.sub(lambda m: keep(m.group(0)), text)
    text = process_prose(text, ctx, sec, app)
    return _restore(text, store)


# =============================================================================
# 6. Validation helpers
# =============================================================================
def brace_delta(t):
    t = re.sub(r"\\[{}]", "", t)
    return t.count("{") - t.count("}")


def env_imbalance(t):
    c = {}
    for m in re.finditer(r"\\(begin|end)\{([^}]*)\}", t):
        c[m.group(2)] = c.get(m.group(2), 0) + (1 if m.group(1) == "begin" else -1)
    return sorted(k for k, v in c.items() if v != 0)


def leak_audit(text, ph):
    """Scan final text sentence-by-sentence for anything compute-like that survived."""
    res = []
    scan = MATH_RE.sub(" ", text)
    for ln in scan.split("\n"):
        for unit in SPLIT_RE.split(ln):
            u = norm(unit.replace(ph, ""))
            if ph in unit:      # generic words next to a placeholder (e.g. a "GPU hours" row label) are fine
                u = GEN_MASK.sub("", u)
            if u.strip() and (has_hw(u) or has_time(u) or has_mem(u)):
                res.append(unit.strip()[:200])
    return res


# =============================================================================
# 6b. --filter-sections : sentence-level relevance filter (LaTeX structure preserved)
# =============================================================================
FILTER_EXEMPT = re.compile(r"implement|set-?up|setting|detail|hyper-?param|configur|dataset|training|architecture|"
                           r"baseline|protocol", re.I)

# a sentence is kept if it carries a concrete fact that matters for compute estimation
FACT_RE = re.compile(
    r"learning\s*rate|\blr\b|batch\s*size|optimi[sz]|\bAdam\w*|\bSGD\b|epochs?|warm-?up|weight\s*decay|dropout|schedul|"
    r"gradient\s+(?:clip|accum|checkpoint)|mixed[- ]precision|\bbf16\b|\bfp16\b|\bfp32\b|\bseeds?\b|"
    r"parameters|\bparams\b|layers?\b|hidden|embedding|\bheads?\b|dimension|\bdim\b|width|depth|"
    r"sequence\s*length|context\s*length|vocab|resolution|patch\s*size|kernel|channels|"
    r"backbone|architecture|encoder|decoder|transformer|\bU-?Net\b|ResNet|\bViT\b|BERT|LLaMA|GPT|diffusion|LoRA|"
    r"pre-?train|fine-?tun|checkpoint|"
    r"data\s?sets?|benchmarks?|corpus|corpora|"
    r"consists?\s+of|contains?|comprises?|composed\s+of|collected|annotated|"
    r"\d[\d,.]*\s*[kKMBG]?\s*(?:images?|samples?|examples?|tokens?|sentences?|documents?|classes|categories|videos?|"
    r"clips?|frames|pairs|queries|users?|items?|nodes|edges|molecules|proteins|steps|iterations)\b|"
    r"averaged\s+over|\d+\s+(?:runs|trials|seeds|random)|ablat|vary(?:ing)?|scal(?:e|ing)\b|"
    r"FLOPs?|\bMACs?\b", re.I)
# tables are kept only if a header / first-column cell looks like a size or hyper-parameter
TABLE_KEEP_RE = re.compile(
    r"param|layers?|\bheads?\b|hidden|\bdim|width|depth|learning\s*rate|\blr\b|batch|epochs?|steps?|iterations?|optimi|"
    r"weight\s*decay|dropout|warm-?up|schedul|seq(?:uence)?\.?\s*len|context|resolution|vocab|rank|size|samples|images|"
    r"tokens|classes|data\s?set|hyper|seeds?|FLOPs?|\bMACs?\b|statistics|#\s*(?:train|test|val)", re.I)
CAPTION_KEEP_RE = re.compile(r"hyper-?param|configuration|architecture|data\s?set\s+(?:statistics|details)|statistics|"
                             r"model\s+(?:size|details)|settings?|implementation", re.I)
STRUCT_RE = re.compile(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?|\\item\b|\\appendix\b|\\label\{[^}]*\}")
FIG_ENV_RE = re.compile(r"\\begin\{figure\}.*?\\end\{figure\}", re.S)
TABLE_ENV_RE = re.compile(r"\\begin\{(table\*?)\}.*?\\end\{\1\}", re.S)


def assign_policies(segs, filter_pats):
    """Set s['policy'] to keep / filter / drop. Children of a filtered section are filtered too,
    except implementation-like subsections (setup, details, hyper-parameters, datasets ...)."""
    cur = None
    for s in segs:
        if s["level"] and cur is not None and s["level"] <= cur and not seg_matches(s, filter_pats):
            cur = None
        if s["drop"]:
            s["policy"] = "drop"
            continue
        s["policy"] = "keep"
        if s["level"] == 0:
            if seg_matches(s, filter_pats):
                s["policy"] = "filter"
            continue
        if seg_matches(s, filter_pats):
            s["policy"], cur = "filter", s["level"]
        elif cur is not None and not FILTER_EXEMPT.search(s["title"]):
            s["policy"] = "filter"
    return segs


def captions_of(block):
    caps = []
    for cm in re.finditer(r"\\caption\*?\s*(?:\[[^\]]*\])?\s*\{", block):
        c, _ = read_braced(block, cm.end() - 1)
        caps.append(c)
    return caps


def tabular_cells(block, name):
    j = len("\\begin{" + name + "}")
    if name in ("tabular*", "tabularx"):
        j = skip_ws(block, j)
        if j < len(block) and block[j] == "{":
            _, j = read_braced(block, j)
    j = skip_ws(block, j)
    if j < len(block) and block[j] == "[":
        k = block.find("]", j)
        j = k + 1 if k > 0 else j
    j = skip_ws(block, j)
    if j < len(block) and block[j] == "{":
        _, j = read_braced(block, j)
    inner = re.sub(RULES, "", block[j:len(block) - len("\\end{" + name + "}")])
    return [re.split(r"(?<!\\)&", r) for r in re.split(r"\\\\(?:\s*\[[^\]]*\])?", inner)]


def table_is_relevant(block):
    if any(CAPTION_KEEP_RE.search(plain(c)) for c in captions_of(block)):
        return True
    for m in TAB_BEGIN.finditer(block):
        end = find_env_end(block, m.group(1), m.end())
        if not end:
            continue
        rows = tabular_cells(block[m.start():end[1]], m.group(1))
        probe = rows[:2] + [[r[0]] for r in rows[2:]]          # header rows + first column
        if any(TABLE_KEEP_RE.search(pcell(c)) for row in probe for c in row):
            return True
    return False


def filter_relevant(text):
    """Sentence-level relevance filter. Returns (new_text, [(kind, snippet), ...] of removed items).
    Figures / tables / equations / code are handled as atomic blocks; LaTeX environments are preserved."""
    removed, store = [], []

    def keep(x):
        store.append(x)
        return _tok(len(store) - 1)

    def fig(m):
        cap = " ".join(plain(c) for c in captions_of(m.group(0)))
        if FACT_RE.search(cap):
            return keep(m.group(0))
        removed.append(("figure", cap[:200]))
        return ""

    def tab(m):
        blk = m.group(0)
        if table_is_relevant(blk):
            return keep(blk)
        removed.append(("table", " ".join(plain(c) for c in captions_of(blk))[:200] or "(no caption)"))
        return ""

    text = FIG_ENV_RE.sub(fig, text)
    text = TABLE_ENV_RE.sub(tab, text)
    out, pos = [], 0
    while True:                                                  # bare tabulars outside a table env
        m = TAB_BEGIN.search(text, pos)
        if not m:
            break
        end = find_env_end(text, m.group(1), m.end())
        if not end:
            break
        blk = text[m.start():end[1]]
        out.append(text[pos:m.start()])
        if table_is_relevant(blk):
            out.append(keep(blk))
        else:
            removed.append(("table", "(bare tabular)"))
        pos = end[1]
    out.append(text[pos:])
    text = "".join(out)
    text = CODE_ENV_RE.sub(lambda m: keep(m.group(0)), text)
    text = MATH_RE.sub(lambda m: keep(m.group(0)), text)

    res = []
    for para in re.split(r"(\n\s*\n)", text):
        if not para.strip():
            res.append(para)
            continue
        p = para
        for a in ABBR:
            p = p.replace(a, a.replace(".", "\x04"))
        pieces, last = [], 0
        for m in SPLIT_RE.finditer(p):
            pieces.append((p[last:m.start()], p[m.start():m.end()]))
            last = m.end()
        pieces.append((p[last:], ""))
        rebuilt = []
        for u, sep in pieces:
            u, sep = u.replace("\x04", "."), sep.replace("\x04", ".")
            core = _TOK_RE.sub("", STRUCT_RE.sub("", u)).strip()
            if not core or FACT_RE.search(plain(u)):
                rebuilt.append(u + sep)
            else:
                removed.append(("sentence", plain(u)[:200]))
                toks = [t for t in STRUCT_RE.findall(u) if not t.startswith(("\\item", "\\label"))]
                rebuilt.append("".join(toks) + sep)
        res.append("".join(rebuilt))
    text = _restore("".join(res), store)
    text = re.sub(r"\\begin\{(itemize|enumerate|description|abstract)\}\s*\\end\{\1\}", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text, removed


# =============================================================================
# 7. Per-paper pipeline
# =============================================================================
def process_paper(paper_dir, paper_id, out_dir, opts):
    os.makedirs(out_dir, exist_ok=True)
    ph = opts.placeholder
    log = {"paper_id": paper_id, "script_version": SCRIPT_VERSION, "warnings": []}
    src = build_full_text(paper_dir, opts.include_orphans)
    log.update(main_file=src["main_file"], supplementary_files=src["supplementary"],
               unincluded_tex_files=src["orphans"], unresolved_inputs=src["missing_inputs"],
               source_sha256=src["sha256"])
    if src["orphans"] and not opts.include_orphans:
        log["warnings"].append("unincluded_tex_files:%d" % len(src["orphans"]))
    if src["missing_inputs"]:
        log["warnings"].append("unresolved_inputs:%d" % len(src["missing_inputs"]))

    full, macros = extract_macros(src["text"])
    full = expand_macros(full, macros)
    pre, body, _ = split_doc(full)
    title = get_title(pre)
    body = clean_latex(body)

    segs = decide_drops(split_segments(body), opts.keep_related, parse_section_names(opts.drop_sections))
    assign_policies(segs, parse_section_names(opts.filter_sections))
    ctx = Ctx(ph)
    kept_pre, kept_post, pieces = [], [], []
    filtered_out = []

    # title is scanned/masked too
    title_m = process_unit(title, ctx, "(title)", False) if title else ""

    for s in segs:
        sec = s["title"] if s["level"] else "Abstract / front matter"
        # statements in "Related Work" describe OTHER papers -> not counted as this paper's compute statements
        c = Ctx(ph) if s["related"] else ctx
        masked_title = process_unit(s["title_raw"], c, sec, s["appendix"]) if s["title_raw"] else None
        masked_body = process_text(s["body"], c, sec, s["appendix"])        # every section is scanned
        if s["drop"]:
            if APPX_RE.search(s["body"]):
                pieces.append("\n\\appendix\n")
            continue
        if s["policy"] == "filter":                 # --filter-sections (applied after masking)
            new_body, removed = filter_relevant(masked_body)
            if brace_delta(new_body) != brace_delta(masked_body) or env_imbalance(new_body) != env_imbalance(masked_body):
                s["filter_note"] = "aborted_unbalanced"        # keep the section unfiltered rather than break LaTeX
            else:
                masked_body = new_body
                s["filter_removed"] = len(removed)
                filtered_out += [dict(section=sec, kind=k, text=t) for k, t in removed]
                if not masked_body.strip():
                    s["filter_note"] = "emptied_by_filter"
                    continue
        seg_txt = (s["prefix"] + masked_title + "}" if masked_title is not None else "") + masked_body
        pieces.append(seg_txt)
        kept_pre.append((s["prefix"] + s["title_raw"] + "}" if s["title_raw"] is not None else "") + s["body"])
        kept_post.append(seg_txt)

    header = "%% paper_id: %s\n%% compute information is masked as %s\n" % (paper_id, ph)
    input_tex = header + ("\\title{" + title_m + "}\n\n" if title_m else "") + "".join(pieces).strip() + "\n"
    input_tex = re.sub(r"\n{3,}", "\n\n", input_tex)

    # ---- validation ----
    if brace_delta("".join(kept_pre)) != brace_delta("".join(kept_post)):
        log["warnings"].append("brace_balance_changed_by_masking")
    bad = env_imbalance(input_tex)
    if bad:
        log["warnings"].append("unbalanced_envs:" + ",".join(bad[:5]))
    leaks = leak_audit(input_tex, ph)
    if leaks:
        log["warnings"].append("residual_compute_in_input:%d" % len(leaks))
        log["residual_lines"] = leaks[:20]
    if ctx.n_fallback:
        log["warnings"].append("sentence_fallback_masks:%d" % ctx.n_fallback)
    if len(input_tex) < 3000:
        log["warnings"].append("input_short")
    n_abort = sum(1 for s in segs if s.get("filter_note") == "aborted_unbalanced")
    if n_abort:
        log["warnings"].append("filter_aborted_sections:%d" % n_abort)
    if not ctx.statements:
        log["warnings"].append("no_compute_info_found")

    with open(os.path.join(out_dir, "input.tex"), "w", encoding="utf-8") as f:
        f.write(input_tex)
    log.update({
        "options": {"filter_sections": opts.filter_sections, "drop_sections": opts.drop_sections},
        "sections": [{"title": s["title"], "level": s["level"], "appendix": s["appendix"],
                      "policy": s["policy"], "kept": not s["drop"] and s.get("filter_note") != "emptied_by_filter",
                      "drop_reason": s["reason"], "filter_removed": s.get("filter_removed", 0),
                      "filter_note": s.get("filter_note", ""), "chars": len(s["body"])} for s in segs],
        "filtered_out_total": len(filtered_out),
        "filtered_out": filtered_out[:500],
        "input_chars": len(input_tex),
        "n_compute_statements": count_unique_statements(ctx.statements),
        "n_masked_spans": ctx.n_spans,
        "n_macros_expanded": len(macros),
    })
    with open(os.path.join(out_dir, "extraction_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)
    return log


# =============================================================================
# 8. CLI
# =============================================================================
COLS = ["arxiv_id", "main_file", "input_chars", "n_compute_statements", "n_masked_spans", "warnings"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="arxiv_papers", help="folder with downloaded arXiv sources")
    ap.add_argument("--out", default="dataset-tex", help="folder for input.tex / extraction logs")
    ap.add_argument("--ids", nargs="*", help="only these arxiv ids")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--keep-related", action="store_true", help="do not drop pure 'Related Work' sections")
    ap.add_argument("--include-orphans", action="store_true", help="append .tex files never \\input'ed to the appendix")
    ap.add_argument("--placeholder", default="[REDACTED]")
    ap.add_argument("--filter-sections", default="abstract,introduction,results",
                    help="comma-separated sections to filter at sentence level (keep only fact-bearing sentences/tables); "
                         "'none' keeps them in full. Names: abstract, introduction, results, or any title regex")
    ap.add_argument("--drop-sections", default="conclusion",
                    help="comma-separated sections removed entirely; 'none' = nothing extra. Sections in neither flag are kept in full")
    opts = ap.parse_args()

    ids = opts.ids or sorted(d for d in os.listdir(opts.root) if os.path.isdir(os.path.join(opts.root, d)))
    os.makedirs(opts.out, exist_ok=True)
    csv_path = os.path.join(opts.out, "extraction_summary.csv")
    rows = {}
    if os.path.exists(csv_path):
        with open(csv_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows[r["arxiv_id"]] = r
    try:
        from tqdm import tqdm
        it = tqdm(ids)
    except ImportError:
        it = ids
    for pid in it:
        d, od = os.path.join(opts.root, pid), os.path.join(opts.out, pid)
        if not opts.overwrite and all(os.path.exists(os.path.join(od, f)) for f in ("input.tex", "extraction_log.json")):
            continue
        try:
            log = process_paper(d, pid, od, opts)
            rows[pid] = dict(arxiv_id=pid, main_file=log["main_file"], input_chars=log["input_chars"],
                             n_compute_statements=log["n_compute_statements"],
                             n_masked_spans=log["n_masked_spans"],
                             warnings=";".join(log["warnings"]))
        except Exception as e:
            traceback.print_exc()
            rows[pid] = dict(arxiv_id=pid, warnings="FAILED:%s" % e)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for k in sorted(rows):
            w.writerow(rows[k])
    print("Done. Summary ->", csv_path)


if __name__ == "__main__":
    main()