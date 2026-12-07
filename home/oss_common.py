"""
oss_common.py -- shared engine behind run_deepseek.py, run_glm.py, run_qwen.py, run_gpt62.py and run_claude.py.

Everything that defines a sample or a score is imported from model.py UNCHANGED:
    M.build_samples / M.load_annotations   samples (all randomness = perturb.py's seeded draws)
    M.PROMPT_SHA                           prompt template hash (each sample's prompt is stored in annotations.jsonl)
    M.parse_response / M.time_vs_gold      verdict / estimate parsing
    M.read_jsonl / M.write_jsonl           I/O
so annotations.jsonl, annotations_dropped.jsonl, results.jsonl and run_manifest.json have exactly the structure
model.py writes, and a run here is directly comparable with a model.py (GPT-5.6 / GPT-5.4) run.

Only the transport differs: any OpenAI-compatible /chat/completions endpoint (vLLM or SGLang on your own GPUs, or a
hosted API). Thinking models: the thinking trace is kept OUT of the parsed answer ("response" holds the final answer
only, as for the GPT runs) and is saved to a separate file, reasoning.jsonl.

This file must sit in the same directory as model.py and perturb.py.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable, Optional

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import model as M                                                     # noqa: E402  model.py, unchanged

P = M.P                                                               # perturb.py, exactly as model.py loads it
RETRYABLE = (408, 409, 425, 429)                                      # + every 5xx
SAMPLING_FLAGS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")


# ---------------------------------------------------------------------------
# Model / backend description (filled in by each run_*.py)
# ---------------------------------------------------------------------------
@dataclass
class Backend:
    base_url: str                        # API root; "/chat/completions" is appended (azure: the resource URL)
    model: str                           # served model name / API model id / Azure deployment name
    key_envs: tuple = ()                 # environment variables tried in order for the API key
    key_required: bool = True
    kind: str = "openai"                 # "openai": Bearer auth, /chat/completions; "azure": api-key header +
                                         # deployment URL; "anthropic": Claude Messages API (/v1/messages)
    stream: bool = True                  # stream by default: long thinking traces outlive plain HTTP timeouts
    token_param: str = "max_tokens"      # OpenAI reasoning models need "max_completion_tokens"
    think_tags: bool = True              # model may put <think>...</think> into content: split it off
    local: bool = False                  # your own vLLM / SGLang server: check /models before running
    sampling: dict = field(default_factory=dict)   # sent with every request unless overridden on the CLI


@dataclass
class Spec:
    family: str                          # e.g. "deepseek-v4.1-flash"
    script: str
    backends: dict
    default_backend: str
    default_out_dir: str
    default_max_tokens: int
    default_effort: str = ""             # "" -> nothing sent, provider default applies
    effort_help: str = ""
    thinking_payload: Optional[Callable] = None   # (args, backend_name, Backend) -> dict merged into each request
    add_args: Optional[Callable] = None           # (argparse group) -> None: model-specific flags


@dataclass
class Runtime:
    """Resolved request settings. Kept OUT of args on purpose: vars(args) goes into run_manifest.json, and the
    headers carry the API key."""
    backend: Backend
    url: str
    headers: dict
    body: dict
    key_env: Optional[str]
    server: Optional[dict] = None


def deep_update(dst: dict, src: dict) -> dict:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst


# ---------------------------------------------------------------------------
# CLI: backend flags + the sample-building flags of model.py (same names, same defaults)
# ---------------------------------------------------------------------------
def build_parser(spec: Spec) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=f"{spec.family}: query a model on the compute-feasibility samples (same files as model.py).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    g = ap.add_argument_group("backend")
    g.add_argument("--backend", choices=sorted(spec.backends), default=spec.default_backend)
    g.add_argument("--base-url", default=None, help="override the backend's URL, e.g. http://gpu-node:8000/v1")
    g.add_argument("--model", default=None, help="served model name / API model id (default: the backend's)")
    g.add_argument("--api-key-env", default=None, help="name of the environment variable holding the API key")
    g.add_argument("--reasoning-effort", default=spec.default_effort, help=spec.effort_help)
    g.add_argument("--max-tokens", type=int, default=spec.default_max_tokens,
                   help="completion budget INCLUDING thinking tokens")
    g.add_argument("--temperature", type=float, default=None, help="default: the model's recommended value")
    g.add_argument("--top-p", type=float, default=None)
    g.add_argument("--top-k", type=int, default=None)
    g.add_argument("--min-p", type=float, default=None)
    g.add_argument("--presence-penalty", type=float, default=None)
    g.add_argument("--repetition-penalty", type=float, default=None)
    g.add_argument("--request-seed", type=int, default=None, help="per-request sampling seed (vLLM / SGLang)")
    g.add_argument("--stream", action=argparse.BooleanOptionalAction, default=None,
                   help="stream responses (default: on for open models, off for GPT)")
    g.add_argument("--extra-body", default=None, help="JSON object merged into every request body")
    g.add_argument("--save-reasoning", action=argparse.BooleanOptionalAction, default=True,
                   help="write thinking traces to reasoning.jsonl")
    g.add_argument("--no-preflight", action="store_true", help="skip the /models check of a local server")
    if spec.add_args:
        spec.add_args(g)

    s = ap.add_argument_group("samples (identical to model.py)")
    s.add_argument("--dataset", default="/home/aditya.m11/tcs/p1_rai/code/dataset-tex",
                   help="root dir with <arxiv_id>/input.tex, compute.json (+ knobs.json, perturb_text.json)")
    s.add_argument("--gt", default=None, help="combined GT json instead of <paper>/compute.json")
    s.add_argument("--from-annotations", default=None,
                   help="reuse the samples of an earlier run (identical prompts and gold labels for every model)")
    s.add_argument("--out-dir", default=spec.default_out_dir)
    s.add_argument("--papers", nargs="*", help="only these paper ids")
    s.add_argument("--n-perturbed", type=int, default=4, help="instances per paper (a twin counts; pairs never split)")
    s.add_argument("--base-seed", "--seed", dest="base_seed", type=int, default=0,
                   help="seed: the same seed, settings and input files give identical samples")
    s.add_argument("--k-min", type=int, default=0)
    s.add_argument("--k-max", type=int, default=4)
    s.add_argument("--gpu-direction", choices=P.GPU_DIRECTIONS, default="mixed")
    s.add_argument("--p-up", type=float, default=P.P_UP)
    s.add_argument("--p-same", type=float, default=P.P_SAME)
    s.add_argument("--gpu-model", choices=("roofline", "compute", "conservative"), default="roofline")
    s.add_argument("--text-mode", choices=("template", "llm", "mixed"), default="mixed")
    s.add_argument("--train-share", type=float, default=P.TRAIN_SHARE_MIN)
    s.add_argument("--scratch-min-eff", type=float, default=P.SCRATCH_MIN_EFF)
    s.add_argument("--min-margin", type=float, default=P.MIN_MARGIN)
    s.add_argument("--margin-mode", choices=("spread", "tight"), default=P.MARGIN_MODE)
    s.add_argument("--no-pairs", action="store_true")
    s.add_argument("--pair-min-margin", type=float, default=P.PAIR_MIN_MARGIN)
    s.add_argument("--keep-unstable", action="store_true")
    s.add_argument("--no-balance", action="store_true")
    s.add_argument("--originals", action="store_true")
    s.add_argument("--include-review", action="store_true")
    s.add_argument("--no-target", action="store_true")

    r = ap.add_argument_group("run")
    r.add_argument("--workers", type=int, default=8, help="parallel requests (local vLLM: 32-64 is fine)")
    r.add_argument("--limit", type=int, default=0, help="only query the first N samples (testing)")
    r.add_argument("--retries", type=int, default=6)
    r.add_argument("--timeout", type=int, default=600,
                   help="seconds; streaming: max silence between chunks, otherwise: whole request")
    r.add_argument("--dry-run", action="store_true", help="build annotations only, no API calls")
    return ap


def resolve(args, spec: Spec, need_key: bool) -> Runtime:
    b = spec.backends[args.backend]
    args.base_url = (args.base_url or b.base_url or "").rstrip("/")
    args.model = args.model or b.model
    if args.stream is None:
        args.stream = b.stream
    if not args.base_url:
        sys.exit(f"--backend {args.backend}: no URL. Pass --base-url"
                 + (" or export AZURE_API_BASE" if b.kind == "azure" else ""))
    if not args.model:
        sys.exit(f"--backend {args.backend}: no model name. Pass --model")

    sampling = dict(b.sampling)
    for k in SAMPLING_FLAGS:
        v = getattr(args, k)
        if v is not None:
            sampling[k] = v
    try:
        extra = json.loads(args.extra_body) if args.extra_body else {}
    except json.JSONDecodeError as e:
        sys.exit(f"--extra-body is not valid JSON: {e}")
    if not isinstance(extra, dict):
        sys.exit("--extra-body must be a JSON object")

    body = {} if b.kind == "azure" else {"model": args.model}
    body[b.token_param] = args.max_tokens
    body.update(sampling)
    if spec.thinking_payload:
        deep_update(body, spec.thinking_payload(args, args.backend, b))
    if args.request_seed is not None:
        if b.kind == "anthropic":
            sys.exit("--request-seed is not supported by the Claude API")
        body["seed"] = args.request_seed
    if args.stream:
        body["stream"] = True
        if b.kind != "anthropic":
            body["stream_options"] = {"include_usage": True}
    deep_update(body, extra)

    if b.kind == "azure":
        ver = os.environ.get("AZURE_API_VERSION", "2025-03-01-preview")
        url = f"{args.base_url}/openai/deployments/{args.model}/chat/completions?api-version={ver}"
    elif b.kind == "anthropic":
        url = f"{args.base_url}/v1/messages"
    else:
        url = f"{args.base_url}/chat/completions"

    envs = (args.api_key_env,) if args.api_key_env else b.key_envs
    key_env = next((e for e in envs if os.environ.get(e)), None)
    key = os.environ[key_env] if key_env else ""
    if need_key and b.key_required and not key:
        sys.exit(f"No API key for --backend {args.backend}: export {' or '.join(envs) or '--api-key-env'}")
    headers = {"Content-Type": "application/json"}
    if key:
        if b.kind == "azure":
            headers["api-key"] = key
        else:
            headers["Authorization"] = f"Bearer {key}"
    if b.kind == "anthropic":
        headers["anthropic-version"] = os.environ.get("ANTHROPIC_VERSION", "2026-10-21")
        if os.environ.get("ANTHROPIC_WORKSPACE_ID"):          # needed only for organization-scoped keys
            headers["anthropic-workspace-id"] = os.environ["ANTHROPIC_WORKSPACE_ID"]
    return Runtime(backend=b, url=url, headers=headers, body=body, key_env=key_env)


def public_headers(rt: Runtime) -> dict:
    """Request headers safe to record in the manifest (no credentials)."""
    return {k: v for k, v in rt.headers.items() if k.lower() not in ("authorization", "api-key", "x-api-key")}


def preflight(rt: Runtime, args) -> dict:
    """Local server: is it up, and does it serve --model? Returns what /models reports (checkpoint, context)."""
    try:
        r = requests.get(f"{args.base_url}/models", headers=rt.headers, timeout=20)
    except requests.RequestException as e:
        sys.exit(f"Cannot reach {args.base_url}/models ({type(e).__name__}). Is the server running and is the "
                 f"URL right? (start it first; see README_open_models.md)")
    if r.status_code != 200:
        print(f"warning: GET /models returned HTTP {r.status_code}; continuing without the check")
        return {}
    data = r.json().get("data") or []
    ids = [m.get("id") for m in data]
    if args.model not in ids:
        sys.exit(f"The server serves {ids}, not '{args.model}'. Pass --model {ids[0] if ids else '...'} "
                 f"or start the server with --served-model-name {args.model}")
    m = next(x for x in data if x.get("id") == args.model)
    return {"id": m.get("id"), "root": m.get("root"), "max_model_len": m.get("max_model_len"),
            "owned_by": m.get("owned_by")}


# ---------------------------------------------------------------------------
# One request (streaming or not) -> final answer, thinking trace, metadata
# ---------------------------------------------------------------------------
def _post_plain(rt: Runtime, payload: dict, timeout: int) -> dict:
    r = requests.post(rt.url, headers=rt.headers, json=payload, timeout=(30, timeout))
    if r.status_code != 200:
        return {"status": r.status_code, "error": f"HTTP {r.status_code}: {r.text[:300]}"}
    j = r.json()
    if j.get("error"):
        return {"status": 200, "error": f"API error: {json.dumps(j['error'])[:300]}"}
    ch = j["choices"][0]
    msg = ch.get("message") or {}
    return {"status": 200, "error": None, "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "finish_reason": ch.get("finish_reason"), "usage": j.get("usage"), "model_returned": j.get("model")}


def _post_stream(rt: Runtime, payload: dict, timeout: int) -> dict:
    content, reasoning = [], []
    finish = usage = model_ret = None
    done = False
    with requests.post(rt.url, headers=rt.headers, json=payload, stream=True, timeout=(30, timeout)) as r:
        if r.status_code != 200:
            return {"status": r.status_code, "error": f"HTTP {r.status_code}: {r.text[:300]}"}
        for raw in r.iter_lines():
            if not raw:
                continue
            line = raw.decode("utf-8", "replace")
            if not line.startswith("data:"):
                continue                                        # SSE comments / keep-alives
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            try:
                j = json.loads(data)
            except json.JSONDecodeError:
                continue
            if j.get("error"):
                return {"status": 200, "error": f"stream error: {json.dumps(j['error'])[:300]}"}
            usage = j.get("usage") or usage
            model_ret = j.get("model") or model_ret
            for ch in j.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content"):
                    content.append(d["content"])
                rc = d.get("reasoning_content") or d.get("reasoning")   # servers name it either way
                if rc:
                    reasoning.append(rc)
                finish = ch.get("finish_reason") or finish
    if finish is None and not done:
        return {"status": 200, "error": "stream ended early (no finish_reason, no [DONE])"}
    return {"status": 200, "error": None, "content": "".join(content), "reasoning": "".join(reasoning),
            "finish_reason": finish, "usage": usage, "model_returned": model_ret}


# --- Claude Messages API (native, not OpenAI-compatible) ---------------------
# stop_reason -> the OpenAI-style finish_reason the GPT runs store in results.jsonl (raw value kept in reasoning.jsonl)
ANTHROPIC_FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length",
                    "model_context_window_exceeded": "length", "refusal": "content_filter"}


def _post_anthropic_plain(rt: Runtime, payload: dict, timeout: int) -> dict:
    r = requests.post(rt.url, headers=rt.headers, json=payload, timeout=(30, timeout))
    if r.status_code != 200:
        return {"status": r.status_code, "error": f"HTTP {r.status_code}: {r.text[:300]}"}
    j = r.json()
    if j.get("type") == "error":
        return {"status": 200, "error": f"API error: {json.dumps(j.get('error'))[:300]}"}
    blocks = j.get("content") or []
    stop = j.get("stop_reason")
    return {"status": 200, "error": None,
            "content": "".join(b.get("text", "") for b in blocks if b.get("type") == "text"),
            "reasoning": "\n".join(b["thinking"] for b in blocks if b.get("type") == "thinking" and b.get("thinking")),
            "finish_reason": ANTHROPIC_FINISH.get(stop, stop), "stop_raw": {"stop_reason": stop,
                                                                           "stop_details": j.get("stop_details")},
            "usage": j.get("usage"), "model_returned": j.get("model")}


def _post_anthropic_stream(rt: Runtime, payload: dict, timeout: int) -> dict:
    text, thinking = [], []
    usage, stop, details, model_ret, done = {}, None, None, None, False
    with requests.post(rt.url, headers=rt.headers, json=payload, stream=True, timeout=(30, timeout)) as r:
        if r.status_code != 200:
            return {"status": r.status_code, "error": f"HTTP {r.status_code}: {r.text[:300]}"}
        for raw in r.iter_lines():
            if not raw:
                continue
            line = raw.decode("utf-8", "replace")
            if not line.startswith("data:"):
                continue                                        # "event: ..." lines; the type is repeated in data
            try:
                j = json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue
            t = j.get("type")
            if t == "error":
                return {"status": 200, "error": f"stream error: {json.dumps(j.get('error'))[:300]}"}
            if t == "message_start":
                m = j.get("message") or {}
                model_ret = m.get("model")
                usage.update(m.get("usage") or {})
            elif t == "content_block_delta":
                d = j.get("delta") or {}
                if d.get("type") == "text_delta":
                    text.append(d.get("text", ""))
                elif d.get("type") == "thinking_delta" and d.get("thinking"):
                    thinking.append(d["thinking"])
            elif t == "content_block_stop" and thinking and not thinking[-1].endswith("\n"):
                thinking.append("\n")
            elif t == "message_delta":
                d = j.get("delta") or {}
                stop = d.get("stop_reason") or stop
                details = d.get("stop_details") or details
                usage.update(j.get("usage") or {})
            elif t == "message_stop":
                done = True
                break
    if not done:
        return {"status": 200, "error": "stream ended early (no message_stop)"}
    return {"status": 200, "error": None, "content": "".join(text), "reasoning": "".join(thinking).strip(),
            "finish_reason": ANTHROPIC_FINISH.get(stop, stop), "stop_raw": {"stop_reason": stop, "stop_details": details},
            "usage": usage or None, "model_returned": model_ret}


def split_thinking(content: str, reasoning: str, finish_reason, think_tags: bool) -> tuple:
    """-> (final answer, thinking trace, truncated_in_thinking). Needed when the server runs without a reasoning
    parser: the thinking then arrives inside content, and a draft 'Verdict:' line in it must not be parsed."""
    truncated = False
    if think_tags:
        if "</think>" in content:
            head, _, tail = content.rpartition("</think>")
            reasoning = (reasoning + "\n" if reasoning else "") + head.replace("<think>", "", 1)
            content = tail
        elif "<think>" in content:                                # opened, never closed: ran out of tokens
            reasoning = (reasoning + "\n" if reasoning else "") + content.replace("<think>", "", 1)
            content, truncated = "", True
        elif finish_reason == "length" and not reasoning and content:
            # the chat template opened <think> itself and the budget ended before </think>: all of it is thinking
            reasoning, content, truncated = content, "", True
    if finish_reason == "length" and not content.strip():
        truncated = True
    return content.strip(), reasoning, truncated


def call(prompt: str, rt: Runtime, args) -> dict:
    payload = copy.deepcopy(rt.body)
    payload["messages"] = [{"role": "user", "content": prompt}]
    last, attempt = None, 0
    for attempt in range(args.retries):
        t0 = time.time()
        try:
            if rt.backend.kind == "anthropic":
                post = _post_anthropic_stream if args.stream else _post_anthropic_plain
            else:
                post = _post_stream if args.stream else _post_plain
            res = post(rt, payload, args.timeout)
            if res.get("error") is None:
                text, rsn, trunc = split_thinking(res["content"], res["reasoning"], res["finish_reason"],
                                                  rt.backend.think_tags)
                return {"text": text, "reasoning": rsn, "truncated_in_thinking": trunc,
                        "stop_raw": res.get("stop_raw"),
                        "finish_reason": res["finish_reason"], "usage": res["usage"],
                        "model_returned": res["model_returned"], "latency_s": round(time.time() - t0, 2),
                        "error": None, "attempts": attempt + 1}
            last = res["error"]
            st = res.get("status")
            if st and st != 200 and st not in RETRYABLE and st < 500:
                break                                            # non-retryable: bad key, bad request, too long
        except (requests.RequestException, ValueError, KeyError, IndexError) as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(min(60, 2 ** attempt * 2))
    return {"text": "", "reasoning": "", "truncated_in_thinking": False, "stop_raw": None, "finish_reason": None,
            "usage": None,
            "model_returned": None, "latency_s": None, "error": last, "attempts": attempt + 1}


# ---------------------------------------------------------------------------
# Querying: same records as model.run_queries, plus the reasoning.jsonl sidecar
# ---------------------------------------------------------------------------
def run_queries(samples: list, res_path: str, rsn_path: str, rt: Runtime, args) -> dict:
    done = {r["instance_id"] for r in M.read_jsonl(res_path) if not r.get("error")}
    todo = [s for s in samples if s["instance_id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(done)} already answered, {len(todo)} to run")
    lock = threading.Lock()

    def work(s):
        out = call(s["prompt"], rt, args)
        rec = {k: v for k, v in s.items() if k != "prompt"}
        parsed = M.parse_response(out["text"])
        rec.update({"model": args.model, "reasoning_effort": args.reasoning_effort or None,
                    "response": out["text"], "reason": out["text"], **parsed,
                    "time_estimate_vs_gold": M.time_vs_gold(s, parsed),
                    "finish_reason": out["finish_reason"], "usage": out["usage"],
                    "latency_s": out["latency_s"], "attempts": out.get("attempts"), "error": out["error"],
                    "answered_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        rec["correct"] = (rec["pred_label"] == rec["gold_label"]) if not out["error"] else None
        side = None
        if args.save_reasoning and not out["error"]:
            side = {"instance_id": s["instance_id"], "model": args.model, "model_returned": out["model_returned"],
                    "finish_reason": out["finish_reason"], "stop_raw": out.get("stop_raw"),
                    "truncated_in_thinking": out["truncated_in_thinking"], "reasoning_chars": len(out["reasoning"]), "usage": out["usage"],
                    "answered_at": rec["answered_at"], "reasoning": out["reasoning"]}
        with lock:
            with open(res_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if side:
                with open(rsn_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(side, ensure_ascii=False) + "\n")
        return rec, out

    st = {"ok": 0, "err": 0, "hit": 0, "unparsed": 0, "truncated": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, s) for s in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            r, out = fu.result()
            if r["error"]:
                st["err"] += 1
                print(f"[{i}/{len(todo)}] {r['instance_id']}: ERROR {r['error'][:120]}")
                continue
            st["ok"] += 1
            st["hit"] += bool(r["correct"])
            st["unparsed"] += r["pred_label"] is None
            st["truncated"] += bool(out["truncated_in_thinking"])
            flag = "  [ran out of tokens while thinking]" if out["truncated_in_thinking"] else ""
            print(f"[{i}/{len(todo)}] {r['instance_id']}: gold={r['gold_label']} pred={r['pred_label']}{flag}")
    return st


# ---------------------------------------------------------------------------
def main(spec: Spec, argv=None):
    args = build_parser(spec).parse_args(argv)
    rt = resolve(args, spec, need_key=not args.dry_run)
    if not args.out_dir:
        args.out_dir = os.path.join("runs", args.model)
    print(f"Using model: {args.model}  (backend {args.backend}, {rt.url})")

    # identical to model.py: perturb.py settings
    P.set_gpu_model(args.gpu_model)
    P.set_text_mode(args.text_mode)
    P.set_train_share(args.train_share)
    P.set_scratch_min_eff(args.scratch_min_eff)
    P.set_margin(args.min_margin, args.margin_mode)
    P.set_require_stable(not args.keep_unstable)
    P.set_pairs(not args.no_pairs, args.pair_min_margin)

    os.makedirs(args.out_dir, exist_ok=True)
    ann_path = os.path.join(args.out_dir, "annotations.jsonl")
    res_path = os.path.join(args.out_dir, "results.jsonl")
    rsn_path = os.path.join(args.out_dir, "reasoning.jsonl")

    if args.from_annotations:
        samples, dropped = M.load_annotations(args.from_annotations), []
        if os.path.abspath(args.from_annotations) != os.path.abspath(ann_path):
            shutil.copyfile(args.from_annotations, ann_path)
        print(f"{len(samples)} samples reused from {args.from_annotations}")
    else:
        samples, dropped = M.build_samples(args)
        M.write_jsonl(ann_path, samples)
        if dropped:
            M.write_jsonl(os.path.join(args.out_dir, "annotations_dropped.jsonl"), dropped)
            print(f"balance: {len(dropped)} samples dropped (label guessable from the budget GPU / direction) -> "
                  f"annotations_dropped.jsonl")

    if rt.backend.local and not args.dry_run and not args.no_preflight:
        rt.server = preflight(rt, args)
        longest = max((len(s["prompt"]) for s in samples), default=0)
        approx = int(longest / 3.2)                       # LaTeX: roughly 3-4 characters per token
        mml = (rt.server or {}).get("max_model_len")
        print(f"server: {rt.server}")
        print(f"longest prompt: {longest} chars (~{approx} tokens) + max_tokens {args.max_tokens}")
        if mml and approx + args.max_tokens > mml:
            print(f"WARNING: ~{approx + args.max_tokens} tokens may exceed the server's max_model_len {mml}: "
                  f"long papers will fail with HTTP 400. Raise --max-model-len on the server or lower --max-tokens.")

    # identical to model.py: manifest (+ a 'runner' block describing the open-model transport; never the key)
    man_path = os.path.join(args.out_dir, "run_manifest.json")
    if args.from_annotations:
        src_man = os.path.join(os.path.dirname(os.path.abspath(args.from_annotations)), "run_manifest.json")
        man = P.load_json(src_man) or {"note": "source manifest not found"}
        man["reused_annotations"] = {"from": args.from_annotations, "sha256": P._sha_file(ann_path)}
    else:
        man = P.write_manifest(man_path, {k: v for k, v in vars(args).items()}, ann_path, len(samples),
                               len(dropped), args.dataset, args.gt)
    man.update({"model_py": {"model": args.model, "reasoning_effort": args.reasoning_effort or None,
                             "max_tokens": args.max_tokens, "prompt_template_sha256": M.PROMPT_SHA,
                             "include_target": not args.no_target, "originals": args.originals}})
    man["runner"] = {"script": spec.script, "family": spec.family, "backend": args.backend,
                     "url": rt.url, "headers": public_headers(rt), "api_key_env": rt.key_env, "stream": args.stream,
                     "request_body": rt.body, "server": rt.server,
                     "thinking_split": rt.backend.think_tags, "save_reasoning": args.save_reasoning,
                     "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, sort_keys=True)

    counts = {}
    for s in samples:
        k = (s["type"], s["gold_label"])
        counts[k] = counts.get(k, 0) + 1
    print(f"{len(samples)} samples from {len({s['paper_id'] for s in samples})} papers -> {ann_path}")
    for (t, lab), c in sorted(counts.items()):
        print(f"  {t:12s} {lab:18s} {c}")
    print(f"annotations sha256 {P._sha_file(ann_path)[:16]}... (identical across models = identical samples)")
    print(f"request body (without messages): {json.dumps(rt.body)}")
    if args.dry_run:
        return

    st = run_queries(samples, res_path, rsn_path, rt, args)
    print(f"done: {st['ok']} answered ({st['hit']} matching gold), {st['err']} errors -> {res_path}"
          + ("  (re-run to retry the errors)" if st["err"] else ""))
    if st["unparsed"]:
        print(f"  {st['unparsed']} answers without a readable verdict (pred_label = None)")
    if st["truncated"]:
        print(f"  {st['truncated']} ran out of tokens while thinking -> pred_label None. Raise --max-tokens; these "
              f"are kept as answered (like model.py). To redo them, delete their lines from results.jsonl and re-run.")