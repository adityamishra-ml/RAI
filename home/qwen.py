#!/usr/bin/env python3
"""
run_qwen.py -- Qwen3.5-27B on the compute-feasibility samples.
Same samples, prompt, parsing and output files as model.py (see oss_common.py).

Backends
  local      your own vLLM / SGLang server (OpenAI-compatible), served as "qwen3.5-27b"
             Qwen/Qwen3.5-27B-FP8 on ONE 80 GB GPU (H100 / H200), or Qwen/Qwen3.5-27B (BF16) on 2 GPUs (TP 2);
             vLLM >= 0.17.0, --reasoning-parser qwen3, --language-model-only
  dashscope  Alibaba Cloud Model Studio (OpenAI-compatible mode); key in DASHSCOPE_API_KEY.
             Check the exact model id in your Model Studio console (--model).
  custom     any other OpenAI-compatible provider: --base-url, --model, --api-key-env, --extra-body

Thinking
  Qwen3.5 thinks by default; there is no effort control. --no-thinking switches it off (not recommended here).
  Sampling = Qwen's recommendation for thinking mode, general tasks:
  temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence_penalty 1.5, repetition_penalty 1.0;
  max output 32768 tokens.

Usage
  python run_qwen.py --from-annotations runs/gpt56/annotations.jsonl --limit 1                  # smoke test
  python run_qwen.py --from-annotations runs/gpt56/annotations.jsonl --workers 32
Re-running resumes: samples already answered without error are skipped.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oss_common import Backend, Spec, main                                # noqa: E402

SAMPLING_LOCAL = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                  "presence_penalty": 1.5, "repetition_penalty": 1.0}
SAMPLING_API = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}

BACKENDS = {
    "local": Backend(base_url="http://localhost:8000/v1", model="qwen3.5-27b",
                     key_envs=("VLLM_API_KEY",), key_required=False, local=True, sampling=SAMPLING_LOCAL),
    "dashscope": Backend(base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1", model="qwen3.5-27b",
                         key_envs=("DASHSCOPE_API_KEY",), sampling=SAMPLING_API),
    "custom": Backend(base_url="", model="", key_envs=("OPENAI_COMPAT_API_KEY",), key_required=False,
                      sampling=SAMPLING_API),
}


def add_args(g):
    g.add_argument("--no-thinking", action="store_true", help="switch thinking off (Qwen's non-thinking mode)")


def thinking(args, name, b):
    if args.reasoning_effort:
        print(f"note: Qwen3.5 has no reasoning-effort control; ignoring --reasoning-effort {args.reasoning_effort}")
        args.reasoning_effort = ""
    on = not args.no_thinking
    if name == "dashscope":
        return {"enable_thinking": on}
    if name == "local":
        return {"chat_template_kwargs": {"enable_thinking": on}}
    return {}


SPEC = Spec(
    family="qwen3.5-27b", script="run_qwen.py", backends=BACKENDS, default_backend="local",
    default_out_dir="runs/qwen3.5-27b", default_max_tokens=32768, default_effort="",
    effort_help="not supported by Qwen3.5 (ignored)", thinking_payload=thinking, add_args=add_args)

if __name__ == "__main__":
    main(SPEC)