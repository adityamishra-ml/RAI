#!/usr/bin/env python3
"""
run_deepseek.py -- DeepSeek-V4.1-Flash on the compute-feasibility samples.
Same samples, prompt, parsing and output files as model.py (see oss_common.py).

Backends
  local     your own vLLM / SGLang server (OpenAI-compatible), served as "deepseek-v4.1-flash"
            checkpoint deepseek-ai/DeepSeek-V4.1-Flash-1017 (FP8, MIT licence); needs >= ~614 GB GPU memory
            (one 8x H200 / B200 node); vLLM >= 0.31.0, --reasoning-parser deepseek_v41
  deepseek  DeepSeek's API (https://api.deepseek.com, model "deepseek-flash" = V4.1-Flash); key in DEEPSEEK_API_KEY
  custom    any other OpenAI-compatible provider: --base-url, --model, --api-key-env, --extra-body

Thinking / effort
  API:    {"thinking": {"type": "enabled"}, "reasoning_effort": "low" | "high" | "max"}   (API default: high)
  local:  chat_template_kwargs {"thinking": true, "reasoning_effort": 1..100}. The API maps low/high/max to
          50/75/100, so the same names are sent as those integers locally (parity with the API).
  --reasoning-effort none switches thinking off.

Usage
  # local server on this node (start it first, see README_open_models.md)
  python deepseek.py --from-annotations runs/gpt56/annotations.jsonl --limit 1          # smoke test
  python deepseek.py --from-annotations runs/gpt56/annotations.jsonl --workers 32
  # DeepSeek API
  export DEEPSEEK_API_KEY=...
  python deepseek.py --backend deepseek --from-annotations runs/gpt56/annotations.jsonl --workers 8
Re-running resumes: samples already answered without error are skipped.
"""
import os
import sys

os.environ.setdefault("DEEPSEEK_API_KEY", "")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oss_common import Backend, Spec, main                                # noqa: E402

SAMPLING = {"temperature": 1.0, "top_p": 0.95}          # DeepSeek's published evaluation settings
EFFORT_INT = {"low": 50, "high": 75, "max": 100}        # API name -> effort it maps to (vLLM recipe)

BACKENDS = {
    "local": Backend(base_url="http://localhost:8000/v1", model="deepseek-v4.1-flash",
                     key_envs=("VLLM_API_KEY",), key_required=False, local=True, sampling=SAMPLING),
    "deepseek": Backend(base_url="https://api.deepseek.com", model="deepseek-flash",
                        key_envs=("DEEPSEEK_API_KEY",), sampling=SAMPLING),
    "custom": Backend(base_url="", model="", key_envs=("OPENAI_COMPAT_API_KEY",), key_required=False,
                      sampling=SAMPLING),
}


def thinking(args, name, b):
    eff = (args.reasoning_effort or "").strip().lower()
    off = eff in ("none", "off")
    if name == "deepseek":
        if off:
            return {"thinking": {"type": "disabled"}}
        if eff and eff not in EFFORT_INT:
            sys.exit("--backend deepseek: --reasoning-effort must be low, high, max or none")
        return {"thinking": {"type": "enabled"}, **({"reasoning_effort": eff} if eff else {})}
    if name == "local":
        if off:
            return {"chat_template_kwargs": {"thinking": False}}
        if not eff:
            return {"chat_template_kwargs": {"thinking": True}}
        if eff in EFFORT_INT:
            val = EFFORT_INT[eff]
        else:
            try:
                val = int(eff)
            except ValueError:
                sys.exit("--backend local: --reasoning-effort must be low, high, max, none or an integer 1-100")
            if not 1 <= val <= 100:
                sys.exit("--reasoning-effort integer must be in 1..100")
        return {"chat_template_kwargs": {"thinking": True, "reasoning_effort": val}}
    return {}                                            # custom: provider knobs go into --extra-body


SPEC = Spec(
    family="deepseek-v4.1-flash", script="run_deepseek.py", backends=BACKENDS, default_backend="local",
    default_out_dir="runs/deepseek-v4.1-flash", default_max_tokens=65536, default_effort="high",
    effort_help="low | high | max | none (local also accepts an integer 1-100); default = the API's default",
    thinking_payload=thinking)

if __name__ == "__main__":
    main(SPEC)