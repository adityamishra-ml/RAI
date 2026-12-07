#!/usr/bin/env python3
"""
run_glm.py -- GLM-5.3 (Z.ai) on the compute-feasibility samples.
Same samples, prompt, parsing and output files as model.py (see oss_common.py).

Backends
  local   your own vLLM / SGLang server (OpenAI-compatible), served as "glm-5.3"
          checkpoint zai-org/GLM-5.3 (753B, FP8 weights); needs one 8x H200 / B200 node (does NOT fit 8x H100 80GB)
  zai     Z.ai API (https://api.z.ai/api/paas/v4, model "glm-5.3"); key in ZAI_API_KEY
  custom  any other OpenAI-compatible provider: --base-url, --model, --api-key-env, --extra-body

Thinking / effort
  GLM-5.3 always thinks; it cannot be switched off. Effort: low | high | max (model default: max).
  API:    {"thinking": {"type": "enabled"}, "reasoning_effort": ...}
  local:  "reasoning_effort" as a top-level request field (model card). If your vLLM build rejects it
          (HTTP 400 on the smoke test), use --effort-field kwargs to send it via chat_template_kwargs instead.

Usage
  python run_glm.py --from-annotations runs/gpt56/annotations.jsonl --limit 1               # local, smoke test
  python run_glm.py --from-annotations runs/gpt56/annotations.jsonl --workers 32
  export ZAI_API_KEY=...
  python run_glm.py --backend zai --from-annotations runs/gpt56/annotations.jsonl --workers 8
Re-running resumes: samples already answered without error are skipped.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oss_common import Backend, Spec, main                                # noqa: E402

SAMPLING = {"temperature": 1.0, "top_p": 0.95}          # Z.ai's evaluation settings (HLE)
EFFORTS = ("low", "high", "max")

BACKENDS = {
    "local": Backend(base_url="http://localhost:8000/v1", model="glm-5.3",
                     key_envs=("VLLM_API_KEY",), key_required=False, local=True, sampling=SAMPLING),
    "zai": Backend(base_url="https://api.z.ai/api/paas/v4", model="glm-5.3",
                   key_envs=("ZAI_API_KEY",), sampling=SAMPLING),
    "custom": Backend(base_url="", model="", key_envs=("OPENAI_COMPAT_API_KEY",), key_required=False,
                      sampling=SAMPLING),
}


def add_args(g):
    g.add_argument("--effort-field", choices=("top", "kwargs", "both"), default="top",
                   help="local backend: where to send reasoning_effort (top-level field or chat_template_kwargs)")


def thinking(args, name, b):
    eff = (args.reasoning_effort or "").strip().lower()
    if eff and eff not in EFFORTS:
        sys.exit("GLM-5.3: --reasoning-effort must be low, high or max (thinking cannot be disabled)")
    if name == "zai":
        return {"thinking": {"type": "enabled"}, **({"reasoning_effort": eff} if eff else {})}
    if name == "local" and eff:
        out = {}
        if args.effort_field in ("top", "both"):
            out["reasoning_effort"] = eff
        if args.effort_field in ("kwargs", "both"):
            out["chat_template_kwargs"] = {"reasoning_effort": eff}
        return out
    return {}


SPEC = Spec(
    family="glm-5.3", script="run_glm.py", backends=BACKENDS, default_backend="local",
    default_out_dir="runs/glm-5.3", default_max_tokens=65536, default_effort="max",
    effort_help="low | high | max; default = the model's default (max)",
    thinking_payload=thinking, add_args=add_args)

if __name__ == "__main__":
    main(SPEC)