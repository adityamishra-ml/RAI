#!/usr/bin/env python3
"""
run_claude.py -- Claude (Anthropic API) on the compute-feasibility samples.
Same samples, prompt, parsing and output files as model.py (see oss_common.py).

Uses the native Messages API (POST https://api.anthropic.com/v1/messages, anthropic-version 2026-10-21).
Models (--model):  claude-opus-5-5 (default) | claude-sonnet-5-5 | claude-haiku-5-5 | claude-fable-5-2
Output dir default: runs/<model>.

Thinking / effort
  The 5.x models think adaptively by default. The script sends
      "thinking": {"type": "adaptive", "display": "summarized"}
  so that reasoning.jsonl gets Claude's SUMMARIZED thinking (the API's default on these models is "omitted",
  i.e. empty). Billing is the same either way; --thinking-display omitted skips the summaries.
  Effort goes in "output_config": {"effort": low | medium | high | xhigh | max}. Without --reasoning-effort the
  model's own default applies (Opus 5.5 and Haiku 5.5: medium; Sonnet 5.5 and Fable 5.2: high), as the GPT runs
  used the API default.
  --no-thinking sends {"type": "disabled"}: accepted only by Haiku 5.5 (effort high or below); Opus 5.5 and
  Fable 5.2 reject it.
  API version 2026-10-21 removed temperature / top_p / top_k: they cannot be set.

Key
  export ANTHROPIC_API_KEY=sk-ant-...        (sent as "Authorization: Bearer ...")
  If the key is scoped to the ORGANIZATION rather than one workspace, also
  export ANTHROPIC_WORKSPACE_ID=wrkspc_...  (Console -> Settings -> Workspaces -> ID column)

Usage
  python run_claude.py --from-annotations runs/gpt56-sol/annotations.jsonl --limit 1                  # smoke test
  python run_claude.py --from-annotations runs/gpt56-sol/annotations.jsonl --workers 4
  python run_claude.py --model claude-sonnet-5-5 --reasoning-effort high --from-annotations ...
Re-running resumes: samples already answered without error are skipped.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oss_common import SAMPLING_FLAGS, Backend, Spec, main                 # noqa: E402

EFFORTS = ("low", "medium", "high", "xhigh", "max")

BACKENDS = {
    "anthropic": Backend(base_url=os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
                         model="claude-opus-5-5", key_envs=("ANTHROPIC_API_KEY",), kind="anthropic",
                         stream=True, token_param="max_tokens", think_tags=False),
}


def add_args(g):
    g.add_argument("--thinking-display", choices=("summarized", "omitted"), default="summarized",
                   help="summarized: thinking summaries go to reasoning.jsonl; omitted: empty (slightly faster)")
    g.add_argument("--no-thinking", action="store_true",
                   help="thinking off (Haiku 5.5 only, effort <= high; Opus 5.5 / Fable 5.2 reject it)")


def thinking(args, name, b):
    bad = [f"--{k.replace('_', '-')}" for k in SAMPLING_FLAGS if getattr(args, k) is not None]
    if bad:
        sys.exit(f"{', '.join(bad)}: the Claude API (version 2026-10-21) no longer accepts sampling parameters")
    eff = (args.reasoning_effort or "").strip().lower()
    if eff and eff not in EFFORTS:
        sys.exit(f"--reasoning-effort must be one of {', '.join(EFFORTS)}")
    out = {"thinking": {"type": "disabled"} if args.no_thinking
           else {"type": "adaptive", "display": args.thinking_display}}
    if eff:
        out["output_config"] = {"effort": eff}
    return out


SPEC = Spec(
    family="claude", script="run_claude.py", backends=BACKENDS, default_backend="anthropic",
    default_out_dir=None, default_max_tokens=32000, default_effort="",
    effort_help="low | medium | high | xhigh | max; omit for the model's default (as in the GPT runs)",
    thinking_payload=thinking, add_args=add_args)

if __name__ == "__main__":
    main(SPEC)