# Anchoring report

- Generated: 2026-12-09 09:04:09
- Run dirs: runs/claude-opus-5-5-agentic/
- Command: `plot_anchoring.py --run_dirs runs/claude-opus-5-5-agentic/`
- Figure: [anchoring.pdf](anchoring.pdf)

## Output

```text
[claude-opus-5-5-agentic] perturbed rows in csv=335  dropped: parse_error=190, invalid_value=10  kept=135
claude-opus-5-5-agentic: n=135 papers=65  slope est~gold 0.77  |  slope (est/gold)~(budget/gold) 0.28
   joint fit (log10): est ~ 0.61*gold [0.49, 0.70] + 0.21*budget [0.11, 0.32]  (95% CI, papers resampled)
   budget lies inside the model's estimated range: 7.4% of answers
```
