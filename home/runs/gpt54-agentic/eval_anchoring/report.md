# Anchoring report

- Generated: 2026-12-09 19:22:11
- Run dirs: runs/gpt54-agentic/
- Command: `plot_anchoring.py --run_dirs runs/gpt54-agentic/`
- Figure: [anchoring.pdf](anchoring.pdf)

## Output

```text
[gpt54-agentic] perturbed rows in csv=335  dropped: parse_error=190, invalid_value=10  kept=135
gpt54-agentic: n=135 papers=65  slope est~gold 0.73  |  slope (est/gold)~(budget/gold) 0.66
   joint fit (log10): est ~ 0.26*gold [0.17, 0.36] + 0.62*budget [0.52, 0.72]  (95% CI, papers resampled)
   budget lies inside the model's estimated range: 6.7% of answers
```
