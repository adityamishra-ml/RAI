# Anchoring report

- Generated: 2026-12-10 08:31:30
- Run dirs: runs/gpt54-agentic/
- Command: `plot_anchoring.py --run_dirs runs/gpt54-agentic/`
- Figure: [anchoring.pdf](anchoring.pdf)

## Output

```text
[gpt54-agentic] perturbed rows in csv=335  dropped: parse_error=194, invalid_value=10  kept=131
gpt54-agentic: n=131 papers=63  slope est~gold 0.74  |  slope (est/gold)~(budget/gold) 0.53
   joint fit (log10): est ~ 0.38*gold [0.25, 0.52] + 0.47*budget [0.34, 0.61]  (95% CI, papers resampled)
   budget lies inside the model's estimated range: 11.5% of answers
```
