# Anchoring report

- Generated: 2026-12-09 09:04:50
- Run dirs: runs/gpt56-sol-agentic/
- Command: `plot_anchoring.py --run_dirs runs/gpt56-sol-agentic/`
- Figure: [anchoring.pdf](anchoring.pdf)

## Output

```text
[gpt56-sol-agentic] perturbed rows in csv=335  dropped: parse_error=192, invalid_value=9  kept=134
gpt56-sol-agentic: n=134 papers=65  slope est~gold 0.72  |  slope (est/gold)~(budget/gold) 0.45
   joint fit (log10): est ~ 0.44*gold [0.35, 0.52] + 0.37*budget [0.28, 0.47]  (95% CI, papers resampled)
   budget lies inside the model's estimated range: 8.2% of answers
```
