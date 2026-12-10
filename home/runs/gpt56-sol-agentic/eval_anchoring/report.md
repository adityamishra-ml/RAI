# Anchoring report

- Generated: 2026-12-10 06:51:02
- Run dirs: runs/gpt56-sol-agentic/
- Command: `plot_anchoring.py --run_dirs runs/gpt56-sol-agentic/`
- Figure: [anchoring.pdf](anchoring.pdf)

## Output

```text
[gpt56-sol-agentic] perturbed rows in csv=335  dropped: parse_error=195, invalid_value=8  kept=132
gpt56-sol-agentic: n=132 papers=65  slope est~gold 0.72  |  slope (est/gold)~(budget/gold) 0.47
   joint fit (log10): est ~ 0.41*gold [0.33, 0.49] + 0.40*budget [0.31, 0.50]  (95% CI, papers resampled)
   budget lies inside the model's estimated range: 7.6% of answers
```
