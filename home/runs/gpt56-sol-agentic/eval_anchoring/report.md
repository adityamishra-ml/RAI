# Anchoring report

- Generated: 2026-12-09 19:35:52
- Run dirs: runs/gpt56-sol-agentic/
- Command: `plot_anchoring.py --run_dirs runs/gpt56-sol-agentic/`
- Figure: [anchoring.pdf](anchoring.pdf)

## Output

```text
[gpt56-sol-agentic] perturbed rows in csv=335  dropped: parse_error=193, invalid_value=9  kept=133
gpt56-sol-agentic: n=133 papers=65  slope est~gold 0.64  |  slope (est/gold)~(budget/gold) 0.44
   joint fit (log10): est ~ 0.39*gold [0.29, 0.48] + 0.33*budget [0.23, 0.43]  (95% CI, papers resampled)
   budget lies inside the model's estimated range: 9.8% of answers
```
