# Anchoring report

- Generated: 2026-12-09 19:44:17
- Run dirs: runs/gpt56-sol-oracle-anchor/
- Command: `plot_anchoring.py --run_dirs runs/gpt56-sol-oracle-anchor/`
- Figure: [anchoring.pdf](anchoring.pdf)

## Output

```text
[gpt56-sol-oracle-anchor] perturbed rows in csv=335  dropped: parse_error=192, invalid_value=8  kept=135
gpt56-sol-oracle-anchor: n=135 papers=65  slope est~gold 0.80  |  slope (est/gold)~(budget/gold) 0.24
   joint fit (log10): est ~ 0.66*gold [0.54, 0.78] + 0.18*budget [0.10, 0.26]  (95% CI, papers resampled)
   budget lies inside the model's estimated range: 3.0% of answers
```
