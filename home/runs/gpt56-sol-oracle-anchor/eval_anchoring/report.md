# Anchoring report

- Generated: 2026-12-09 09:04:57
- Run dirs: runs/gpt56-sol-oracle-anchor/
- Command: `plot_anchoring.py --run_dirs runs/gpt56-sol-oracle-anchor/`
- Figure: [anchoring.pdf](anchoring.pdf)

## Output

```text
[gpt56-sol-oracle-anchor] perturbed rows in csv=335  dropped: parse_error=192, invalid_value=8  kept=135
gpt56-sol-oracle-anchor: n=135 papers=65  slope est~gold 0.82  |  slope (est/gold)~(budget/gold) 0.23
   joint fit (log10): est ~ 0.68*gold [0.57, 0.78] + 0.18*budget [0.10, 0.25]  (95% CI, papers resampled)
   budget lies inside the model's estimated range: 2.2% of answers
```
