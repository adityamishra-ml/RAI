# Anchoring report

- Generated: 2026-12-09 09:04:43
- Run dirs: runs/gpt56-sol
- Command: `plot_anchoring.py --run_dirs runs/gpt56-sol`
- Figure: [anchoring.pdf](anchoring.pdf)

## Output

```text
[gpt56-sol] perturbed rows in csv=335  dropped: parse_error=192, invalid_value=9  kept=134
gpt56-sol: n=134 papers=65  slope est~gold 0.69  |  slope (est/gold)~(budget/gold) 0.45
   joint fit (log10): est ~ 0.41*gold [0.31, 0.49] + 0.37*budget [0.27, 0.48]  (95% CI, papers resampled)
   budget lies inside the model's estimated range: 9.0% of answers
```
