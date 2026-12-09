# Anchoring report

- Generated: 2026-12-09 09:04:01
- Run dirs: runs/claude-opus-5-5
- Command: `plot_anchoring.py --run_dirs runs/claude-opus-5-5`
- Figure: [anchoring.pdf](anchoring.pdf)

## Output

```text
[claude-opus-5-5] perturbed rows in csv=335  dropped: parse_error=192, invalid_value=8  kept=135
claude-opus-5-5: n=135 papers=65  slope est~gold 0.76  |  slope (est/gold)~(budget/gold) 0.29
   joint fit (log10): est ~ 0.59*gold [0.49, 0.70] + 0.22*budget [0.13, 0.31]  (95% CI, papers resampled)
   budget lies inside the model's estimated range: 7.4% of answers
```
