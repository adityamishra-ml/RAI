# Anchoring report

- Generated: 2026-12-09 09:04:23
- Run dirs: runs/gpt54
- Command: `plot_anchoring.py --run_dirs runs/gpt54`
- Figure: [anchoring.pdf](anchoring.pdf)

## Output

```text
[gpt54] perturbed rows in csv=335  dropped: parse_error=193, invalid_value=9  kept=133
gpt54: n=133 papers=65  slope est~gold 0.77  |  slope (est/gold)~(budget/gold) 0.65
   joint fit (log10): est ~ 0.31*gold [0.20, 0.41] + 0.62*budget [0.52, 0.73]  (95% CI, papers resampled)
   budget lies inside the model's estimated range: 3.0% of answers
```
