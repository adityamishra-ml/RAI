# Anchoring report

- Generated: 2026-12-09 19:22:06
- Run dirs: runs/gpt54
- Command: `plot_anchoring.py --run_dirs runs/gpt54`
- Figure: [anchoring.pdf](anchoring.pdf)

## Output

```text
[gpt54] perturbed rows in csv=335  dropped: parse_error=191, invalid_value=10  kept=134
gpt54: n=134 papers=65  slope est~gold 0.78  |  slope (est/gold)~(budget/gold) 0.65
   joint fit (log10): est ~ 0.31*gold [0.23, 0.39] + 0.62*budget [0.54, 0.70]  (95% CI, papers resampled)
   budget lies inside the model's estimated range: 6.7% of answers
```
