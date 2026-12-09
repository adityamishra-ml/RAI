# Anchoring report

- Generated: 2026-12-09 19:35:47
- Run dirs: runs/gpt56-sol
- Command: `plot_anchoring.py --run_dirs runs/gpt56-sol`
- Figure: [anchoring.pdf](anchoring.pdf)

## Output

```text
[gpt56-sol] perturbed rows in csv=335  dropped: parse_error=195, invalid_value=9  kept=131
gpt56-sol: n=131 papers=63  slope est~gold 0.68  |  slope (est/gold)~(budget/gold) 0.43
   joint fit (log10): est ~ 0.42*gold [0.35, 0.50] + 0.34*budget [0.25, 0.45]  (95% CI, papers resampled)
   budget lies inside the model's estimated range: 7.6% of answers
```
