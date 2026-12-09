# Anchoring report

- Generated: 2026-12-09 09:03:40
- Run dirs: runs/analytic/
- Command: `plot_anchoring.py --run_dirs runs/analytic/`
- Figure: [anchoring.pdf](anchoring.pdf)

## Output

```text
[analytic] perturbed rows in csv=335  dropped: parse_error=247, invalid_value=6  kept=82
analytic: n=82 papers=39  slope est~gold 0.08  |  slope (est/gold)~(budget/gold) 0.55
   joint fit (log10): est ~ 0.06*gold [-0.40, 0.52] + 0.05*budget [-0.40, 0.49]  (95% CI, papers resampled)
   budget lies inside the model's estimated range: 0.0% of answers
```
