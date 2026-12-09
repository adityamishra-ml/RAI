# Anchoring report

- Generated: 2026-12-09 09:04:30
- Run dirs: runs/gpt54-agentic/
- Command: `plot_anchoring.py --run_dirs runs/gpt54-agentic/`
- Figure: [anchoring.pdf](anchoring.pdf)

## Output

```text
[gpt54-agentic] perturbed rows in csv=335  dropped: parse_error=193, invalid_value=10  kept=132
gpt54-agentic: n=132 papers=65  slope est~gold 0.74  |  slope (est/gold)~(budget/gold) 0.68
   joint fit (log10): est ~ 0.25*gold [0.13, 0.38] + 0.63*budget [0.52, 0.74]  (95% CI, papers resampled)
   budget lies inside the model's estimated range: 8.3% of answers
```
