# Anchoring report

- Generated: 2026-12-10 10:28:00
- Run dirs: runs/gpt56-sol-agentic/
- Command: `plot_anchoring.py --run_dirs runs/gpt56-sol-agentic/`
- Figure: [anchoring.pdf](anchoring.pdf)

## Output

```text
[gpt56-sol-agentic] perturbed rows in csv=335  dropped: parse_error=195, invalid_value=8  kept=132
gpt56-sol-agentic: n=132 papers=64  slope est~gold 0.77  |  slope (est/gold)~(budget/gold) 0.40
   joint fit (log10): est ~ 0.51*gold [0.40, 0.62] + 0.35*budget [0.24, 0.45]  (95% CI, papers resampled)
   budget lies inside the model's estimated range: 6.1% of answers
```
