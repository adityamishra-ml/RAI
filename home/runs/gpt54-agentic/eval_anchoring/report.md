# Anchoring report

- Generated: 2026-12-10 06:49:19
- Run dirs: runs/gpt54-agentic/
- Command: `plot_anchoring.py --run_dirs runs/gpt54-agentic/`
- Figure: [anchoring.pdf](anchoring.pdf)

## Output

```text
[gpt54-agentic] perturbed rows in csv=335  dropped: parse_error=190, invalid_value=10  kept=135
gpt54-agentic: n=135 papers=65  slope est~gold 0.70  |  slope (est/gold)~(budget/gold) 0.57
   joint fit (log10): est ~ 0.32*gold [0.19, 0.46] + 0.50*budget [0.38, 0.62]  (95% CI, papers resampled)
   budget lies inside the model's estimated range: 3.7% of answers
```
