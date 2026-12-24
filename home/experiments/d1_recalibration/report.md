# D1 - Recalibration of the models' own estimates

Held-out = rule fitted on a random half of the papers, scored on the other half (200 splits). In-sample = fitted and scored on all papers (upper bound). Deltas are percentage points vs the model's own verdicts on the same samples. Originals are never used for fitting.

## Verdicts (perturbed samples)

| run | n | with est. | macro-F1 as is | shift: held-out | shift: delta [95%] | rescale: held-out | rescale: delta [95%] | rescale in-sample | improved splits | F/NF bal. acc. as is | F/NF delta (rescale) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt54 | 335 | 328 | 44.4 | 46.9 | +2.5 [-0.6, +5.4] | 46.5 | +2.1 [-4.2, +5.8] | 48.8 | 84.0% | 74.9 | +3.7 |
| gpt54-agentic | 335 | 330 | 49.2 | 48.0 | -1.4 [-5.7, +0.5] | 47.3 | -2.0 [-5.6, +0.1] | 49.4 | 5.0% | 82.2 | -3.1 |
| gpt56-sol | 335 | 324 | 60.6 | 62.4 | +2.0 [-1.2, +4.7] | 62.5 | +2.1 [-2.7, +4.9] | 64.0 | 87.0% | 75.0 | +3.5 |
| gpt56-sol-agentic | 335 | 319 | 60.3 | 63.1 | +2.8 [-1.0, +6.0] | 62.7 | +2.4 [-1.2, +5.9] | 64.4 | 91.5% | 71.9 | +3.9 |
| claude-opus-5-5 | 335 | 329 | 71.4 | 70.0 | -1.4 [-3.2, +0.0] | 70.2 | -1.2 [-4.1, +0.2] | 71.0 | 8.5% | 91.4 | -2.0 |
| claude-opus-5-5-agentic | 335 | 331 | 70.7 | 69.0 | -1.7 [-4.6, -0.3] | 68.5 | -2.2 [-5.1, -0.4] | 70.3 | 0.5% | 89.0 | -3.7 |
| gpt56-sol-oracle-anchor | 335 | 329 | 64.9 | 64.1 | -0.6 [-2.3, +0.5] | 63.7 | -1.0 [-4.2, +0.5] | 65.4 | 23.0% | 92.4 | -2.0 |

## Fitted rules and original samples

| run | shift: median tau (est/T threshold) | rescale: median a | rescale: median tau | originals acc. as is | originals acc. after (rescale, held-out) |
|---|---|---|---|---|---|
| gpt54 | +0.20 (est <= 1.58xT) | 0.80 | -0.38 | 26.9 | 29.4 |
| gpt54-agentic | -0.02 (est <= 0.95xT) | 0.80 | -0.58 | 37.5 | 28.7 |
| gpt56-sol | -0.12 (est <= 0.76xT) | 1.10 | +0.06 | 32.8 | 33.7 |
| gpt56-sol-agentic | -0.10 (est <= 0.79xT) | 0.90 | -0.22 | 37.0 | 29.2 |
| claude-opus-5-5 | +0.00 (est <= 1.00xT) | 0.90 | -0.30 | -- | -- |
| claude-opus-5-5-agentic | -0.26 (est <= 0.55xT) | 0.90 | -0.36 | -- | -- |
| gpt56-sol-oracle-anchor | -0.12 (est <= 0.76xT) | 1.00 | -0.22 | 80.8 | 24.2 |

## Ranking (what no decision rule can change)

| run | AUC: est/T separates gold F from time-limited NF | Spearman(est, gold time) | Spearman(est/T, gold/T) | Spearman(est, budget T) | n with gold time |
|---|---|---|---|---|---|
| gpt54 | 0.88 | 0.82 | 0.61 | 0.87 | 144 |
| gpt54-agentic | 0.90 | 0.78 | 0.53 | 0.73 | 141 |
| gpt56-sol | 0.93 | 0.84 | 0.73 | 0.70 | 140 |
| gpt56-sol-agentic | 0.94 | 0.84 | 0.70 | 0.70 | 140 |
| claude-opus-5-5 | 0.95 | 0.84 | 0.77 | 0.67 | 143 |
| claude-opus-5-5-agentic | 0.96 | 0.86 | 0.76 | 0.66 | 145 |
| gpt56-sol-oracle-anchor | 0.97 | 0.87 | 0.80 | 0.63 | 143 |

Reading: tau > 0 means the model should accept budgets its own estimate exceeds (pessimism); a < 1 means its estimates move too much with something other than the budget-free workload. A large held-out gain = calibration problem (harness / post-hoc rule). A small gain with low AUC and low Spearman(est/T, gold/T) = the estimates themselves are wrong. 'F/NF' columns ignore the Cannot-be-decided class, which recalibration cannot fix.
