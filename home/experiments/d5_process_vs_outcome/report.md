# D5 - Is a correct verdict a reliable signal of correct reasoning?

Sound = time within 2x of gold AND run count matches AND memory claim right (where scorable). Statistics use samples whose time factor is scorable. 'Lucky' = correct verdict with unsound reasoning: what a verdict-only reward would reinforce.

## Overall (perturbed + original samples)

| run | scored n | acc. | P(sound given correct) [95%] | lucky share of correct | P(correct given unsound) | P(sound given wrong) | phi(correct, sound) |
|---|---|---|---|---|---|---|---|
| gpt54 | 223 | 54.8 | 25.2 [18.4, 31.9] | 74.8 | 53.7 | 14.6 | 0.13 |
| gpt54-agentic | 218 | 60.9 | 25.7 [18.7, 32.1] | 74.3 | 62.7 | 20.5 | 0.06 |
| gpt56-sol | 218 | 60.6 | 36.2 [28.3, 43.8] | 63.8 | 59.6 | 20.8 | 0.16 |
| gpt56-sol-agentic | 215 | 59.9 | 39.9 [32.0, 47.6] | 60.1 | 57.6 | 20.8 | 0.19 |
| claude-opus-5-5 | 143 | 79.4 | 37.6 [28.8, 46.4] | 62.4 | 91.2 | 20.0 | 0.09 |
| claude-opus-5-5-agentic | 145 | 77.9 | 35.9 [27.4, 43.8] | 64.1 | 86.6 | 7.1 | 0.18 |
| gpt56-sol-oracle-anchor | 222 | 77.8 | 64.4 [56.5, 70.7] | 35.6 | 78.4 | 32.1 | 0.22 |

## P(sound given correct) by margin band (n correct in brackets)

| run | knife_edge | tight | medium | wide | memory |
|---|---|---|---|---|---|
| gpt54 | 45.5 (22) | 26.7 (15) | 22.2 (45) | 14.6 (41) | 50.0 (4) |
| gpt54-agentic | 26.7 (30) | 15.8 (19) | 23.9 (46) | 24.4 (41) | 100.0 (4) |
| gpt56-sol | 80.8 (26) | 37.5 (16) | 26.0 (50) | 21.3 (47) | 50.0 (2) |
| gpt56-sol-agentic | 86.2 (29) | 42.9 (14) | 31.9 (47) | 15.6 (45) | 66.7 (3) |
| claude-opus-5-5 | -- | 47.6 (21) | 33.3 (57) | 39.6 (53) | 0.0 (2) |
| claude-opus-5-5-agentic | -- | 47.4 (19) | 32.1 (56) | 36.5 (52) | 25.0 (4) |
| gpt56-sol-oracle-anchor | 96.9 (64) | 47.8 (23) | 38.2 (55) | 57.1 (49) | 100.0 (3) |

## Which factor fails on correct verdicts (perturbed samples)

| run | P(time ok given correct) | P(run count ok given correct) | P(memory ok given correct) | workload-perturbed: acc. | workload-perturbed: P(run count ok given correct) |
|---|---|---|---|---|---|
| gpt54 | 39.0 | 61.4 | 93.8 | 74.7 | 23.5 |
| gpt54-agentic | 40.0 | 60.4 | 94.4 | 80.2 | 15.1 |
| gpt56-sol | 39.1 | 58.4 | 91.9 | 74.7 | 16.2 |
| gpt56-sol-agentic | 41.3 | 60.4 | 94.2 | 74.7 | 19.1 |
| claude-opus-5-5 | 51.1 | 68.7 | 98.9 | 89.0 | 28.4 |
| claude-opus-5-5-agentic | 51.9 | 65.4 | 98.9 | 85.7 | 26.9 |
| gpt56-sol-oracle-anchor | 64.6 | 59.8 | 100.0 | 78.0 | 7.0 |

## Shortcut probe (gold label from instance features, no methodology; CV by paper)

n = 335 perturbed samples ({'Feasible': 122, 'Not feasible': 146, 'Cannot be decided': 67}); prior-matched random expects macro-F1 33.3.

| features | macro-F1 | balanced acc. | n features |
|---|---|---|---|
| deadline_only | 53.9 | 56.4 | 2 |
| visible_budget_only | 53.1 | 53.3 | 24 |
| budget_plus_design_features | 62.4 | 62.8 | 36 |

Reading: if P(sound given correct) is high in every band and the probe is near chance, a verdict-only (outcome) reward is safe. If it is low (especially on wide margins) or the probe is strong, add process rewards on time / run count / memory and pair-level rewards on twins.
