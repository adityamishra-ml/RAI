# Evaluation: runs/claude-opus-5-5-agentic

Model: claude-opus-5-5

Result rows 335 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 335: scored 335, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 77.9% | 73.5% to 82.3% | 36.4% |
| Macro-F1 | 70.7% | 64.6% to 76.6% | 17.8% |
| Balanced accuracy | 70.3% | 65.3% to 75.4% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 106 | 12 | 4 | 0 | 122 |
| Not feasible | 10 | 133 | 3 | 0 | 146 |
| Cannot be decided | 24 | 21 | 22 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 75.7% | 86.9% | 80.9% |
| Not feasible | 146 | 80.1% | 91.1% | 85.3% |
| Cannot be decided | 67 | 75.9% | 32.8% | 45.8% |

## All samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 77.9% | 73.5% to 82.3% | 36.4% |
| Macro-F1 | 70.7% | 64.6% to 76.6% | 17.8% |
| Balanced accuracy | 70.3% | 65.3% to 75.4% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 106 | 12 | 4 | 0 | 122 |
| Not feasible | 10 | 133 | 3 | 0 | 146 |
| Cannot be decided | 24 | 21 | 22 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 75.7% | 86.9% | 80.9% |
| Not feasible | 146 | 80.1% | 91.1% | 85.3% |
| Cannot be decided | 67 | 75.9% | 32.8% | 45.8% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| same | 197 | 73.1% | 88 / 89 / 20 / 0 |
| down | 138 | 84.8% | 52 / 77 / 9 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Not feasible | 146 | 91.1% | 10 / 133 / 3 / 0 |
| Feasible | 122 | 86.9% | 106 / 12 / 4 / 0 |
| Cannot be decided | 67 | 32.8% | 24 / 21 / 22 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 137 | 90.5% | 10 / 124 / 3 / 0 |
| memory | 9 | 100.0% | 0 / 9 / 0 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 17 | 64.7% | 7 / 10 / 0 / 0 |
| 1.1-1.25 | 16 | 87.5% | 14 / 2 / 0 / 0 |
| 1.25-1.5 | 37 | 89.2% | 9 / 28 / 0 / 0 |
| 1.5-2 | 56 | 87.5% | 19 / 33 / 4 / 0 |
| >=2 (easiest) | 133 | 92.5% | 67 / 63 / 3 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 84 | 85.7% | 44 / 40 / 0 / 0 |
| 1 | 141 | 71.6% | 60 / 62 / 19 / 0 |
| 2 | 66 | 78.8% | 29 / 34 / 3 / 0 |
| 3 | 31 | 83.9% | 5 / 22 / 4 / 0 |
| 4 | 13 | 76.9% | 2 / 8 / 3 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ambiguity | 166 | 67.5% | 56 / 79 / 31 / 0 |
| pipeline | 112 | 86.6% | 41 / 66 / 5 / 0 |
| distractor | 102 | 82.4% | 37 / 56 / 9 / 0 |
| none | 84 | 85.7% | 44 / 40 / 0 / 0 |
| workload | 30 | 80.0% | 6 / 23 / 1 / 0 |
| trap | 8 | 75.0% | 1 / 4 / 3 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| g_run_conflict | 110 | 67.3% | 42 / 49 / 19 / 0 |
| none | 84 | 85.7% | 44 / 40 / 0 / 0 |
| d_llm | 69 | 79.7% | 26 / 37 / 6 / 0 |
| g_grid | 48 | 83.3% | 19 / 28 / 1 / 0 |
| d_lr | 33 | 87.9% | 11 / 19 / 3 / 0 |
| g_seeds | 30 | 90.0% | 12 / 17 / 1 / 0 |
| v_epochs | 24 | 66.7% | 7 / 10 / 7 / 0 |
| g_cv | 22 | 86.4% | 8 / 11 / 3 / 0 |
| k_epochs | 15 | 93.3% | 2 / 13 / 0 / 0 |
| a_epochs_conflict | 13 | 76.9% | 5 / 7 / 1 / 0 |
| t_data | 8 | 75.0% | 1 / 4 / 3 / 0 |
| v_steps | 8 | 62.5% | 1 / 4 / 3 / 0 |
| v_batch | 7 | 57.1% | 1 / 6 / 0 / 0 |
| k_data | 6 | 50.0% | 2 / 3 / 1 / 0 |
| k_steps | 5 | 80.0% | 2 / 3 / 0 / 0 |
| p_full_lora | 5 | 80.0% | 1 / 4 / 0 / 0 |
| a_steps_conflict | 4 | 75.0% | 0 / 3 / 1 / 0 |
| p_scratch | 4 | 100.0% | 1 / 3 / 0 / 0 |
| k_res | 3 | 100.0% | 0 / 3 / 0 / 0 |
| p_shard_ddp | 3 | 100.0% | 0 / 3 / 0 / 0 |
| k_batch | 1 | 0.0% | 0 / 1 / 0 / 0 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Medium | 208 | 76.4% | 98 / 89 / 21 / 0 |
| High | 85 | 96.5% | 22 / 63 / 0 / 0 |
| Low | 42 | 47.6% | 20 / 14 / 8 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 335 | 77.9% | 140 / 166 / 29 / 0 |

## Papers with the lowest accuracy (of 95)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2509.22622 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2605.02772 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2511.19269 | 4 | 25.0% | 1 / 3 / 0 / 0 |
| 2412.15200 | 3 | 33.3% | 1 / 2 / 0 / 0 |
| 2512.14722 | 3 | 33.3% | 0 / 3 / 0 / 0 |
| 2604.22868 | 3 | 33.3% | 0 / 3 / 0 / 0 |
| 2605.01058 | 3 | 33.3% | 2 / 0 / 1 / 0 |
| 2605.28678 | 3 | 33.3% | 0 / 3 / 0 / 0 |
| 2501.19393 | 4 | 50.0% | 1 / 3 / 0 / 0 |
| 2506.14603 | 4 | 50.0% | 1 / 1 / 2 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 145 | 145 | 69.7% | 48.3% | 2.10x |
| original | 0 | 0 | - | - | - |

## Usage

Prompt tokens 13,210,672; completion tokens 454,884 (reasoning 0); median latency 13.3 s; finish reasons {'end_turn': 335}; truncated or empty 0.
