# Evaluation: runs/claude-opus-5-5

Model: claude-opus-5-5

Result rows 335 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 335: scored 335, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 79.4% | 75.1% to 83.8% | 36.4% |
| Macro-F1 | 71.4% | 65.6% to 77.0% | 17.8% |
| Balanced accuracy | 71.4% | 66.6% to 76.1% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 111 | 8 | 3 | 0 | 122 |
| Not feasible | 7 | 134 | 5 | 0 | 146 |
| Cannot be decided | 24 | 22 | 21 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 78.2% | 91.0% | 84.1% |
| Not feasible | 146 | 81.7% | 91.8% | 86.5% |
| Cannot be decided | 67 | 72.4% | 31.3% | 43.8% |

## All samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 79.4% | 75.1% to 83.8% | 36.4% |
| Macro-F1 | 71.4% | 65.6% to 77.0% | 17.8% |
| Balanced accuracy | 71.4% | 66.6% to 76.1% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 111 | 8 | 3 | 0 | 122 |
| Not feasible | 7 | 134 | 5 | 0 | 146 |
| Cannot be decided | 24 | 22 | 21 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 78.2% | 91.0% | 84.1% |
| Not feasible | 146 | 81.7% | 91.8% | 86.5% |
| Cannot be decided | 67 | 72.4% | 31.3% | 43.8% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| same | 197 | 75.1% | 92 / 84 / 21 / 0 |
| down | 138 | 85.5% | 50 / 80 / 8 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Not feasible | 146 | 91.8% | 7 / 134 / 5 / 0 |
| Feasible | 122 | 91.0% | 111 / 8 / 3 / 0 |
| Cannot be decided | 67 | 31.3% | 24 / 22 / 21 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 137 | 91.2% | 7 / 125 / 5 / 0 |
| memory | 9 | 100.0% | 0 / 9 / 0 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 17 | 64.7% | 7 / 10 / 0 / 0 |
| 1.1-1.25 | 16 | 93.8% | 15 / 1 / 0 / 0 |
| 1.25-1.5 | 37 | 83.8% | 9 / 26 / 2 / 0 |
| 1.5-2 | 56 | 91.1% | 17 / 35 / 4 / 0 |
| >=2 (easiest) | 133 | 96.2% | 70 / 61 / 2 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 84 | 89.3% | 47 / 37 / 0 / 0 |
| 1 | 141 | 70.9% | 64 / 58 / 19 / 0 |
| 2 | 66 | 80.3% | 23 / 39 / 4 / 0 |
| 3 | 31 | 87.1% | 7 / 21 / 3 / 0 |
| 4 | 13 | 84.6% | 1 / 9 / 3 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ambiguity | 166 | 69.9% | 56 / 80 / 30 / 0 |
| pipeline | 112 | 89.3% | 36 / 71 / 5 / 0 |
| distractor | 102 | 82.4% | 36 / 57 / 9 / 0 |
| none | 84 | 89.3% | 47 / 37 / 0 / 0 |
| workload | 30 | 83.3% | 6 / 23 / 1 / 0 |
| trap | 8 | 75.0% | 1 / 4 / 3 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| g_run_conflict | 110 | 68.2% | 44 / 48 / 18 / 0 |
| none | 84 | 89.3% | 47 / 37 / 0 / 0 |
| d_llm | 69 | 76.8% | 27 / 37 / 5 / 0 |
| g_grid | 48 | 85.4% | 16 / 31 / 1 / 0 |
| d_lr | 33 | 93.9% | 9 / 20 / 4 / 0 |
| g_seeds | 30 | 93.3% | 11 / 18 / 1 / 0 |
| v_epochs | 24 | 66.7% | 6 / 11 / 7 / 0 |
| g_cv | 22 | 90.9% | 7 / 12 / 3 / 0 |
| k_epochs | 15 | 93.3% | 3 / 12 / 0 / 0 |
| a_epochs_conflict | 13 | 84.6% | 4 / 8 / 1 / 0 |
| t_data | 8 | 75.0% | 1 / 4 / 3 / 0 |
| v_steps | 8 | 75.0% | 2 / 4 / 2 / 0 |
| v_batch | 7 | 71.4% | 0 / 6 / 1 / 0 |
| k_data | 6 | 66.7% | 1 / 4 / 1 / 0 |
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
| Medium | 215 | 77.2% | 109 / 84 / 22 / 0 |
| High | 85 | 94.1% | 19 / 66 / 0 / 0 |
| Low | 35 | 57.1% | 14 / 14 / 7 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 335 | 79.4% | 142 / 164 / 29 / 0 |

## Papers with the lowest accuracy (of 95)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2605.02772 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2510.03308 | 3 | 33.3% | 2 / 0 / 1 / 0 |
| 2512.14722 | 3 | 33.3% | 0 / 3 / 0 / 0 |
| 2604.22868 | 3 | 33.3% | 0 / 3 / 0 / 0 |
| 2605.01058 | 3 | 33.3% | 2 / 0 / 1 / 0 |
| 2605.28678 | 3 | 33.3% | 0 / 3 / 0 / 0 |
| 2505.03005 | 5 | 40.0% | 1 / 4 / 0 / 0 |
| 2501.19393 | 4 | 50.0% | 1 / 3 / 0 / 0 |
| 2506.14603 | 4 | 50.0% | 1 / 1 / 2 / 0 |
| 2508.00518 | 4 | 50.0% | 3 / 0 / 1 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 145 | 143 | 67.1% | 49.0% | 2.09x |
| original | 0 | 0 | - | - | - |

## Usage

Prompt tokens 10,859,977; completion tokens 467,739 (reasoning 0); median latency 13.1 s; finish reasons {'end_turn': 335}; truncated or empty 0.
