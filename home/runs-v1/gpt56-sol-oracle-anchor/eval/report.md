# Evaluation: /home/aditya.m11/tcs/p1_rai/home/runs/gpt56-sol-oracle-anchor/

Model: gpt-5.6-sol

Result rows 335 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 335: scored 335, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 77.9% | 74.1% to 82.1% | 36.4% |
| Macro-F1 | 63.8% | 58.7% to 69.4% | 17.8% |
| Balanced accuracy | 67.2% | 64.4% to 70.8% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 121 | 1 | 0 | 0 | 122 |
| Not feasible | 11 | 132 | 3 | 0 | 146 |
| Cannot be decided | 41 | 18 | 8 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 69.9% | 99.2% | 82.0% |
| Not feasible | 146 | 87.4% | 90.4% | 88.9% |
| Cannot be decided | 67 | 72.7% | 11.9% | 20.5% |

## All samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 77.9% | 74.1% to 82.1% | 36.4% |
| Macro-F1 | 63.8% | 58.7% to 69.4% | 17.8% |
| Balanced accuracy | 67.2% | 64.4% to 70.8% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 121 | 1 | 0 | 0 | 122 |
| Not feasible | 11 | 132 | 3 | 0 | 146 |
| Cannot be decided | 41 | 18 | 8 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 69.9% | 99.2% | 82.0% |
| Not feasible | 146 | 87.4% | 90.4% | 88.9% |
| Cannot be decided | 67 | 72.7% | 11.9% | 20.5% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| same | 197 | 73.6% | 114 / 74 / 9 / 0 |
| down | 138 | 84.1% | 59 / 77 / 2 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Not feasible | 146 | 90.4% | 11 / 132 / 3 / 0 |
| Feasible | 122 | 99.2% | 121 / 1 / 0 / 0 |
| Cannot be decided | 67 | 11.9% | 41 / 18 / 8 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 137 | 89.8% | 11 / 123 / 3 / 0 |
| memory | 9 | 100.0% | 0 / 9 / 0 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 17 | 70.6% | 7 / 9 / 1 / 0 |
| 1.1-1.25 | 16 | 100.0% | 16 / 0 / 0 / 0 |
| 1.25-1.5 | 37 | 97.3% | 9 / 27 / 1 / 0 |
| 1.5-2 | 56 | 94.6% | 22 / 34 / 0 / 0 |
| >=2 (easiest) | 133 | 95.5% | 78 / 54 / 1 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 84 | 96.4% | 48 / 36 / 0 / 0 |
| 1 | 141 | 67.4% | 76 / 61 / 4 / 0 |
| 2 | 66 | 77.3% | 35 / 29 / 2 / 0 |
| 3 | 31 | 80.6% | 9 / 18 / 4 / 0 |
| 4 | 13 | 69.2% | 5 / 7 / 1 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ambiguity | 166 | 65.7% | 83 / 71 / 12 / 0 |
| pipeline | 112 | 80.4% | 50 / 57 / 5 / 0 |
| distractor | 102 | 78.4% | 43 / 53 / 6 / 0 |
| none | 84 | 96.4% | 48 / 36 / 0 / 0 |
| workload | 30 | 80.0% | 13 / 17 / 0 / 0 |
| trap | 8 | 62.5% | 4 / 3 / 1 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| g_run_conflict | 110 | 64.5% | 61 / 42 / 7 / 0 |
| none | 84 | 96.4% | 48 / 36 / 0 / 0 |
| d_llm | 69 | 73.9% | 30 / 34 / 5 / 0 |
| g_grid | 48 | 81.2% | 20 / 26 / 2 / 0 |
| d_lr | 33 | 87.9% | 13 / 19 / 1 / 0 |
| g_seeds | 30 | 90.0% | 11 / 17 / 2 / 0 |
| v_epochs | 24 | 62.5% | 9 / 13 / 2 / 0 |
| g_cv | 22 | 63.6% | 15 / 6 / 1 / 0 |
| k_epochs | 15 | 86.7% | 3 / 12 / 0 / 0 |
| a_epochs_conflict | 13 | 76.9% | 6 / 6 / 1 / 0 |
| t_data | 8 | 62.5% | 4 / 3 / 1 / 0 |
| v_steps | 8 | 75.0% | 3 / 5 / 0 / 0 |
| v_batch | 7 | 57.1% | 3 / 4 / 0 / 0 |
| k_data | 6 | 83.3% | 4 / 2 / 0 / 0 |
| k_steps | 5 | 60.0% | 4 / 1 / 0 / 0 |
| p_full_lora | 5 | 80.0% | 2 / 3 / 0 / 0 |
| a_steps_conflict | 4 | 75.0% | 1 / 1 / 2 / 0 |
| p_scratch | 4 | 75.0% | 2 / 2 / 0 / 0 |
| k_res | 3 | 66.7% | 1 / 2 / 0 / 0 |
| p_shard_ddp | 3 | 100.0% | 0 / 3 / 0 / 0 |
| k_batch | 1 | 100.0% | 1 / 0 / 0 / 0 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| High | 280 | 82.5% | 130 / 143 / 7 / 0 |
| Medium | 55 | 54.5% | 43 / 8 / 4 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 335 | 77.9% | 173 / 151 / 11 / 0 |

## Papers with the lowest accuracy (of 95)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2505.10271 | 3 | 33.3% | 3 / 0 / 0 / 0 |
| 2604.04931 | 3 | 33.3% | 3 / 0 / 0 / 0 |
| 2501.19393 | 4 | 50.0% | 2 / 2 / 0 / 0 |
| 2502.18449 | 4 | 50.0% | 4 / 0 / 0 / 0 |
| 2506.14603 | 4 | 50.0% | 2 / 2 / 0 / 0 |
| 2509.07295 | 4 | 50.0% | 2 / 2 / 0 / 0 |
| 2509.12129 | 4 | 50.0% | 2 / 2 / 0 / 0 |
| 2510.05684 | 4 | 50.0% | 2 / 2 / 0 / 0 |
| 2511.19269 | 4 | 50.0% | 2 / 2 / 0 / 0 |
| 2601.19336 | 4 | 50.0% | 4 / 0 / 0 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 145 | 143 | 73.4% | 53.8% | 1.80x |
| original | 0 | 0 | - | - | - |

## Usage

Prompt tokens 7,216,499; completion tokens 290,684 (reasoning 205,050); median latency 10.9 s; finish reasons {'stop': 335}; truncated or empty 0.
