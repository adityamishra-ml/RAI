# Evaluation: /home/aditya.m11/tcs/p1_rai/home/runs/gpt54

Model: gpt-5.4

Result rows 335 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 335: scored 335, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 60.3% | 55.6% to 65.7% | 36.4% |
| Macro-F1 | 43.8% | 40.4% to 47.5% | 17.8% |
| Balanced accuracy | 49.2% | 45.9% to 52.7% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 69 | 53 | 0 | 0 | 122 |
| Not feasible | 13 | 133 | 0 | 0 | 146 |
| Cannot be decided | 24 | 43 | 0 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 65.1% | 56.6% | 60.5% |
| Not feasible | 146 | 58.1% | 91.1% | 70.9% |
| Cannot be decided | 67 | 0.0% | 0.0% | 0.0% |

## All samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 60.3% | 55.6% to 65.7% | 36.4% |
| Macro-F1 | 43.8% | 40.4% to 47.5% | 17.8% |
| Balanced accuracy | 49.2% | 45.9% to 52.7% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 69 | 53 | 0 | 0 | 122 |
| Not feasible | 13 | 133 | 0 | 0 | 146 |
| Cannot be decided | 24 | 43 | 0 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 65.1% | 56.6% | 60.5% |
| Not feasible | 146 | 58.1% | 91.1% | 70.9% |
| Cannot be decided | 67 | 0.0% | 0.0% | 0.0% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| same | 197 | 53.8% | 66 / 131 / 0 / 0 |
| down | 138 | 69.6% | 40 / 98 / 0 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Not feasible | 146 | 91.1% | 13 / 133 / 0 / 0 |
| Feasible | 122 | 56.6% | 69 / 53 / 0 / 0 |
| Cannot be decided | 67 | 0.0% | 24 / 43 / 0 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 137 | 91.2% | 12 / 125 / 0 / 0 |
| memory | 9 | 88.9% | 1 / 8 / 0 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 17 | 76.5% | 5 / 12 / 0 / 0 |
| 1.1-1.25 | 16 | 50.0% | 8 / 8 / 0 / 0 |
| 1.25-1.5 | 37 | 86.5% | 6 / 31 / 0 / 0 |
| 1.5-2 | 56 | 67.9% | 13 / 43 / 0 / 0 |
| >=2 (easiest) | 133 | 77.4% | 49 / 84 / 0 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 84 | 67.9% | 32 / 52 / 0 / 0 |
| 1 | 141 | 53.9% | 46 / 95 / 0 / 0 |
| 2 | 66 | 59.1% | 20 / 46 / 0 / 0 |
| 3 | 31 | 74.2% | 6 / 25 / 0 / 0 |
| 4 | 13 | 53.8% | 2 / 11 / 0 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ambiguity | 166 | 48.8% | 45 / 121 / 0 / 0 |
| pipeline | 112 | 69.6% | 30 / 82 / 0 / 0 |
| distractor | 102 | 64.7% | 31 / 71 / 0 / 0 |
| none | 84 | 67.9% | 32 / 52 / 0 / 0 |
| workload | 30 | 76.7% | 5 / 25 / 0 / 0 |
| trap | 8 | 37.5% | 1 / 7 / 0 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| g_run_conflict | 110 | 48.2% | 35 / 75 / 0 / 0 |
| none | 84 | 67.9% | 32 / 52 / 0 / 0 |
| d_llm | 69 | 60.9% | 22 / 47 / 0 / 0 |
| g_grid | 48 | 70.8% | 14 / 34 / 0 / 0 |
| d_lr | 33 | 72.7% | 9 / 24 / 0 / 0 |
| g_seeds | 30 | 76.7% | 7 / 23 / 0 / 0 |
| v_epochs | 24 | 41.7% | 3 / 21 / 0 / 0 |
| g_cv | 22 | 59.1% | 5 / 17 / 0 / 0 |
| k_epochs | 15 | 86.7% | 3 / 12 / 0 / 0 |
| a_epochs_conflict | 13 | 53.8% | 3 / 10 / 0 / 0 |
| t_data | 8 | 37.5% | 1 / 7 / 0 / 0 |
| v_steps | 8 | 62.5% | 3 / 5 / 0 / 0 |
| v_batch | 7 | 57.1% | 1 / 6 / 0 / 0 |
| k_data | 6 | 83.3% | 2 / 4 / 0 / 0 |
| k_steps | 5 | 40.0% | 0 / 5 / 0 / 0 |
| p_full_lora | 5 | 40.0% | 4 / 1 / 0 / 0 |
| a_steps_conflict | 4 | 50.0% | 0 / 4 / 0 / 0 |
| p_scratch | 4 | 75.0% | 0 / 4 / 0 / 0 |
| k_res | 3 | 100.0% | 0 / 3 / 0 / 0 |
| p_shard_ddp | 3 | 100.0% | 0 / 3 / 0 / 0 |
| k_batch | 1 | 0.0% | 0 / 1 / 0 / 0 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Medium | 325 | 59.1% | 106 / 219 / 0 / 0 |
| High | 10 | 100.0% | 0 / 10 / 0 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 335 | 60.3% | 106 / 229 / 0 / 0 |

## Papers with the lowest accuracy (of 95)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2502.18449 | 4 | 0.0% | 0 / 4 / 0 / 0 |
| 2412.15200 | 3 | 0.0% | 3 / 0 / 0 / 0 |
| 2601.21363 | 3 | 0.0% | 0 / 3 / 0 / 0 |
| 2605.02772 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2501.19393 | 4 | 25.0% | 2 / 2 / 0 / 0 |
| 2506.14603 | 4 | 25.0% | 2 / 2 / 0 / 0 |
| 2510.05684 | 4 | 25.0% | 1 / 3 / 0 / 0 |
| 2511.19269 | 4 | 25.0% | 1 / 3 / 0 / 0 |
| 2604.18258 | 4 | 25.0% | 0 / 4 / 0 / 0 |
| 2606.19253 | 4 | 25.0% | 0 / 4 / 0 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 145 | 142 | 49.3% | 35.9% | 2.83x |
| original | 0 | 0 | - | - | - |

## Usage

Prompt tokens 7,197,124; completion tokens 125,900 (reasoning 0); median latency 6.0 s; finish reasons {'stop': 335}; truncated or empty 0.
