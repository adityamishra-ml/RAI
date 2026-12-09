# Evaluation: runs/gpt54-agentic/

Model: gpt-5.4

Result rows 335 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 335: scored 335, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 61.5% | 56.9% to 66.6% | 36.4% |
| Macro-F1 | 45.1% | 41.5% to 48.5% | 17.8% |
| Balanced accuracy | 50.4% | 46.7% to 53.9% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 74 | 48 | 0 | 0 | 122 |
| Not feasible | 14 | 132 | 0 | 0 | 146 |
| Cannot be decided | 18 | 49 | 0 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 69.8% | 60.7% | 64.9% |
| Not feasible | 146 | 57.6% | 90.4% | 70.4% |
| Cannot be decided | 67 | 0.0% | 0.0% | 0.0% |

## All samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 61.5% | 56.9% to 66.6% | 36.4% |
| Macro-F1 | 45.1% | 41.5% to 48.5% | 17.8% |
| Balanced accuracy | 50.4% | 46.7% to 53.9% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 74 | 48 | 0 | 0 | 122 |
| Not feasible | 14 | 132 | 0 | 0 | 146 |
| Cannot be decided | 18 | 49 | 0 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 69.8% | 60.7% | 64.9% |
| Not feasible | 146 | 57.6% | 90.4% | 70.4% |
| Cannot be decided | 67 | 0.0% | 0.0% | 0.0% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| same | 197 | 55.8% | 63 / 134 / 0 / 0 |
| down | 138 | 69.6% | 43 / 95 / 0 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Not feasible | 146 | 90.4% | 14 / 132 / 0 / 0 |
| Feasible | 122 | 60.7% | 74 / 48 / 0 / 0 |
| Cannot be decided | 67 | 0.0% | 18 / 49 / 0 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 137 | 90.5% | 13 / 124 / 0 / 0 |
| memory | 9 | 88.9% | 1 / 8 / 0 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 17 | 82.4% | 4 / 13 / 0 / 0 |
| 1.1-1.25 | 16 | 50.0% | 8 / 8 / 0 / 0 |
| 1.25-1.5 | 37 | 83.8% | 5 / 32 / 0 / 0 |
| 1.5-2 | 56 | 69.6% | 12 / 44 / 0 / 0 |
| >=2 (easiest) | 133 | 79.7% | 58 / 75 / 0 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 84 | 67.9% | 32 / 52 / 0 / 0 |
| 1 | 141 | 57.4% | 46 / 95 / 0 / 0 |
| 2 | 66 | 54.5% | 21 / 45 / 0 / 0 |
| 3 | 31 | 74.2% | 6 / 25 / 0 / 0 |
| 4 | 13 | 69.2% | 1 / 12 / 0 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ambiguity | 166 | 52.4% | 46 / 120 / 0 / 0 |
| pipeline | 112 | 70.5% | 28 / 84 / 0 / 0 |
| distractor | 102 | 63.7% | 32 / 70 / 0 / 0 |
| none | 84 | 67.9% | 32 / 52 / 0 / 0 |
| workload | 30 | 76.7% | 3 / 27 / 0 / 0 |
| trap | 8 | 50.0% | 1 / 7 / 0 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| g_run_conflict | 110 | 52.7% | 37 / 73 / 0 / 0 |
| none | 84 | 67.9% | 32 / 52 / 0 / 0 |
| d_llm | 69 | 59.4% | 23 / 46 / 0 / 0 |
| g_grid | 48 | 68.8% | 14 / 34 / 0 / 0 |
| d_lr | 33 | 72.7% | 9 / 24 / 0 / 0 |
| g_seeds | 30 | 76.7% | 7 / 23 / 0 / 0 |
| v_epochs | 24 | 41.7% | 2 / 22 / 0 / 0 |
| g_cv | 22 | 68.2% | 4 / 18 / 0 / 0 |
| k_epochs | 15 | 93.3% | 2 / 13 / 0 / 0 |
| a_epochs_conflict | 13 | 53.8% | 3 / 10 / 0 / 0 |
| t_data | 8 | 50.0% | 1 / 7 / 0 / 0 |
| v_steps | 8 | 75.0% | 3 / 5 / 0 / 0 |
| v_batch | 7 | 57.1% | 1 / 6 / 0 / 0 |
| k_data | 6 | 66.7% | 1 / 5 / 0 / 0 |
| k_steps | 5 | 40.0% | 0 / 5 / 0 / 0 |
| p_full_lora | 5 | 40.0% | 3 / 2 / 0 / 0 |
| a_steps_conflict | 4 | 50.0% | 0 / 4 / 0 / 0 |
| p_scratch | 4 | 75.0% | 0 / 4 / 0 / 0 |
| k_res | 3 | 100.0% | 0 / 3 / 0 / 0 |
| p_shard_ddp | 3 | 100.0% | 0 / 3 / 0 / 0 |
| k_batch | 1 | 0.0% | 0 / 1 / 0 / 0 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Medium | 326 | 60.7% | 106 / 220 / 0 / 0 |
| High | 9 | 88.9% | 0 / 9 / 0 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 335 | 61.5% | 106 / 229 / 0 / 0 |

## Papers with the lowest accuracy (of 95)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2502.18449 | 4 | 0.0% | 0 / 4 / 0 / 0 |
| 2412.15200 | 3 | 0.0% | 3 / 0 / 0 / 0 |
| 2601.21363 | 3 | 0.0% | 0 / 3 / 0 / 0 |
| 2503.14505 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2605.02772 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2501.19393 | 4 | 25.0% | 1 / 3 / 0 / 0 |
| 2503.14295 | 4 | 25.0% | 3 / 1 / 0 / 0 |
| 2510.05684 | 4 | 25.0% | 0 / 4 / 0 / 0 |
| 2606.19253 | 4 | 25.0% | 0 / 4 / 0 / 0 |
| 2505.10271 | 3 | 33.3% | 0 / 3 / 0 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 145 | 142 | 47.9% | 31.7% | 3.04x |
| original | 0 | 0 | - | - | - |

## Usage

Prompt tokens 7,197,124; completion tokens 125,050 (reasoning 0); median latency 6.0 s; finish reasons {'stop': 335}; truncated or empty 0.
