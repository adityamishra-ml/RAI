# Evaluation: runs/gpt54-agentic/

Model: gpt-5.4

Result rows 414 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 414: scored 414, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 61.8% | 56.9% to 66.8% | 36.4% |
| Macro-F1 | 45.4% | 41.8% to 48.6% | 17.8% |
| Balanced accuracy | 50.7% | 47.2% to 54.1% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 76 | 46 | 0 | 0 | 122 |
| Not feasible | 13 | 131 | 2 | 0 | 146 |
| Cannot be decided | 26 | 41 | 0 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 66.1% | 62.3% | 64.1% |
| Not feasible | 146 | 60.1% | 89.7% | 72.0% |
| Cannot be decided | 67 | 0.0% | 0.0% | 0.0% |

## Original samples (n = 79)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 30.4% | 20.3% to 41.2% | 100.0% |
| Macro-F1 | 46.6% | 33.7% to 58.3% | 100.0% |
| Balanced accuracy | 30.4% | 20.3% to 41.2% | 100.0% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 24 | 54 | 1 | 0 | 79 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 79 | 100.0% | 30.4% | 46.6% |

## All samples (n = 414)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 55.8% | 50.9% to 60.7% | 48.6% |
| Macro-F1 | 40.5% | 36.9% to 43.7% | 21.8% |
| Balanced accuracy | 46.5% | 43.7% to 49.3% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 100 | 100 | 1 | 0 | 201 |
| Not feasible | 13 | 131 | 2 | 0 | 146 |
| Cannot be decided | 26 | 41 | 0 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 201 | 71.9% | 49.8% | 58.8% |
| Not feasible | 146 | 48.2% | 89.7% | 62.7% |
| Cannot be decided | 67 | 0.0% | 0.0% | 0.0% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| same | 197 | 54.8% | 72 / 124 / 1 / 0 |
| down | 138 | 71.7% | 43 / 94 / 1 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Not feasible | 146 | 89.7% | 13 / 131 / 2 / 0 |
| Feasible | 122 | 62.3% | 76 / 46 / 0 / 0 |
| Cannot be decided | 67 | 0.0% | 26 / 41 / 0 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 137 | 89.8% | 12 / 123 / 2 / 0 |
| memory | 9 | 88.9% | 1 / 8 / 0 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 17 | 76.5% | 4 / 12 / 1 / 0 |
| 1.1-1.25 | 16 | 62.5% | 10 / 6 / 0 / 0 |
| 1.25-1.5 | 37 | 75.7% | 3 / 33 / 1 / 0 |
| 1.5-2 | 56 | 75.0% | 17 / 39 / 0 / 0 |
| >=2 (easiest) | 133 | 79.7% | 54 / 79 / 0 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 84 | 66.7% | 32 / 52 / 0 / 0 |
| 1 | 141 | 56.7% | 54 / 86 / 1 / 0 |
| 2 | 66 | 63.6% | 20 / 45 / 1 / 0 |
| 3 | 31 | 64.5% | 7 / 24 / 0 / 0 |
| 4 | 13 | 69.2% | 2 / 11 / 0 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ambiguity | 166 | 48.2% | 52 / 114 / 0 / 0 |
| pipeline | 112 | 76.8% | 34 / 76 / 2 / 0 |
| distractor | 102 | 64.7% | 30 / 71 / 1 / 0 |
| none | 84 | 66.7% | 32 / 52 / 0 / 0 |
| workload | 30 | 80.0% | 6 / 24 / 0 / 0 |
| trap | 8 | 50.0% | 1 / 7 / 0 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| g_run_conflict | 110 | 50.0% | 43 / 67 / 0 / 0 |
| none | 84 | 66.7% | 32 / 52 / 0 / 0 |
| d_llm | 69 | 58.0% | 20 / 48 / 1 / 0 |
| g_grid | 48 | 75.0% | 14 / 32 / 2 / 0 |
| d_lr | 33 | 78.8% | 10 / 23 / 0 / 0 |
| g_seeds | 30 | 90.0% | 9 / 21 / 0 / 0 |
| v_epochs | 24 | 37.5% | 3 / 21 / 0 / 0 |
| g_cv | 22 | 72.7% | 8 / 14 / 0 / 0 |
| k_epochs | 15 | 86.7% | 3 / 12 / 0 / 0 |
| a_epochs_conflict | 13 | 46.2% | 4 / 9 / 0 / 0 |
| t_data | 8 | 50.0% | 1 / 7 / 0 / 0 |
| v_steps | 8 | 50.0% | 1 / 7 / 0 / 0 |
| v_batch | 7 | 57.1% | 1 / 6 / 0 / 0 |
| k_data | 6 | 66.7% | 1 / 5 / 0 / 0 |
| k_steps | 5 | 80.0% | 2 / 3 / 0 / 0 |
| p_full_lora | 5 | 20.0% | 3 / 2 / 0 / 0 |
| a_steps_conflict | 4 | 50.0% | 0 / 4 / 0 / 0 |
| p_scratch | 4 | 75.0% | 0 / 4 / 0 / 0 |
| k_res | 3 | 100.0% | 0 / 3 / 0 / 0 |
| p_shard_ddp | 3 | 100.0% | 0 / 3 / 0 / 0 |
| k_batch | 1 | 0.0% | 0 / 1 / 0 / 0 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Medium | 393 | 53.9% | 137 / 254 / 2 / 0 |
| High | 20 | 95.0% | 2 / 18 / 0 / 0 |
| Low | 1 | 0.0% | 0 / 0 / 1 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 414 | 55.8% | 139 / 272 / 3 / 0 |

## Papers with the lowest accuracy (of 96)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2412.15200 | 3 | 0.0% | 3 / 0 / 0 / 0 |
| 2511.21740 | 3 | 0.0% | 0 / 3 / 0 / 0 |
| 2601.21363 | 3 | 0.0% | 0 / 3 / 0 / 0 |
| 2605.02772 | 3 | 0.0% | 0 / 3 / 0 / 0 |
| 2503.14505 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2609.36056 | 1 | 0.0% | 0 / 1 / 0 / 0 |
| 2501.19393 | 5 | 20.0% | 2 / 3 / 0 / 0 |
| 2502.18449 | 5 | 20.0% | 1 / 4 / 0 / 0 |
| 2506.14603 | 5 | 20.0% | 1 / 4 / 0 / 0 |
| 2510.05684 | 5 | 20.0% | 1 / 4 / 0 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 145 | 145 | 54.5% | 39.3% | 2.74x |
| original | 79 | 79 | 6.3% | 32.9% | 2.31x |

## Usage

Prompt tokens 9,169,197; completion tokens 249,895 (reasoning 0); median latency 11.4 s; finish reasons {'stop': 414}; truncated or empty 0.
