# Evaluation: runs/gpt54

Model: gpt-5.4

Result rows 414 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 414: scored 414, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 61.2% | 56.4% to 66.3% | 36.4% |
| Macro-F1 | 44.4% | 41.0% to 48.0% | 17.8% |
| Balanced accuracy | 49.9% | 46.5% to 53.5% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 70 | 52 | 0 | 0 | 122 |
| Not feasible | 11 | 135 | 0 | 0 | 146 |
| Cannot be decided | 27 | 40 | 0 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 64.8% | 57.4% | 60.9% |
| Not feasible | 146 | 59.5% | 92.5% | 72.4% |
| Cannot be decided | 67 | 0.0% | 0.0% | 0.0% |

## Original samples (n = 79)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 27.8% | 18.1% to 38.5% | 100.0% |
| Macro-F1 | 43.6% | 30.6% to 55.6% | 100.0% |
| Balanced accuracy | 27.8% | 18.1% to 38.5% | 100.0% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 22 | 57 | 0 | 0 | 79 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 79 | 100.0% | 27.8% | 43.6% |

## All samples (n = 414)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 54.8% | 49.7% to 60.1% | 48.6% |
| Macro-F1 | 39.5% | 35.6% to 43.2% | 21.8% |
| Balanced accuracy | 46.1% | 42.8% to 49.2% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 92 | 109 | 0 | 0 | 201 |
| Not feasible | 11 | 135 | 0 | 0 | 146 |
| Cannot be decided | 27 | 40 | 0 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 201 | 70.8% | 45.8% | 55.6% |
| Not feasible | 146 | 47.5% | 92.5% | 62.8% |
| Cannot be decided | 67 | 0.0% | 0.0% | 0.0% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| same | 197 | 55.8% | 70 / 127 / 0 / 0 |
| down | 138 | 68.8% | 38 / 100 / 0 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Not feasible | 146 | 92.5% | 11 / 135 / 0 / 0 |
| Feasible | 122 | 57.4% | 70 / 52 / 0 / 0 |
| Cannot be decided | 67 | 0.0% | 27 / 40 / 0 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 137 | 92.7% | 10 / 127 / 0 / 0 |
| memory | 9 | 88.9% | 1 / 8 / 0 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 17 | 82.4% | 4 / 13 / 0 / 0 |
| 1.1-1.25 | 16 | 50.0% | 8 / 8 / 0 / 0 |
| 1.25-1.5 | 37 | 86.5% | 4 / 33 / 0 / 0 |
| 1.5-2 | 56 | 73.2% | 14 / 42 / 0 / 0 |
| >=2 (easiest) | 133 | 76.7% | 50 / 83 / 0 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 84 | 65.5% | 32 / 52 / 0 / 0 |
| 1 | 141 | 56.7% | 47 / 94 / 0 / 0 |
| 2 | 66 | 59.1% | 19 / 47 / 0 / 0 |
| 3 | 31 | 74.2% | 7 / 24 / 0 / 0 |
| 4 | 13 | 61.5% | 3 / 10 / 0 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ambiguity | 166 | 50.0% | 50 / 116 / 0 / 0 |
| pipeline | 112 | 72.3% | 29 / 83 / 0 / 0 |
| distractor | 102 | 65.7% | 32 / 70 / 0 / 0 |
| none | 84 | 65.5% | 32 / 52 / 0 / 0 |
| workload | 30 | 80.0% | 6 / 24 / 0 / 0 |
| trap | 8 | 50.0% | 1 / 7 / 0 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| g_run_conflict | 110 | 50.0% | 40 / 70 / 0 / 0 |
| none | 84 | 65.5% | 32 / 52 / 0 / 0 |
| d_llm | 69 | 62.3% | 22 / 47 / 0 / 0 |
| g_grid | 48 | 72.9% | 14 / 34 / 0 / 0 |
| d_lr | 33 | 72.7% | 10 / 23 / 0 / 0 |
| g_seeds | 30 | 83.3% | 7 / 23 / 0 / 0 |
| v_epochs | 24 | 41.7% | 4 / 20 / 0 / 0 |
| g_cv | 22 | 63.6% | 6 / 16 / 0 / 0 |
| k_epochs | 15 | 86.7% | 3 / 12 / 0 / 0 |
| a_epochs_conflict | 13 | 61.5% | 3 / 10 / 0 / 0 |
| t_data | 8 | 50.0% | 1 / 7 / 0 / 0 |
| v_steps | 8 | 50.0% | 1 / 7 / 0 / 0 |
| v_batch | 7 | 57.1% | 2 / 5 / 0 / 0 |
| k_data | 6 | 83.3% | 2 / 4 / 0 / 0 |
| k_steps | 5 | 60.0% | 1 / 4 / 0 / 0 |
| p_full_lora | 5 | 20.0% | 2 / 3 / 0 / 0 |
| a_steps_conflict | 4 | 50.0% | 0 / 4 / 0 / 0 |
| p_scratch | 4 | 75.0% | 0 / 4 / 0 / 0 |
| k_res | 3 | 100.0% | 0 / 3 / 0 / 0 |
| p_shard_ddp | 3 | 100.0% | 0 / 3 / 0 / 0 |
| k_batch | 1 | 0.0% | 0 / 1 / 0 / 0 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Medium | 404 | 54.0% | 130 / 274 / 0 / 0 |
| High | 10 | 90.0% | 0 / 10 / 0 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 414 | 54.8% | 130 / 284 / 0 / 0 |

## Papers with the lowest accuracy (of 96)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2502.18449 | 5 | 0.0% | 0 / 5 / 0 / 0 |
| 2412.15200 | 3 | 0.0% | 3 / 0 / 0 / 0 |
| 2605.02772 | 3 | 0.0% | 0 / 3 / 0 / 0 |
| 2503.14505 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2505.23884 | 6 | 16.7% | 1 / 5 / 0 / 0 |
| 2501.19393 | 5 | 20.0% | 1 / 4 / 0 / 0 |
| 2506.14603 | 5 | 20.0% | 0 / 5 / 0 / 0 |
| 2510.05684 | 5 | 20.0% | 1 / 4 / 0 / 0 |
| 2603.22570 | 5 | 20.0% | 0 / 5 / 0 / 0 |
| 2506.19852 | 9 | 22.2% | 0 / 9 / 0 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 145 | 144 | 51.4% | 29.9% | 2.80x |
| original | 79 | 79 | 15.2% | 40.5% | 2.13x |

## Usage

Prompt tokens 8,947,293; completion tokens 154,912 (reasoning 0); median latency 6.9 s; finish reasons {'stop': 414}; truncated or empty 0.
