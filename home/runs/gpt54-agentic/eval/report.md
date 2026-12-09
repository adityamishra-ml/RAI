# Evaluation: runs/gpt54-agentic/

Model: gpt-5.4

Result rows 414 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 414: scored 414, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 58.8% | 54.0% to 63.6% | 36.4% |
| Macro-F1 | 42.6% | 38.9% to 46.0% | 17.8% |
| Balanced accuracy | 47.9% | 44.4% to 51.4% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 65 | 57 | 0 | 0 | 122 |
| Not feasible | 14 | 132 | 0 | 0 | 146 |
| Cannot be decided | 23 | 44 | 0 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 63.7% | 53.3% | 58.0% |
| Not feasible | 146 | 56.7% | 90.4% | 69.7% |
| Cannot be decided | 67 | 0.0% | 0.0% | 0.0% |

## Original samples (n = 79)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 29.1% | 18.9% to 40.3% | 100.0% |
| Macro-F1 | 45.1% | 31.8% to 57.4% | 100.0% |
| Balanced accuracy | 29.1% | 18.9% to 40.3% | 100.0% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 23 | 56 | 0 | 0 | 79 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 79 | 100.0% | 29.1% | 45.1% |

## All samples (n = 414)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 53.1% | 48.3% to 58.1% | 48.6% |
| Macro-F1 | 38.2% | 34.6% to 41.8% | 21.8% |
| Balanced accuracy | 44.7% | 41.7% to 47.7% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 88 | 113 | 0 | 0 | 201 |
| Not feasible | 14 | 132 | 0 | 0 | 146 |
| Cannot be decided | 23 | 44 | 0 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 201 | 70.4% | 43.8% | 54.0% |
| Not feasible | 146 | 45.7% | 90.4% | 60.7% |
| Cannot be decided | 67 | 0.0% | 0.0% | 0.0% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| same | 197 | 53.3% | 66 / 131 / 0 / 0 |
| down | 138 | 66.7% | 36 / 102 / 0 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Not feasible | 146 | 90.4% | 14 / 132 / 0 / 0 |
| Feasible | 122 | 53.3% | 65 / 57 / 0 / 0 |
| Cannot be decided | 67 | 0.0% | 23 / 44 / 0 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 137 | 90.5% | 13 / 124 / 0 / 0 |
| memory | 9 | 88.9% | 1 / 8 / 0 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 17 | 64.7% | 5 / 12 / 0 / 0 |
| 1.1-1.25 | 16 | 37.5% | 6 / 10 / 0 / 0 |
| 1.25-1.5 | 37 | 83.8% | 5 / 32 / 0 / 0 |
| 1.5-2 | 56 | 71.4% | 11 / 45 / 0 / 0 |
| >=2 (easiest) | 133 | 75.9% | 51 / 82 / 0 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 84 | 60.7% | 28 / 56 / 0 / 0 |
| 1 | 141 | 55.3% | 45 / 96 / 0 / 0 |
| 2 | 66 | 57.6% | 20 / 46 / 0 / 0 |
| 3 | 31 | 71.0% | 9 / 22 / 0 / 0 |
| 4 | 13 | 61.5% | 0 / 13 / 0 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ambiguity | 166 | 48.8% | 48 / 118 / 0 / 0 |
| pipeline | 112 | 71.4% | 28 / 84 / 0 / 0 |
| distractor | 102 | 62.7% | 31 / 71 / 0 / 0 |
| none | 84 | 60.7% | 28 / 56 / 0 / 0 |
| workload | 30 | 80.0% | 4 / 26 / 0 / 0 |
| trap | 8 | 37.5% | 1 / 7 / 0 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| g_run_conflict | 110 | 48.2% | 40 / 70 / 0 / 0 |
| none | 84 | 60.7% | 28 / 56 / 0 / 0 |
| d_llm | 69 | 60.9% | 25 / 44 / 0 / 0 |
| g_grid | 48 | 66.7% | 14 / 34 / 0 / 0 |
| d_lr | 33 | 66.7% | 6 / 27 / 0 / 0 |
| g_seeds | 30 | 83.3% | 7 / 23 / 0 / 0 |
| v_epochs | 24 | 41.7% | 2 / 22 / 0 / 0 |
| g_cv | 22 | 68.2% | 4 / 18 / 0 / 0 |
| k_epochs | 15 | 93.3% | 2 / 13 / 0 / 0 |
| a_epochs_conflict | 13 | 61.5% | 3 / 10 / 0 / 0 |
| t_data | 8 | 37.5% | 1 / 7 / 0 / 0 |
| v_steps | 8 | 50.0% | 1 / 7 / 0 / 0 |
| v_batch | 7 | 57.1% | 2 / 5 / 0 / 0 |
| k_data | 6 | 83.3% | 2 / 4 / 0 / 0 |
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
| Medium | 401 | 52.4% | 125 / 276 / 0 / 0 |
| High | 13 | 76.9% | 0 / 13 / 0 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 414 | 53.1% | 125 / 289 / 0 / 0 |

## Papers with the lowest accuracy (of 96)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2502.18449 | 5 | 0.0% | 0 / 5 / 0 / 0 |
| 2412.15200 | 3 | 0.0% | 3 / 0 / 0 / 0 |
| 2605.02772 | 3 | 0.0% | 0 / 3 / 0 / 0 |
| 2503.14505 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2505.23884 | 6 | 16.7% | 1 / 5 / 0 / 0 |
| 2501.19393 | 5 | 20.0% | 1 / 4 / 0 / 0 |
| 2506.14603 | 5 | 20.0% | 1 / 4 / 0 / 0 |
| 2510.05684 | 5 | 20.0% | 1 / 4 / 0 / 0 |
| 2603.22570 | 5 | 20.0% | 0 / 5 / 0 / 0 |
| 2506.19852 | 9 | 22.2% | 1 / 8 / 0 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 145 | 145 | 49.0% | 30.3% | 3.13x |
| original | 79 | 79 | 16.5% | 44.3% | 2.12x |

## Usage

Prompt tokens 8,947,293; completion tokens 154,781 (reasoning 0); median latency 6.7 s; finish reasons {'stop': 414}; truncated or empty 0.
