# Evaluation: runs/gpt54-agentic/

Model: gpt-5.4

Result rows 414 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 414: scored 414, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 66.3% | 61.7% to 70.8% | 36.4% |
| Macro-F1 | 49.2% | 46.0% to 52.1% | 17.8% |
| Balanced accuracy | 54.8% | 51.3% to 58.0% | 33.3% |
| Unparsed | 0.6% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 92 | 30 | 0 | 0 | 122 |
| Not feasible | 12 | 130 | 2 | 2 | 146 |
| Cannot be decided | 32 | 35 | 0 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 67.6% | 75.4% | 71.3% |
| Not feasible | 146 | 66.7% | 89.0% | 76.2% |
| Cannot be decided | 67 | 0.0% | 0.0% | 0.0% |

## Original samples (n = 79)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 38.0% | 26.6% to 48.7% | 100.0% |
| Macro-F1 | 55.0% | 42.0% to 65.5% | 100.0% |
| Balanced accuracy | 38.0% | 26.6% to 48.7% | 100.0% |
| Unparsed | 2.5% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 30 | 47 | 0 | 2 | 79 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 79 | 100.0% | 38.0% | 55.0% |

## All samples (n = 414)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 60.9% | 56.6% to 65.2% | 48.6% |
| Macro-F1 | 44.5% | 41.5% to 47.2% | 21.8% |
| Balanced accuracy | 49.9% | 47.0% to 52.7% | 33.3% |
| Unparsed | 1.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 122 | 77 | 0 | 2 | 201 |
| Not feasible | 12 | 130 | 2 | 2 | 146 |
| Cannot be decided | 32 | 35 | 0 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 201 | 73.5% | 60.7% | 66.5% |
| Not feasible | 146 | 53.7% | 89.0% | 67.0% |
| Cannot be decided | 67 | 0.0% | 0.0% | 0.0% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| same | 197 | 60.4% | 87 / 107 / 2 / 1 |
| down | 138 | 74.6% | 49 / 88 / 0 / 1 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Not feasible | 146 | 89.0% | 12 / 130 / 2 / 2 |
| Feasible | 122 | 75.4% | 92 / 30 / 0 / 0 |
| Cannot be decided | 67 | 0.0% | 32 / 35 / 0 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 137 | 88.3% | 12 / 121 / 2 / 2 |
| memory | 9 | 100.0% | 0 / 9 / 0 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 17 | 58.8% | 5 / 11 / 1 / 0 |
| 1.1-1.25 | 16 | 75.0% | 12 / 4 / 0 / 0 |
| 1.25-1.5 | 37 | 89.2% | 6 / 30 / 0 / 1 |
| 1.5-2 | 56 | 80.4% | 15 / 40 / 1 / 0 |
| >=2 (easiest) | 133 | 85.0% | 66 / 66 / 0 / 1 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 84 | 69.0% | 32 / 51 / 1 / 0 |
| 1 | 141 | 61.0% | 63 / 76 / 0 / 2 |
| 2 | 66 | 71.2% | 29 / 36 / 1 / 0 |
| 3 | 31 | 71.0% | 7 / 24 / 0 / 0 |
| 4 | 13 | 69.2% | 5 / 8 / 0 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ambiguity | 166 | 57.2% | 65 / 100 / 0 / 1 |
| pipeline | 112 | 80.4% | 49 / 62 / 1 / 0 |
| distractor | 102 | 68.6% | 34 / 67 / 1 / 0 |
| none | 84 | 69.0% | 32 / 51 / 1 / 0 |
| workload | 30 | 73.3% | 10 / 19 / 0 / 1 |
| trap | 8 | 62.5% | 4 / 4 / 0 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| g_run_conflict | 110 | 56.4% | 51 / 58 / 0 / 1 |
| none | 84 | 69.0% | 32 / 51 / 1 / 0 |
| d_llm | 69 | 65.2% | 24 / 44 / 1 / 0 |
| g_grid | 48 | 77.1% | 22 / 25 / 1 / 0 |
| d_lr | 33 | 75.8% | 10 / 23 / 0 / 0 |
| g_seeds | 30 | 86.7% | 10 / 20 / 0 / 0 |
| v_epochs | 24 | 50.0% | 5 / 19 / 0 / 0 |
| g_cv | 22 | 77.3% | 13 / 9 / 0 / 0 |
| k_epochs | 15 | 73.3% | 4 / 10 / 0 / 1 |
| a_epochs_conflict | 13 | 76.9% | 5 / 8 / 0 / 0 |
| t_data | 8 | 62.5% | 4 / 4 / 0 / 0 |
| v_steps | 8 | 62.5% | 3 / 5 / 0 / 0 |
| v_batch | 7 | 57.1% | 1 / 6 / 0 / 0 |
| k_data | 6 | 66.7% | 3 / 3 / 0 / 0 |
| k_steps | 5 | 80.0% | 3 / 2 / 0 / 0 |
| p_full_lora | 5 | 60.0% | 3 / 2 / 0 / 0 |
| a_steps_conflict | 4 | 50.0% | 0 / 4 / 0 / 0 |
| p_scratch | 4 | 100.0% | 1 / 3 / 0 / 0 |
| k_res | 3 | 100.0% | 0 / 3 / 0 / 0 |
| p_shard_ddp | 3 | 100.0% | 0 / 3 / 0 / 0 |
| k_batch | 1 | 0.0% | 0 / 1 / 0 / 0 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Medium | 376 | 60.6% | 161 / 213 / 2 / 0 |
| High | 30 | 76.7% | 4 / 26 / 0 / 0 |
| not stated | 8 | 12.5% | 1 / 3 / 0 / 4 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 410 | 61.5% | 166 / 242 / 2 / 0 |
| no_verdict | 4 | 0.0% | 0 / 0 / 0 / 4 |

## Papers with the lowest accuracy (of 96)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2412.15200 | 3 | 0.0% | 2 / 0 / 1 / 0 |
| 2605.02772 | 3 | 0.0% | 0 / 3 / 0 / 0 |
| 2506.14603 | 5 | 20.0% | 3 / 0 / 0 / 2 |
| 2509.12129 | 5 | 20.0% | 3 / 1 / 0 / 1 |
| 2603.22570 | 5 | 20.0% | 0 / 5 / 0 / 0 |
| 2509.25162 | 4 | 25.0% | 1 / 3 / 0 / 0 |
| 2512.14722 | 4 | 25.0% | 0 / 4 / 0 / 0 |
| 2602.09999 | 4 | 25.0% | 0 / 4 / 0 / 0 |
| 2512.01565 | 6 | 33.3% | 5 / 1 / 0 / 0 |
| 2510.03896 | 3 | 33.3% | 2 / 1 / 0 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 145 | 141 | 51.8% | 31.9% | 3.15x |
| original | 79 | 77 | 11.7% | 41.6% | 2.12x |

## Usage

Prompt tokens 18,328,537; completion tokens 536,161 (reasoning 201,504); median latency 28.2 s; finish reasons {'stop': 410, 'content_filter': 4}; truncated or empty 0.
