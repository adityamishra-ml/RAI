# Evaluation: runs/random/

Model: random-prior-matched

Result rows 414 (error rows 0, duplicate answers 0, errored and never answered 0).
No annotations.jsonl used: gold labels come from results.jsonl, stale answers are not filtered.
Unparsed answers count as wrong.

## Perturbed samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 0.0% | 0.0% to 0.0% | 36.4% |
| Macro-F1 | 0.0% | 0.0% to 0.0% | 17.8% |
| Balanced accuracy | 0.0% | 0.0% to 0.0% | 33.3% |
| Unparsed | 100.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 0 | 0 | 0 | 122 | 122 |
| Not feasible | 0 | 0 | 0 | 146 | 146 |
| Cannot be decided | 0 | 0 | 0 | 67 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 0.0% | 0.0% | 0.0% |
| Not feasible | 146 | 0.0% | 0.0% | 0.0% |
| Cannot be decided | 67 | 0.0% | 0.0% | 0.0% |

## Original samples (n = 79)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 0.0% | 0.0% to 0.0% | 100.0% |
| Macro-F1 | 0.0% | 0.0% to 0.0% | 100.0% |
| Balanced accuracy | 0.0% | 0.0% to 0.0% | 100.0% |
| Unparsed | 100.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 0 | 0 | 0 | 79 | 79 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 79 | 0.0% | 0.0% | 0.0% |

## All samples (n = 414)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 0.0% | 0.0% to 0.0% | 48.6% |
| Macro-F1 | 0.0% | 0.0% to 0.0% | 21.8% |
| Balanced accuracy | 0.0% | 0.0% to 0.0% | 33.3% |
| Unparsed | 100.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 0 | 0 | 0 | 201 | 201 |
| Not feasible | 0 | 0 | 0 | 146 | 146 |
| Cannot be decided | 0 | 0 | 0 | 67 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 201 | 0.0% | 0.0% | 0.0% |
| Not feasible | 146 | 0.0% | 0.0% | 0.0% |
| Cannot be decided | 67 | 0.0% | 0.0% | 0.0% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| same | 197 | 0.0% | 0 / 0 / 0 / 197 |
| down | 138 | 0.0% | 0 / 0 / 0 / 138 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Not feasible | 146 | 0.0% | 0 / 0 / 0 / 146 |
| Feasible | 122 | 0.0% | 0 / 0 / 0 / 122 |
| Cannot be decided | 67 | 0.0% | 0 / 0 / 0 / 67 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 137 | 0.0% | 0 / 0 / 0 / 137 |
| memory | 9 | 0.0% | 0 / 0 / 0 / 9 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 17 | 0.0% | 0 / 0 / 0 / 17 |
| 1.1-1.25 | 16 | 0.0% | 0 / 0 / 0 / 16 |
| 1.25-1.5 | 37 | 0.0% | 0 / 0 / 0 / 37 |
| 1.5-2 | 56 | 0.0% | 0 / 0 / 0 / 56 |
| >=2 (easiest) | 133 | 0.0% | 0 / 0 / 0 / 133 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 84 | 0.0% | 0 / 0 / 0 / 84 |
| 1 | 141 | 0.0% | 0 / 0 / 0 / 141 |
| 2 | 66 | 0.0% | 0 / 0 / 0 / 66 |
| 3 | 31 | 0.0% | 0 / 0 / 0 / 31 |
| 4 | 13 | 0.0% | 0 / 0 / 0 / 13 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ambiguity | 166 | 0.0% | 0 / 0 / 0 / 166 |
| pipeline | 112 | 0.0% | 0 / 0 / 0 / 112 |
| distractor | 102 | 0.0% | 0 / 0 / 0 / 102 |
| none | 84 | 0.0% | 0 / 0 / 0 / 84 |
| workload | 30 | 0.0% | 0 / 0 / 0 / 30 |
| trap | 8 | 0.0% | 0 / 0 / 0 / 8 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| g_run_conflict | 110 | 0.0% | 0 / 0 / 0 / 110 |
| none | 84 | 0.0% | 0 / 0 / 0 / 84 |
| d_llm | 69 | 0.0% | 0 / 0 / 0 / 69 |
| g_grid | 48 | 0.0% | 0 / 0 / 0 / 48 |
| d_lr | 33 | 0.0% | 0 / 0 / 0 / 33 |
| g_seeds | 30 | 0.0% | 0 / 0 / 0 / 30 |
| v_epochs | 24 | 0.0% | 0 / 0 / 0 / 24 |
| g_cv | 22 | 0.0% | 0 / 0 / 0 / 22 |
| k_epochs | 15 | 0.0% | 0 / 0 / 0 / 15 |
| a_epochs_conflict | 13 | 0.0% | 0 / 0 / 0 / 13 |
| t_data | 8 | 0.0% | 0 / 0 / 0 / 8 |
| v_steps | 8 | 0.0% | 0 / 0 / 0 / 8 |
| v_batch | 7 | 0.0% | 0 / 0 / 0 / 7 |
| k_data | 6 | 0.0% | 0 / 0 / 0 / 6 |
| k_steps | 5 | 0.0% | 0 / 0 / 0 / 5 |
| p_full_lora | 5 | 0.0% | 0 / 0 / 0 / 5 |
| a_steps_conflict | 4 | 0.0% | 0 / 0 / 0 / 4 |
| p_scratch | 4 | 0.0% | 0 / 0 / 0 / 4 |
| k_res | 3 | 0.0% | 0 / 0 / 0 / 3 |
| p_shard_ddp | 3 | 0.0% | 0 / 0 / 0 / 3 |
| k_batch | 1 | 0.0% | 0 / 0 / 0 / 1 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| not stated | 414 | 0.0% | 0 / 0 / 0 / 414 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| empty | 414 | 0.0% | 0 / 0 / 0 / 414 |

## Papers with the lowest accuracy (of 96)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2506.19852 | 9 | 0.0% | 0 / 0 / 0 / 9 |
| 2505.03005 | 7 | 0.0% | 0 / 0 / 0 / 7 |
| 2502.18443 | 6 | 0.0% | 0 / 0 / 0 / 6 |
| 2505.23884 | 6 | 0.0% | 0 / 0 / 0 / 6 |
| 2508.07312 | 6 | 0.0% | 0 / 0 / 0 / 6 |
| 2508.15884 | 6 | 0.0% | 0 / 0 / 0 / 6 |
| 2509.18750 | 6 | 0.0% | 0 / 0 / 0 / 6 |
| 2511.11289 | 6 | 0.0% | 0 / 0 / 0 / 6 |
| 2511.19399 | 6 | 0.0% | 0 / 0 / 0 / 6 |
| 2512.01565 | 6 | 0.0% | 0 / 0 / 0 / 6 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 145 | 0 | - | - | - |
| original | 79 | 0 | - | - | - |

## Usage

Prompt tokens 0; completion tokens 0 (reasoning 0); median latency -; finish reasons {'None': 414}; truncated or empty 414.

## Parser disagreements with model.py (414)

eval.py's strict parse is used for all numbers above. Check a few of these by hand:

| instance_id | model.py | eval.py | verdict text |
|---|---|---|---|
| 2406.09188:original | Not feasible | Unparsed |  |
| 2410.03140:original | Not feasible | Unparsed |  |
| 2410.07173:original | Cannot be decided | Unparsed |  |
| 2410.16006:original | Not feasible | Unparsed |  |
| 2411.15558:original | Not feasible | Unparsed |  |
| 2501.19393:original | Feasible | Unparsed |  |
| 2502.18443:original | Feasible | Unparsed |  |
| 2502.18449:original | Cannot be decided | Unparsed |  |
| 2504.00595:original | Not feasible | Unparsed |  |
| 2504.01647:original | Not feasible | Unparsed |  |
