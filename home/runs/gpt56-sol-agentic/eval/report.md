# Evaluation: runs/gpt56-sol-agentic/

Model: gpt-5.6-sol

Result rows 414 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 414: scored 414, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 65.4% | 60.1% to 70.8% | 36.4% |
| Macro-F1 | 60.3% | 54.4% to 66.1% | 17.8% |
| Balanced accuracy | 59.4% | 54.3% to 65.1% | 33.3% |
| Unparsed | 1.8% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 71 | 34 | 16 | 1 | 122 |
| Not feasible | 10 | 125 | 8 | 3 | 146 |
| Cannot be decided | 14 | 28 | 23 | 2 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 74.7% | 58.2% | 65.4% |
| Not feasible | 146 | 66.8% | 85.6% | 75.1% |
| Cannot be decided | 67 | 48.9% | 34.3% | 40.4% |

## Original samples (n = 79)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 36.7% | 26.7% to 46.9% | 100.0% |
| Macro-F1 | 53.7% | 42.1% to 63.9% | 100.0% |
| Balanced accuracy | 36.7% | 26.7% to 46.9% | 100.0% |
| Unparsed | 1.3% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 29 | 48 | 1 | 1 | 79 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 79 | 100.0% | 36.7% | 53.7% |

## All samples (n = 414)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 59.9% | 54.6% to 65.3% | 48.6% |
| Macro-F1 | 55.7% | 49.9% to 61.7% | 21.8% |
| Balanced accuracy | 56.6% | 51.3% to 62.2% | 33.3% |
| Unparsed | 1.7% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 100 | 82 | 17 | 2 | 201 |
| Not feasible | 10 | 125 | 8 | 3 | 146 |
| Cannot be decided | 14 | 28 | 23 | 2 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 201 | 80.6% | 49.8% | 61.5% |
| Not feasible | 146 | 53.2% | 85.6% | 65.6% |
| Cannot be decided | 67 | 47.9% | 34.3% | 40.0% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| same | 197 | 57.4% | 50 / 100 / 41 / 6 |
| down | 138 | 76.8% | 45 / 87 / 6 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Not feasible | 146 | 85.6% | 10 / 125 / 8 / 3 |
| Feasible | 122 | 58.2% | 71 / 34 / 16 / 1 |
| Cannot be decided | 67 | 34.3% | 14 / 28 / 23 / 2 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 137 | 84.7% | 10 / 116 / 8 / 3 |
| memory | 9 | 100.0% | 0 / 9 / 0 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 17 | 58.8% | 4 / 11 / 2 / 0 |
| 1.1-1.25 | 16 | 50.0% | 8 / 5 / 3 / 0 |
| 1.25-1.5 | 37 | 78.4% | 6 / 29 / 2 / 0 |
| 1.5-2 | 56 | 75.0% | 17 / 32 / 7 / 0 |
| >=2 (easiest) | 133 | 73.7% | 46 / 73 / 10 / 4 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 84 | 71.4% | 32 / 45 / 6 / 1 |
| 1 | 141 | 60.3% | 39 / 69 / 30 / 3 |
| 2 | 66 | 62.1% | 17 / 43 / 5 / 1 |
| 3 | 31 | 77.4% | 5 / 23 / 3 / 0 |
| 4 | 13 | 69.2% | 2 / 7 / 3 / 1 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ambiguity | 166 | 56.6% | 39 / 93 / 30 / 4 |
| pipeline | 112 | 75.9% | 27 / 70 / 13 / 2 |
| distractor | 102 | 69.6% | 23 / 64 / 13 / 2 |
| none | 84 | 71.4% | 32 / 45 / 6 / 1 |
| workload | 30 | 70.0% | 6 / 21 / 3 / 0 |
| trap | 8 | 50.0% | 1 / 4 / 2 / 1 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| g_run_conflict | 110 | 54.5% | 33 / 61 / 14 / 2 |
| none | 84 | 71.4% | 32 / 45 / 6 / 1 |
| d_llm | 69 | 63.8% | 11 / 44 / 12 / 2 |
| g_grid | 48 | 75.0% | 12 / 30 / 6 / 0 |
| d_lr | 33 | 81.8% | 12 / 20 / 1 / 0 |
| g_seeds | 30 | 86.7% | 9 / 18 / 3 / 0 |
| v_epochs | 24 | 58.3% | 1 / 12 / 10 / 1 |
| g_cv | 22 | 59.1% | 5 / 12 / 3 / 2 |
| k_epochs | 15 | 86.7% | 3 / 12 / 0 / 0 |
| a_epochs_conflict | 13 | 76.9% | 5 / 8 / 0 / 0 |
| t_data | 8 | 50.0% | 1 / 4 / 2 / 1 |
| v_steps | 8 | 37.5% | 0 / 4 / 3 / 1 |
| v_batch | 7 | 57.1% | 0 / 5 / 2 / 0 |
| k_data | 6 | 33.3% | 1 / 3 / 2 / 0 |
| k_steps | 5 | 60.0% | 2 / 2 / 1 / 0 |
| p_full_lora | 5 | 60.0% | 0 / 4 / 1 / 0 |
| a_steps_conflict | 4 | 75.0% | 0 / 3 / 1 / 0 |
| p_scratch | 4 | 100.0% | 1 / 3 / 0 / 0 |
| k_res | 3 | 100.0% | 0 / 3 / 0 / 0 |
| p_shard_ddp | 3 | 100.0% | 0 / 3 / 0 / 0 |
| k_batch | 1 | 0.0% | 0 / 1 / 0 / 0 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| High | 215 | 57.7% | 10 / 175 / 30 / 0 |
| Medium | 192 | 64.6% | 114 / 60 / 18 / 0 |
| not stated | 7 | 0.0% | 0 / 0 / 0 / 7 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 407 | 60.9% | 124 / 235 / 48 / 0 |
| no_verdict | 7 | 0.0% | 0 / 0 / 0 / 7 |

## Papers with the lowest accuracy (of 96)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2511.19269 | 5 | 0.0% | 0 / 3 / 2 / 0 |
| 2605.02772 | 3 | 0.0% | 0 / 3 / 0 / 0 |
| 2503.14505 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2509.22622 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2601.06677 | 2 | 0.0% | 0 / 1 / 1 / 0 |
| 2512.08503 | 1 | 0.0% | 0 / 1 / 0 / 0 |
| 2609.36056 | 1 | 0.0% | 0 / 0 / 1 / 0 |
| 2506.14603 | 5 | 20.0% | 0 / 0 / 1 / 4 |
| 2606.19253 | 5 | 20.0% | 1 / 4 / 0 / 0 |
| 2506.19852 | 9 | 22.2% | 1 / 7 / 1 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 145 | 140 | 62.1% | 38.6% | 2.41x |
| original | 79 | 75 | 29.3% | 66.7% | 1.60x |

## Usage

Prompt tokens 29,987,280; completion tokens 1,647,480 (reasoning 1,467,678); median latency 57.5 s; finish reasons {'stop': 407, 'content_filter': 7}; truncated or empty 0.
