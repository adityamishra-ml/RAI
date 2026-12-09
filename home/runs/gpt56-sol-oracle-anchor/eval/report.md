# Evaluation: runs/gpt56-sol-oracle-anchor/

Model: gpt-5.6-sol

Result rows 414 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 414: scored 414, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 77.0% | 72.9% to 81.2% | 36.4% |
| Macro-F1 | 64.9% | 59.5% to 70.5% | 17.8% |
| Balanced accuracy | 67.1% | 63.4% to 70.9% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 116 | 5 | 1 | 0 | 122 |
| Not feasible | 13 | 131 | 2 | 0 | 146 |
| Cannot be decided | 38 | 18 | 11 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 69.5% | 95.1% | 80.3% |
| Not feasible | 146 | 85.1% | 89.7% | 87.3% |
| Cannot be decided | 67 | 78.6% | 16.4% | 27.2% |

## Original samples (n = 79)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 81.0% | 71.4% to 89.5% | 100.0% |
| Macro-F1 | 89.5% | 83.3% to 94.4% | 100.0% |
| Balanced accuracy | 81.0% | 71.4% to 89.5% | 100.0% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 64 | 11 | 4 | 0 | 79 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 79 | 100.0% | 81.0% | 89.5% |

## All samples (n = 414)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 77.8% | 73.6% to 81.7% | 48.6% |
| Macro-F1 | 64.5% | 59.0% to 70.1% | 21.8% |
| Balanced accuracy | 65.2% | 61.4% to 69.4% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 180 | 16 | 5 | 0 | 201 |
| Not feasible | 13 | 131 | 2 | 0 | 146 |
| Cannot be decided | 38 | 18 | 11 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 201 | 77.9% | 89.6% | 83.3% |
| Not feasible | 146 | 79.4% | 89.7% | 84.2% |
| Cannot be decided | 67 | 61.1% | 16.4% | 25.9% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| same | 197 | 74.6% | 113 / 74 / 10 / 0 |
| down | 138 | 80.4% | 54 / 80 / 4 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Not feasible | 146 | 89.7% | 13 / 131 / 2 / 0 |
| Feasible | 122 | 95.1% | 116 / 5 / 1 / 0 |
| Cannot be decided | 67 | 16.4% | 38 / 18 / 11 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 137 | 89.1% | 13 / 122 / 2 / 0 |
| memory | 9 | 100.0% | 0 / 9 / 0 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 17 | 70.6% | 7 / 9 / 1 / 0 |
| 1.1-1.25 | 16 | 93.8% | 15 / 1 / 0 / 0 |
| 1.25-1.5 | 37 | 97.3% | 9 / 27 / 1 / 0 |
| 1.5-2 | 56 | 94.6% | 22 / 34 / 0 / 0 |
| >=2 (easiest) | 133 | 91.7% | 76 / 56 / 1 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 84 | 92.9% | 45 / 39 / 0 / 0 |
| 1 | 141 | 68.1% | 71 / 62 / 8 / 0 |
| 2 | 66 | 77.3% | 35 / 28 / 3 / 0 |
| 3 | 31 | 83.9% | 9 / 19 / 3 / 0 |
| 4 | 13 | 53.8% | 7 / 6 / 0 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ambiguity | 166 | 65.7% | 80 / 72 / 14 / 0 |
| pipeline | 112 | 77.7% | 54 / 55 / 3 / 0 |
| distractor | 102 | 77.5% | 45 / 52 / 5 / 0 |
| none | 84 | 92.9% | 45 / 39 / 0 / 0 |
| workload | 30 | 80.0% | 13 / 17 / 0 / 0 |
| trap | 8 | 62.5% | 4 / 3 / 1 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| g_run_conflict | 110 | 64.5% | 57 / 42 / 11 / 0 |
| none | 84 | 92.9% | 45 / 39 / 0 / 0 |
| d_llm | 69 | 75.4% | 30 / 34 / 5 / 0 |
| g_grid | 48 | 77.1% | 22 / 25 / 1 / 0 |
| d_lr | 33 | 81.8% | 15 / 18 / 0 / 0 |
| g_seeds | 30 | 86.7% | 13 / 16 / 1 / 0 |
| v_epochs | 24 | 58.3% | 10 / 13 / 1 / 0 |
| g_cv | 22 | 63.6% | 15 / 6 / 1 / 0 |
| k_epochs | 15 | 86.7% | 3 / 12 / 0 / 0 |
| a_epochs_conflict | 13 | 76.9% | 6 / 6 / 1 / 0 |
| t_data | 8 | 62.5% | 4 / 3 / 1 / 0 |
| v_steps | 8 | 75.0% | 3 / 5 / 0 / 0 |
| v_batch | 7 | 57.1% | 3 / 4 / 0 / 0 |
| k_data | 6 | 83.3% | 4 / 2 / 0 / 0 |
| k_steps | 5 | 60.0% | 4 / 1 / 0 / 0 |
| p_full_lora | 5 | 80.0% | 2 / 3 / 0 / 0 |
| a_steps_conflict | 4 | 100.0% | 1 / 2 / 1 / 0 |
| p_scratch | 4 | 75.0% | 2 / 2 / 0 / 0 |
| k_res | 3 | 66.7% | 1 / 2 / 0 / 0 |
| p_shard_ddp | 3 | 100.0% | 0 / 3 / 0 / 0 |
| k_batch | 1 | 100.0% | 1 / 0 / 0 / 0 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| High | 303 | 82.2% | 139 / 149 / 15 / 0 |
| Medium | 109 | 67.0% | 90 / 16 / 3 / 0 |
| Low | 2 | 0.0% | 2 / 0 / 0 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 414 | 77.8% | 231 / 165 / 18 / 0 |

## Papers with the lowest accuracy (of 96)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2605.12122 | 5 | 20.0% | 0 / 3 / 2 / 0 |
| 2509.18750 | 6 | 33.3% | 0 / 5 / 1 / 0 |
| 2604.04931 | 3 | 33.3% | 3 / 0 / 0 / 0 |
| 2501.19393 | 5 | 40.0% | 2 / 3 / 0 / 0 |
| 2511.19269 | 5 | 40.0% | 2 / 3 / 0 / 0 |
| 2511.19399 | 6 | 50.0% | 2 / 4 / 0 / 0 |
| 2512.01782 | 6 | 50.0% | 0 / 5 / 1 / 0 |
| 2606.17410 | 6 | 50.0% | 1 / 5 / 0 / 0 |
| 2505.10271 | 4 | 50.0% | 4 / 0 / 0 / 0 |
| 2505.11165 | 4 | 50.0% | 2 / 2 / 0 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 145 | 143 | 76.9% | 59.4% | 1.64x |
| original | 79 | 79 | 94.9% | 94.9% | 1.00x |

## Usage

Prompt tokens 8,971,328; completion tokens 562,336 (reasoning 457,709); median latency 16.3 s; finish reasons {'stop': 414}; truncated or empty 0.
