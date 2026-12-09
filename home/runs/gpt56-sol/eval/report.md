# Evaluation: runs/gpt56-sol

Model: gpt-5.6-sol

Result rows 414 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 414: scored 414, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 67.2% | 61.4% to 72.4% | 36.4% |
| Macro-F1 | 60.6% | 54.5% to 66.2% | 17.8% |
| Balanced accuracy | 60.4% | 54.9% to 65.9% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 76 | 29 | 17 | 0 | 122 |
| Not feasible | 5 | 128 | 13 | 0 | 146 |
| Cannot be decided | 16 | 30 | 21 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 78.4% | 62.3% | 69.4% |
| Not feasible | 146 | 68.4% | 87.7% | 76.9% |
| Cannot be decided | 67 | 41.2% | 31.3% | 35.6% |

## Original samples (n = 79)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 32.9% | 22.8% to 44.0% | 100.0% |
| Macro-F1 | 49.5% | 37.1% to 61.1% | 100.0% |
| Balanced accuracy | 32.9% | 22.8% to 44.0% | 100.0% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 26 | 50 | 3 | 0 | 79 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 79 | 100.0% | 32.9% | 49.5% |

## All samples (n = 414)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 60.6% | 55.3% to 66.0% | 48.6% |
| Macro-F1 | 54.8% | 49.3% to 60.3% | 21.8% |
| Balanced accuracy | 56.6% | 51.4% to 61.8% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 102 | 79 | 20 | 0 | 201 |
| Not feasible | 5 | 128 | 13 | 0 | 146 |
| Cannot be decided | 16 | 30 | 21 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 201 | 82.9% | 50.7% | 63.0% |
| Not feasible | 146 | 54.0% | 87.7% | 66.8% |
| Cannot be decided | 67 | 38.9% | 31.3% | 34.7% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| same | 197 | 59.9% | 57 / 99 / 41 / 0 |
| down | 138 | 77.5% | 40 / 88 / 10 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Not feasible | 146 | 87.7% | 5 / 128 / 13 / 0 |
| Feasible | 122 | 62.3% | 76 / 29 / 17 / 0 |
| Cannot be decided | 67 | 31.3% | 16 / 30 / 21 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 137 | 86.9% | 5 / 119 / 13 / 0 |
| memory | 9 | 100.0% | 0 / 9 / 0 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 17 | 70.6% | 1 / 12 / 4 / 0 |
| 1.1-1.25 | 16 | 43.8% | 7 / 6 / 3 / 0 |
| 1.25-1.5 | 37 | 73.0% | 7 / 25 / 5 / 0 |
| 1.5-2 | 56 | 80.4% | 16 / 35 / 5 / 0 |
| >=2 (easiest) | 133 | 78.2% | 50 / 70 / 13 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 84 | 76.2% | 35 / 44 / 5 / 0 |
| 1 | 141 | 60.3% | 39 / 72 / 30 / 0 |
| 2 | 66 | 65.2% | 19 / 40 / 7 / 0 |
| 3 | 31 | 77.4% | 4 / 22 / 5 / 0 |
| 4 | 13 | 69.2% | 0 / 9 / 4 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ambiguity | 166 | 59.0% | 40 / 88 / 38 / 0 |
| pipeline | 112 | 75.9% | 24 / 73 / 15 / 0 |
| distractor | 102 | 68.6% | 21 / 64 / 17 / 0 |
| none | 84 | 76.2% | 35 / 44 / 5 / 0 |
| workload | 30 | 76.7% | 4 / 24 / 2 / 0 |
| trap | 8 | 37.5% | 0 / 5 / 3 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| g_run_conflict | 110 | 54.5% | 35 / 60 / 15 / 0 |
| none | 84 | 76.2% | 35 / 44 / 5 / 0 |
| d_llm | 69 | 62.3% | 14 / 41 / 14 / 0 |
| g_grid | 48 | 70.8% | 12 / 29 / 7 / 0 |
| d_lr | 33 | 81.8% | 7 / 23 / 3 / 0 |
| g_seeds | 30 | 90.0% | 6 / 21 / 3 / 0 |
| v_epochs | 24 | 58.3% | 1 / 10 / 13 / 0 |
| g_cv | 22 | 63.6% | 5 / 13 / 4 / 0 |
| k_epochs | 15 | 93.3% | 2 / 13 / 0 / 0 |
| a_epochs_conflict | 13 | 92.3% | 3 / 8 / 2 / 0 |
| t_data | 8 | 37.5% | 0 / 5 / 3 / 0 |
| v_steps | 8 | 62.5% | 1 / 2 / 5 / 0 |
| v_batch | 7 | 57.1% | 0 / 5 / 2 / 0 |
| k_data | 6 | 66.7% | 1 / 4 / 1 / 0 |
| k_steps | 5 | 40.0% | 1 / 3 / 1 / 0 |
| p_full_lora | 5 | 60.0% | 0 / 4 / 1 / 0 |
| a_steps_conflict | 4 | 75.0% | 0 / 3 / 1 / 0 |
| p_scratch | 4 | 100.0% | 1 / 3 / 0 / 0 |
| k_res | 3 | 100.0% | 0 / 3 / 0 / 0 |
| p_shard_ddp | 3 | 100.0% | 0 / 3 / 0 / 0 |
| k_batch | 1 | 0.0% | 0 / 1 / 0 / 0 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Medium | 230 | 61.3% | 116 / 86 / 28 / 0 |
| High | 184 | 59.8% | 7 / 151 / 26 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 414 | 60.6% | 123 / 237 / 54 / 0 |

## Papers with the lowest accuracy (of 96)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2412.15200 | 3 | 0.0% | 1 / 0 / 2 / 0 |
| 2605.02772 | 3 | 0.0% | 0 / 3 / 0 / 0 |
| 2503.14505 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2509.22622 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2512.08503 | 1 | 0.0% | 0 / 0 / 1 / 0 |
| 2609.36056 | 1 | 0.0% | 0 / 0 / 1 / 0 |
| 2506.19852 | 9 | 11.1% | 0 / 8 / 1 / 0 |
| 2508.00518 | 5 | 20.0% | 0 / 1 / 4 / 0 |
| 2511.19269 | 5 | 20.0% | 1 / 3 / 1 / 0 |
| 2606.19253 | 5 | 20.0% | 0 / 4 / 1 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 145 | 140 | 60.0% | 37.1% | 2.50x |
| original | 79 | 78 | 28.2% | 64.1% | 1.66x |

## Usage

Prompt tokens 8,947,293; completion tokens 750,266 (reasoning 633,295); median latency 24.3 s; finish reasons {'stop': 414}; truncated or empty 0.
