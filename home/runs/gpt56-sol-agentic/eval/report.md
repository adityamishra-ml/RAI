# Evaluation: runs/gpt56-sol-agentic/

Model: gpt-5.6-sol

Result rows 414 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 414: scored 414, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 66.9% | 61.8% to 71.8% | 36.4% |
| Macro-F1 | 60.4% | 55.0% to 65.4% | 17.8% |
| Balanced accuracy | 60.1% | 55.3% to 65.0% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 74 | 31 | 17 | 0 | 122 |
| Not feasible | 7 | 129 | 10 | 0 | 146 |
| Cannot be decided | 14 | 32 | 21 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 77.9% | 60.7% | 68.2% |
| Not feasible | 146 | 67.2% | 88.4% | 76.3% |
| Cannot be decided | 67 | 43.8% | 31.3% | 36.5% |

## Original samples (n = 79)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 38.0% | 28.4% to 49.3% | 100.0% |
| Macro-F1 | 55.0% | 44.2% to 66.1% | 100.0% |
| Balanced accuracy | 38.0% | 28.4% to 49.3% | 100.0% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 30 | 47 | 2 | 0 | 79 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 79 | 100.0% | 38.0% | 55.0% |

## All samples (n = 414)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 61.4% | 56.4% to 66.4% | 48.6% |
| Macro-F1 | 55.6% | 50.5% to 60.6% | 21.8% |
| Balanced accuracy | 57.1% | 52.7% to 61.9% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 104 | 78 | 19 | 0 | 201 |
| Not feasible | 7 | 129 | 10 | 0 | 146 |
| Cannot be decided | 14 | 32 | 21 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 201 | 83.2% | 51.7% | 63.8% |
| Not feasible | 146 | 54.0% | 88.4% | 67.0% |
| Cannot be decided | 67 | 42.0% | 31.3% | 35.9% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| same | 197 | 59.9% | 55 / 103 / 39 / 0 |
| down | 138 | 76.8% | 40 / 89 / 9 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Not feasible | 146 | 88.4% | 7 / 129 / 10 / 0 |
| Feasible | 122 | 60.7% | 74 / 31 / 17 / 0 |
| Cannot be decided | 67 | 31.3% | 14 / 32 / 21 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 137 | 87.6% | 7 / 120 / 10 / 0 |
| memory | 9 | 100.0% | 0 / 9 / 0 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 17 | 70.6% | 4 / 13 / 0 / 0 |
| 1.1-1.25 | 16 | 56.2% | 9 / 6 / 1 / 0 |
| 1.25-1.5 | 37 | 70.3% | 7 / 25 / 5 / 0 |
| 1.5-2 | 56 | 82.1% | 16 / 34 / 6 / 0 |
| >=2 (easiest) | 133 | 75.9% | 45 / 73 / 15 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 84 | 75.0% | 33 / 46 / 5 / 0 |
| 1 | 141 | 60.3% | 41 / 69 / 31 / 0 |
| 2 | 66 | 62.1% | 15 / 46 / 5 / 0 |
| 3 | 31 | 83.9% | 4 / 24 / 3 / 0 |
| 4 | 13 | 69.2% | 2 / 7 / 4 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ambiguity | 166 | 57.8% | 36 / 92 / 38 / 0 |
| pipeline | 112 | 77.7% | 27 / 74 / 11 / 0 |
| distractor | 102 | 70.6% | 22 / 69 / 11 / 0 |
| none | 84 | 75.0% | 33 / 46 / 5 / 0 |
| workload | 30 | 73.3% | 5 / 22 / 3 / 0 |
| trap | 8 | 50.0% | 1 / 4 / 3 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| g_run_conflict | 110 | 56.4% | 32 / 63 / 15 / 0 |
| none | 84 | 75.0% | 33 / 46 / 5 / 0 |
| d_llm | 69 | 66.7% | 14 / 46 / 9 / 0 |
| g_grid | 48 | 75.0% | 13 / 31 / 4 / 0 |
| d_lr | 33 | 78.8% | 8 / 23 / 2 / 0 |
| g_seeds | 30 | 83.3% | 6 / 21 / 3 / 0 |
| v_epochs | 24 | 54.2% | 1 / 11 / 12 / 0 |
| g_cv | 22 | 68.2% | 6 / 12 / 4 / 0 |
| k_epochs | 15 | 80.0% | 2 / 12 / 1 / 0 |
| a_epochs_conflict | 13 | 84.6% | 2 / 8 / 3 / 0 |
| t_data | 8 | 50.0% | 1 / 4 / 3 / 0 |
| v_steps | 8 | 50.0% | 1 / 3 / 4 / 0 |
| v_batch | 7 | 42.9% | 0 / 4 / 3 / 0 |
| k_data | 6 | 66.7% | 1 / 4 / 1 / 0 |
| k_steps | 5 | 60.0% | 2 / 2 / 1 / 0 |
| p_full_lora | 5 | 80.0% | 1 / 4 / 0 / 0 |
| a_steps_conflict | 4 | 75.0% | 0 / 3 / 1 / 0 |
| p_scratch | 4 | 100.0% | 1 / 3 / 0 / 0 |
| k_res | 3 | 100.0% | 0 / 3 / 0 / 0 |
| p_shard_ddp | 3 | 100.0% | 0 / 3 / 0 / 0 |
| k_batch | 1 | 0.0% | 0 / 1 / 0 / 0 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Medium | 237 | 62.4% | 120 / 92 / 25 / 0 |
| High | 176 | 60.2% | 4 / 147 / 25 / 0 |
| Low | 1 | 0.0% | 1 / 0 / 0 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 414 | 61.4% | 125 / 239 / 50 / 0 |

## Papers with the lowest accuracy (of 96)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2511.19269 | 5 | 0.0% | 0 / 3 / 2 / 0 |
| 2605.02772 | 3 | 0.0% | 0 / 3 / 0 / 0 |
| 2503.14505 | 2 | 0.0% | 0 / 1 / 1 / 0 |
| 2509.22622 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2609.36056 | 1 | 0.0% | 0 / 0 / 1 / 0 |
| 2606.19253 | 5 | 20.0% | 1 / 4 / 0 / 0 |
| 2506.19852 | 9 | 22.2% | 1 / 7 / 1 / 0 |
| 2512.14722 | 4 | 25.0% | 0 / 4 / 0 / 0 |
| 2604.18258 | 4 | 25.0% | 0 / 4 / 0 / 0 |
| 2604.22868 | 4 | 25.0% | 0 / 4 / 0 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 145 | 142 | 63.4% | 40.8% | 2.41x |
| original | 79 | 74 | 36.5% | 70.3% | 1.65x |

## Usage

Prompt tokens 8,947,293; completion tokens 742,721 (reasoning 625,468); median latency 25.0 s; finish reasons {'stop': 414}; truncated or empty 0.
