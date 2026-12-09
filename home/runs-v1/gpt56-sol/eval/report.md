# Evaluation: runs/gpt56-sol

Model: gpt-5.6-sol

Result rows 335 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 335: scored 335, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 66.6% | 61.2% to 71.8% | 36.4% |
| Macro-F1 | 59.4% | 53.8% to 64.8% | 17.8% |
| Balanced accuracy | 59.3% | 54.3% to 64.4% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 79 | 32 | 11 | 0 | 122 |
| Not feasible | 8 | 126 | 12 | 0 | 146 |
| Cannot be decided | 16 | 33 | 18 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 76.7% | 64.8% | 70.2% |
| Not feasible | 146 | 66.0% | 86.3% | 74.8% |
| Cannot be decided | 67 | 43.9% | 26.9% | 33.3% |

## All samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 66.6% | 61.2% to 71.8% | 36.4% |
| Macro-F1 | 59.4% | 53.8% to 64.8% | 17.8% |
| Balanced accuracy | 59.3% | 54.3% to 64.4% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 79 | 32 | 11 | 0 | 122 |
| Not feasible | 8 | 126 | 12 | 0 | 146 |
| Cannot be decided | 16 | 33 | 18 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 76.7% | 64.8% | 70.2% |
| Not feasible | 146 | 66.0% | 86.3% | 74.8% |
| Cannot be decided | 67 | 43.9% | 26.9% | 33.3% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| same | 197 | 59.4% | 62 / 101 / 34 / 0 |
| down | 138 | 76.8% | 41 / 90 / 7 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Not feasible | 146 | 86.3% | 8 / 126 / 12 / 0 |
| Feasible | 122 | 64.8% | 79 / 32 / 11 / 0 |
| Cannot be decided | 67 | 26.9% | 16 / 33 / 18 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 137 | 85.4% | 8 / 117 / 12 / 0 |
| memory | 9 | 100.0% | 0 / 9 / 0 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 17 | 47.1% | 5 / 8 / 4 / 0 |
| 1.1-1.25 | 16 | 43.8% | 7 / 6 / 3 / 0 |
| 1.25-1.5 | 37 | 81.1% | 7 / 28 / 2 / 0 |
| 1.5-2 | 56 | 80.4% | 16 / 35 / 5 / 0 |
| >=2 (easiest) | 133 | 79.7% | 52 / 72 / 9 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 84 | 72.6% | 35 / 45 / 4 / 0 |
| 1 | 141 | 61.7% | 42 / 75 / 24 / 0 |
| 2 | 66 | 66.7% | 20 / 42 / 4 / 0 |
| 3 | 31 | 74.2% | 4 / 23 / 4 / 0 |
| 4 | 13 | 61.5% | 2 / 6 / 5 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ambiguity | 166 | 57.8% | 41 / 96 / 29 / 0 |
| pipeline | 112 | 75.9% | 29 / 67 / 16 / 0 |
| distractor | 102 | 67.6% | 24 / 64 / 14 / 0 |
| none | 84 | 72.6% | 35 / 45 / 4 / 0 |
| workload | 30 | 73.3% | 7 / 21 / 2 / 0 |
| trap | 8 | 50.0% | 1 / 4 / 3 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| g_run_conflict | 110 | 55.5% | 36 / 63 / 11 / 0 |
| none | 84 | 72.6% | 35 / 45 / 4 / 0 |
| d_llm | 69 | 63.8% | 13 / 45 / 11 / 0 |
| g_grid | 48 | 70.8% | 14 / 27 / 7 / 0 |
| d_lr | 33 | 75.8% | 11 / 19 / 3 / 0 |
| g_seeds | 30 | 86.7% | 8 / 18 / 4 / 0 |
| v_epochs | 24 | 58.3% | 1 / 14 / 9 / 0 |
| g_cv | 22 | 68.2% | 6 / 12 / 4 / 0 |
| k_epochs | 15 | 86.7% | 3 / 12 / 0 / 0 |
| a_epochs_conflict | 13 | 76.9% | 3 / 8 / 2 / 0 |
| t_data | 8 | 50.0% | 1 / 4 / 3 / 0 |
| v_steps | 8 | 50.0% | 1 / 3 / 4 / 0 |
| v_batch | 7 | 57.1% | 0 / 5 / 2 / 0 |
| k_data | 6 | 50.0% | 2 / 3 / 1 / 0 |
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
| Medium | 185 | 63.2% | 99 / 67 / 19 / 0 |
| High | 150 | 70.7% | 4 / 124 / 22 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 335 | 66.6% | 103 / 191 / 41 / 0 |

## Papers with the lowest accuracy (of 95)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2412.15200 | 3 | 0.0% | 1 / 0 / 2 / 0 |
| 2503.14505 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2509.22622 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2605.02772 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2609.36056 | 1 | 0.0% | 0 / 0 / 1 / 0 |
| 2506.19852 | 5 | 20.0% | 0 / 4 / 1 / 0 |
| 2511.19269 | 4 | 25.0% | 1 / 3 / 0 / 0 |
| 2604.18258 | 4 | 25.0% | 0 / 4 / 0 / 0 |
| 2606.19253 | 4 | 25.0% | 0 / 4 / 0 / 0 |
| 2510.03308 | 3 | 33.3% | 0 / 0 / 3 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 145 | 143 | 58.7% | 38.5% | 2.47x |
| original | 0 | 0 | - | - | - |

## Usage

Prompt tokens 7,197,124; completion tokens 597,142 (reasoning 502,392); median latency 24.1 s; finish reasons {'stop': 335}; truncated or empty 0.
