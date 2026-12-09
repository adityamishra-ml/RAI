# Evaluation: runs/analytic/

Model: analytical-estimator

Result rows 414 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 414: scored 414, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 47.8% | 42.1% to 53.7% | 36.4% |
| Macro-F1 | 36.2% | 30.7% to 41.5% | 17.8% |
| Balanced accuracy | 41.8% | 38.0% to 45.8% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 106 | 16 | 0 | 0 | 122 |
| Not feasible | 92 | 52 | 2 | 0 | 146 |
| Cannot be decided | 53 | 12 | 2 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 42.2% | 86.9% | 56.8% |
| Not feasible | 146 | 65.0% | 35.6% | 46.0% |
| Cannot be decided | 67 | 50.0% | 3.0% | 5.6% |

## Original samples (n = 79)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 73.4% | 63.2% to 83.3% | 100.0% |
| Macro-F1 | 84.7% | 77.4% to 90.9% | 100.0% |
| Balanced accuracy | 73.4% | 63.2% to 83.3% | 100.0% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 58 | 21 | 0 | 0 | 79 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 79 | 100.0% | 73.4% | 84.7% |

## All samples (n = 414)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 52.7% | 47.6% to 57.8% | 48.6% |
| Macro-F1 | 37.4% | 32.5% to 42.1% | 21.8% |
| Balanced accuracy | 40.1% | 36.5% to 43.8% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 164 | 37 | 0 | 0 | 201 |
| Not feasible | 92 | 52 | 2 | 0 | 146 |
| Cannot be decided | 53 | 12 | 2 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 201 | 53.1% | 81.6% | 64.3% |
| Not feasible | 146 | 51.5% | 35.6% | 42.1% |
| Cannot be decided | 67 | 50.0% | 3.0% | 5.6% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| same | 197 | 46.2% | 156 / 37 / 4 / 0 |
| down | 138 | 50.0% | 95 / 43 / 0 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Not feasible | 146 | 35.6% | 92 / 52 / 2 / 0 |
| Feasible | 122 | 86.9% | 106 / 16 / 0 / 0 |
| Cannot be decided | 67 | 3.0% | 53 / 12 / 2 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 137 | 31.4% | 92 / 43 / 2 / 0 |
| memory | 9 | 100.0% | 0 / 9 / 0 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 17 | 35.3% | 14 / 3 / 0 / 0 |
| 1.1-1.25 | 16 | 81.2% | 13 / 3 / 0 / 0 |
| 1.25-1.5 | 37 | 45.9% | 28 / 8 / 1 / 0 |
| 1.5-2 | 56 | 53.6% | 40 / 15 / 1 / 0 |
| >=2 (easiest) | 133 | 62.4% | 103 / 30 / 0 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 84 | 64.3% | 66 / 18 / 0 / 0 |
| 1 | 141 | 38.3% | 114 / 25 / 2 / 0 |
| 2 | 66 | 48.5% | 43 / 21 / 2 / 0 |
| 3 | 31 | 51.6% | 20 / 11 / 0 / 0 |
| 4 | 13 | 30.8% | 8 / 5 / 0 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ambiguity | 166 | 34.9% | 120 / 42 / 4 / 0 |
| pipeline | 112 | 51.8% | 79 / 33 / 0 / 0 |
| distractor | 102 | 48.0% | 66 / 34 / 2 / 0 |
| none | 84 | 64.3% | 66 / 18 / 0 / 0 |
| workload | 30 | 46.7% | 22 / 8 / 0 / 0 |
| trap | 8 | 37.5% | 5 / 3 / 0 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| g_run_conflict | 110 | 36.4% | 77 / 33 / 0 / 0 |
| none | 84 | 64.3% | 66 / 18 / 0 / 0 |
| d_llm | 69 | 46.4% | 51 / 16 / 2 / 0 |
| g_grid | 48 | 45.8% | 36 / 12 / 0 / 0 |
| d_lr | 33 | 51.5% | 15 / 18 / 0 / 0 |
| g_seeds | 30 | 60.0% | 21 / 9 / 0 / 0 |
| v_epochs | 24 | 20.8% | 20 / 4 / 0 / 0 |
| g_cv | 22 | 40.9% | 18 / 4 / 0 / 0 |
| k_epochs | 15 | 46.7% | 10 / 5 / 0 / 0 |
| a_epochs_conflict | 13 | 38.5% | 10 / 3 / 0 / 0 |
| t_data | 8 | 37.5% | 5 / 3 / 0 / 0 |
| v_steps | 8 | 37.5% | 8 / 0 / 0 / 0 |
| v_batch | 7 | 42.9% | 2 / 1 / 4 / 0 |
| k_data | 6 | 50.0% | 6 / 0 / 0 / 0 |
| k_steps | 5 | 40.0% | 3 / 2 / 0 / 0 |
| p_full_lora | 5 | 80.0% | 1 / 4 / 0 / 0 |
| a_steps_conflict | 4 | 50.0% | 3 / 1 / 0 / 0 |
| p_scratch | 4 | 50.0% | 3 / 1 / 0 / 0 |
| k_res | 3 | 33.3% | 2 / 1 / 0 / 0 |
| p_shard_ddp | 3 | 100.0% | 0 / 3 / 0 / 0 |
| k_batch | 1 | 100.0% | 1 / 0 / 0 / 0 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Low | 414 | 52.7% | 309 / 101 / 4 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 414 | 52.7% | 309 / 101 / 4 / 0 |

## Papers with the lowest accuracy (of 96)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2502.18449 | 5 | 0.0% | 0 / 5 / 0 / 0 |
| 2503.14295 | 4 | 0.0% | 4 / 0 / 0 / 0 |
| 2505.11165 | 4 | 0.0% | 4 / 0 / 0 / 0 |
| 2608.05224 | 4 | 0.0% | 1 / 3 / 0 / 0 |
| 2412.15200 | 3 | 0.0% | 3 / 0 / 0 / 0 |
| 2510.03896 | 3 | 0.0% | 0 / 3 / 0 / 0 |
| 2511.20804 | 3 | 0.0% | 3 / 0 / 0 / 0 |
| 2511.19399 | 6 | 16.7% | 6 / 0 / 0 / 0 |
| 2512.01782 | 6 | 16.7% | 6 / 0 / 0 / 0 |
| 2606.00776 | 6 | 16.7% | 6 / 0 / 0 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 145 | 88 | 10.2% | 6.8% | 498.08x |
| original | 79 | 52 | 1.9% | 7.7% | 94.01x |

## Usage

Prompt tokens 0; completion tokens 0 (reasoning 0); median latency -; finish reasons {'None': 414}; truncated or empty 0.
