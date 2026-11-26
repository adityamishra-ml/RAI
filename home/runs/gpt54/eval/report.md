# Evaluation: /home/aditya.m11/tcs/p1_rai/home/runs/gpt54

Model: gpt-5.4

Result rows 228 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 228: scored 228, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 180)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 42.2% | 31.7% to 53.3% | 62.8% |
| Macro-F1 | 29.7% | 22.5% to 36.8% | 25.7% |
| Balanced accuracy | 34.0% | 26.9% to 40.8% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 30 | 76 | 7 | 0 | 113 |
| Not feasible | 5 | 46 | 10 | 0 | 61 |
| Cannot be decided | 1 | 5 | 0 | 0 | 6 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 113 | 83.3% | 26.5% | 40.3% |
| Not feasible | 61 | 36.2% | 75.4% | 48.9% |
| Cannot be decided | 6 | 0.0% | 0.0% | 0.0% |

## Original samples (n = 48)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 20.8% | 10.4% to 33.3% | 100.0% |
| Macro-F1 | 34.5% | 18.9% to 50.0% | 100.0% |
| Balanced accuracy | 20.8% | 10.4% to 33.3% | 100.0% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 10 | 30 | 8 | 0 | 48 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 48 | 100.0% | 20.8% | 34.5% |

## All samples (n = 228)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 37.7% | 28.2% to 47.8% | 70.6% |
| Macro-F1 | 26.9% | 20.3% to 33.6% | 27.6% |
| Balanced accuracy | 33.4% | 26.6% to 39.8% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 40 | 106 | 15 | 0 | 161 |
| Not feasible | 5 | 46 | 10 | 0 | 61 |
| Cannot be decided | 1 | 5 | 0 | 0 | 6 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 161 | 87.0% | 24.8% | 38.6% |
| Not feasible | 61 | 29.3% | 75.4% | 42.2% |
| Cannot be decided | 6 | 0.0% | 0.0% | 0.0% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| up | 93 | 25.8% | 24 / 64 / 5 / 0 |
| down | 87 | 59.8% | 12 / 63 / 12 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Feasible | 113 | 26.5% | 30 / 76 / 7 / 0 |
| Not feasible | 61 | 75.4% | 5 / 46 / 10 / 0 |
| Cannot be decided | 6 | 0.0% | 1 / 5 / 0 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 61 | 75.4% | 5 / 46 / 10 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 77 | 66.2% | 11 / 58 / 8 / 0 |
| 1.1-1.25 | 32 | 37.5% | 12 / 19 / 1 / 0 |
| 1.25-1.5 | 1 | 100.0% | 0 / 1 / 0 / 0 |
| 1.5-2 | 15 | 20.0% | 3 / 8 / 4 / 0 |
| >=2 (easiest) | 49 | 18.4% | 9 / 36 / 4 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 130 | 36.2% | 28 / 89 / 13 / 0 |
| 1 | 28 | 60.7% | 2 / 22 / 4 / 0 |
| 2 | 22 | 54.5% | 6 / 16 / 0 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| none | 130 | 36.2% | 28 / 89 / 13 / 0 |
| structure | 45 | 57.8% | 11 / 32 / 2 / 0 |
| ambiguity | 27 | 55.6% | 3 / 22 / 2 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| none | 130 | 36.2% | 28 / 89 / 13 / 0 |
| g_grid | 33 | 57.6% | 7 / 25 / 1 / 0 |
| g_run_conflict | 27 | 55.6% | 3 / 22 / 2 / 0 |
| g_seeds | 12 | 58.3% | 4 / 7 / 1 / 0 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Medium | 178 | 42.1% | 45 / 123 / 10 / 0 |
| High | 35 | 31.4% | 1 / 34 / 0 / 0 |
| Low | 15 | 0.0% | 0 / 0 / 15 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 228 | 37.7% | 46 / 157 / 25 / 0 |

## Papers with the lowest accuracy (of 48)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2405.18628 | 5 | 0.0% | 0 / 1 / 4 / 0 |
| 2406.09188 | 5 | 0.0% | 0 / 5 / 0 / 0 |
| 2501.19393 | 5 | 0.0% | 0 / 5 / 0 / 0 |
| 2502.11079 | 5 | 0.0% | 0 / 0 / 5 / 0 |
| 2503.14505 | 5 | 0.0% | 0 / 4 / 1 / 0 |
| 2504.13275 | 5 | 0.0% | 0 / 1 / 4 / 0 |
| 2506.14603 | 5 | 0.0% | 0 / 5 / 0 / 0 |
| 2509.07295 | 5 | 0.0% | 0 / 5 / 0 / 0 |
| 2509.25162 | 5 | 0.0% | 0 / 5 / 0 / 0 |
| 2510.20683 | 5 | 0.0% | 0 / 5 / 0 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 153 | 143 | 28.0% | 38.5% | 2.71x |
| original | 48 | 42 | 54.8% | 69.0% | 1.24x |

## Usage

Prompt tokens 4,291,862; completion tokens 79,704 (reasoning 0); median latency 5.5 s; finish reasons {'stop': 228}; truncated or empty 0.
