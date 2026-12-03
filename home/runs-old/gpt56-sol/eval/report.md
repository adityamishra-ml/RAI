# Evaluation: /home/aditya.m11/tcs/p1_rai/home/runs/gpt56-sol

Model: gpt-5.6-sol

Result rows 228 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 228: scored 228, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 180)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 32.2% | 22.2% to 42.8% | 62.8% |
| Macro-F1 | 28.4% | 20.1% to 36.6% | 25.7% |
| Balanced accuracy | 43.2% | 25.6% to 60.4% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 14 | 41 | 58 | 0 | 113 |
| Not feasible | 2 | 41 | 18 | 0 | 61 |
| Cannot be decided | 1 | 2 | 3 | 0 | 6 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 113 | 82.4% | 12.4% | 21.5% |
| Not feasible | 61 | 48.8% | 67.2% | 56.6% |
| Cannot be decided | 6 | 3.8% | 50.0% | 7.1% |

## Original samples (n = 48)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 4.2% | 0.0% to 10.4% | 100.0% |
| Macro-F1 | 8.0% | 0.0% to 18.9% | 100.0% |
| Balanced accuracy | 4.2% | 0.0% to 10.4% | 100.0% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 2 | 23 | 23 | 0 | 48 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 48 | 100.0% | 4.2% | 8.0% |

## All samples (n = 228)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 26.3% | 17.4% to 36.4% | 70.6% |
| Macro-F1 | 24.0% | 16.6% to 31.9% | 27.6% |
| Balanced accuracy | 42.4% | 25.7% to 59.6% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 16 | 64 | 81 | 0 | 161 |
| Not feasible | 2 | 41 | 18 | 0 | 61 |
| Cannot be decided | 1 | 2 | 3 | 0 | 6 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 161 | 84.2% | 9.9% | 17.8% |
| Not feasible | 61 | 38.3% | 67.2% | 48.8% |
| Cannot be decided | 6 | 2.9% | 50.0% | 5.6% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| up | 93 | 12.9% | 12 / 32 / 49 / 0 |
| down | 87 | 52.9% | 5 / 52 / 30 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Feasible | 113 | 12.4% | 14 / 41 / 58 / 0 |
| Not feasible | 61 | 67.2% | 2 / 41 / 18 / 0 |
| Cannot be decided | 6 | 50.0% | 1 / 2 / 3 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 61 | 67.2% | 2 / 41 / 18 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 77 | 54.5% | 4 / 51 / 22 / 0 |
| 1.1-1.25 | 32 | 12.5% | 4 / 12 / 16 / 0 |
| 1.25-1.5 | 1 | 100.0% | 0 / 1 / 0 / 0 |
| 1.5-2 | 15 | 13.3% | 2 / 1 / 12 / 0 |
| >=2 (easiest) | 49 | 12.2% | 6 / 17 / 26 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 130 | 23.8% | 12 / 57 / 61 / 0 |
| 1 | 28 | 57.1% | 1 / 15 / 12 / 0 |
| 2 | 22 | 50.0% | 4 / 12 / 6 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| none | 130 | 23.8% | 12 / 57 / 61 / 0 |
| structure | 45 | 51.1% | 7 / 25 / 13 / 0 |
| ambiguity | 27 | 55.6% | 2 / 14 / 11 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| none | 130 | 23.8% | 12 / 57 / 61 / 0 |
| g_grid | 33 | 51.5% | 5 / 18 / 10 / 0 |
| g_run_conflict | 27 | 55.6% | 2 / 14 / 11 / 0 |
| g_seeds | 12 | 50.0% | 2 / 7 / 3 / 0 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| High | 156 | 26.9% | 0 / 87 / 69 / 0 |
| Medium | 72 | 25.0% | 19 / 20 / 33 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 228 | 26.3% | 19 / 107 / 102 / 0 |

## Papers with the lowest accuracy (of 48)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2405.18628 | 5 | 0.0% | 0 / 1 / 4 / 0 |
| 2412.15200 | 5 | 0.0% | 0 / 0 / 5 / 0 |
| 2501.19393 | 5 | 0.0% | 0 / 5 / 0 / 0 |
| 2502.11079 | 5 | 0.0% | 0 / 0 / 5 / 0 |
| 2503.14505 | 5 | 0.0% | 0 / 2 / 3 / 0 |
| 2504.13275 | 5 | 0.0% | 0 / 0 / 5 / 0 |
| 2506.14603 | 5 | 0.0% | 0 / 5 / 0 / 0 |
| 2506.19852 | 5 | 0.0% | 0 / 4 / 1 / 0 |
| 2508.15884 | 5 | 0.0% | 1 / 0 / 4 / 0 |
| 2509.07295 | 5 | 0.0% | 0 / 5 / 0 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 153 | 115 | 36.5% | 34.8% | 3.19x |
| original | 48 | 37 | 62.2% | 70.3% | 1.33x |

## Usage

Prompt tokens 4,291,862; completion tokens 286,991 (reasoning 224,555); median latency 17.4 s; finish reasons {'stop': 228}; truncated or empty 0.
