# Evaluation: runs/gpt56-sol-agentic

Model: gpt-5.6-sol

Result rows 228 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 228: scored 228, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 180)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 40.0% | 29.4% to 50.6% | 62.8% |
| Macro-F1 | 33.9% | 25.2% to 41.9% | 25.7% |
| Balanced accuracy | 42.8% | 28.0% to 60.2% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 26 | 41 | 46 | 0 | 113 |
| Not feasible | 1 | 44 | 16 | 0 | 61 |
| Cannot be decided | 1 | 3 | 2 | 0 | 6 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 113 | 92.9% | 23.0% | 36.9% |
| Not feasible | 61 | 50.0% | 72.1% | 59.1% |
| Cannot be decided | 6 | 3.1% | 33.3% | 5.7% |

## Original samples (n = 48)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 8.3% | 2.1% to 16.7% | 100.0% |
| Macro-F1 | 15.4% | 4.1% to 28.6% | 100.0% |
| Balanced accuracy | 8.3% | 2.1% to 16.7% | 100.0% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 4 | 24 | 20 | 0 | 48 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 48 | 100.0% | 8.3% | 15.4% |

## All samples (n = 228)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 33.3% | 23.7% to 43.4% | 70.6% |
| Macro-F1 | 28.8% | 20.9% to 36.5% | 27.6% |
| Balanced accuracy | 41.4% | 26.4% to 59.2% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 30 | 65 | 66 | 0 | 161 |
| Not feasible | 1 | 44 | 16 | 0 | 61 |
| Cannot be decided | 1 | 3 | 2 | 0 | 6 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 161 | 93.8% | 18.6% | 31.1% |
| Not feasible | 61 | 39.3% | 72.1% | 50.9% |
| Cannot be decided | 6 | 2.4% | 33.3% | 4.4% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| up | 93 | 24.7% | 23 / 34 / 36 / 0 |
| down | 87 | 56.3% | 5 / 54 / 28 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Feasible | 113 | 23.0% | 26 / 41 / 46 / 0 |
| Not feasible | 61 | 72.1% | 1 / 44 / 16 / 0 |
| Cannot be decided | 6 | 33.3% | 1 / 3 / 2 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 61 | 72.1% | 1 / 44 / 16 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 77 | 59.7% | 4 / 52 / 21 / 0 |
| 1.1-1.25 | 32 | 18.8% | 6 / 12 / 14 / 0 |
| 1.25-1.5 | 1 | 100.0% | 0 / 1 / 0 / 0 |
| 1.5-2 | 15 | 40.0% | 6 / 2 / 7 / 0 |
| >=2 (easiest) | 49 | 22.4% | 11 / 18 / 20 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 130 | 33.1% | 23 / 59 / 48 / 0 |
| 1 | 28 | 57.1% | 2 / 17 / 9 / 0 |
| 2 | 22 | 59.1% | 3 / 12 / 7 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| none | 130 | 33.1% | 23 / 59 / 48 / 0 |
| structure | 45 | 64.4% | 6 / 28 / 11 / 0 |
| ambiguity | 27 | 48.1% | 2 / 13 / 12 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| none | 130 | 33.1% | 23 / 59 / 48 / 0 |
| g_grid | 33 | 60.6% | 5 / 19 / 9 / 0 |
| g_run_conflict | 27 | 48.1% | 2 / 13 / 12 / 0 |
| g_seeds | 12 | 75.0% | 1 / 9 / 2 / 0 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| High | 130 | 29.2% | 0 / 79 / 51 / 0 |
| Medium | 97 | 39.2% | 32 / 33 / 32 / 0 |
| Low | 1 | 0.0% | 0 / 0 / 1 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 228 | 33.3% | 32 / 112 / 84 / 0 |

## Papers with the lowest accuracy (of 48)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2412.15200 | 5 | 0.0% | 0 / 0 / 5 / 0 |
| 2501.19393 | 5 | 0.0% | 0 / 5 / 0 / 0 |
| 2502.11079 | 5 | 0.0% | 0 / 0 / 5 / 0 |
| 2503.14505 | 5 | 0.0% | 0 / 0 / 5 / 0 |
| 2504.13275 | 5 | 0.0% | 0 / 0 / 5 / 0 |
| 2506.19852 | 5 | 0.0% | 0 / 3 / 2 / 0 |
| 2509.07295 | 5 | 0.0% | 0 / 5 / 0 / 0 |
| 2509.22622 | 5 | 0.0% | 0 / 5 / 0 / 0 |
| 2509.25162 | 5 | 0.0% | 0 / 5 / 0 / 0 |
| 2510.01526 | 5 | 0.0% | 0 / 0 / 5 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 153 | 125 | 39.2% | 40.0% | 2.55x |
| original | 48 | 39 | 43.6% | 56.4% | 1.79x |

## Usage

Prompt tokens 4,329,254; completion tokens 337,734 (reasoning 275,368); median latency 17.7 s; finish reasons {'stop': 228}; truncated or empty 0.
