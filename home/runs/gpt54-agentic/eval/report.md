# Evaluation: runs/gpt54-agentic

Model: gpt-5.4

Result rows 228 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 228: scored 228, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 180)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 53.9% | 43.3% to 63.9% | 62.8% |
| Macro-F1 | 37.2% | 29.9% to 43.3% | 25.7% |
| Balanced accuracy | 40.2% | 33.2% to 46.5% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 51 | 59 | 3 | 0 | 113 |
| Not feasible | 11 | 46 | 4 | 0 | 61 |
| Cannot be decided | 3 | 3 | 0 | 0 | 6 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 113 | 78.5% | 45.1% | 57.3% |
| Not feasible | 61 | 42.6% | 75.4% | 54.4% |
| Cannot be decided | 6 | 0.0% | 0.0% | 0.0% |

## Original samples (n = 48)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 27.1% | 14.6% to 39.6% | 100.0% |
| Macro-F1 | 42.6% | 25.5% to 56.7% | 100.0% |
| Balanced accuracy | 27.1% | 14.6% to 39.6% | 100.0% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 13 | 32 | 3 | 0 | 48 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 48 | 100.0% | 27.1% | 42.6% |

## All samples (n = 228)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 48.2% | 39.0% to 57.9% | 70.6% |
| Macro-F1 | 33.1% | 26.8% to 39.3% | 27.6% |
| Balanced accuracy | 38.4% | 32.1% to 44.4% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 64 | 91 | 6 | 0 | 161 |
| Not feasible | 11 | 46 | 4 | 0 | 61 |
| Cannot be decided | 3 | 3 | 0 | 0 | 6 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 161 | 82.1% | 39.8% | 53.6% |
| Not feasible | 61 | 32.9% | 75.4% | 45.8% |
| Cannot be decided | 6 | 0.0% | 0.0% | 0.0% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| up | 93 | 44.1% | 41 / 49 / 3 / 0 |
| down | 87 | 64.4% | 24 / 59 / 4 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Feasible | 113 | 45.1% | 51 / 59 / 3 / 0 |
| Not feasible | 61 | 75.4% | 11 / 46 / 4 / 0 |
| Cannot be decided | 6 | 0.0% | 3 / 3 / 0 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 61 | 75.4% | 11 / 46 / 4 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 77 | 70.1% | 20 / 57 / 0 / 0 |
| 1.1-1.25 | 32 | 43.8% | 14 / 16 / 2 / 0 |
| 1.25-1.5 | 1 | 100.0% | 0 / 1 / 0 / 0 |
| 1.5-2 | 15 | 46.7% | 7 / 4 / 4 / 0 |
| >=2 (easiest) | 49 | 42.9% | 21 / 27 / 1 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 130 | 50.8% | 51 / 74 / 5 / 0 |
| 1 | 28 | 64.3% | 6 / 20 / 2 / 0 |
| 2 | 22 | 59.1% | 8 / 14 / 0 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| none | 130 | 50.8% | 51 / 74 / 5 / 0 |
| structure | 45 | 64.4% | 15 / 30 / 0 / 0 |
| ambiguity | 27 | 55.6% | 7 / 18 / 2 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| none | 130 | 50.8% | 51 / 74 / 5 / 0 |
| g_grid | 33 | 63.6% | 9 / 24 / 0 / 0 |
| g_run_conflict | 27 | 55.6% | 7 / 18 / 2 / 0 |
| g_seeds | 12 | 66.7% | 6 / 6 / 0 / 0 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Medium | 197 | 48.2% | 71 / 124 / 2 / 0 |
| High | 23 | 65.2% | 7 / 16 / 0 / 0 |
| Low | 8 | 0.0% | 0 / 0 / 8 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 228 | 48.2% | 78 / 140 / 10 / 0 |

## Papers with the lowest accuracy (of 48)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2502.11079 | 5 | 0.0% | 0 / 0 / 5 / 0 |
| 2503.14505 | 5 | 0.0% | 0 / 4 / 1 / 0 |
| 2509.07295 | 5 | 0.0% | 0 / 5 / 0 / 0 |
| 2509.25162 | 5 | 0.0% | 0 / 5 / 0 / 0 |
| 2510.20683 | 5 | 0.0% | 0 / 5 / 0 / 0 |
| 2602.04940 | 5 | 0.0% | 0 / 5 / 0 / 0 |
| 2605.28678 | 5 | 0.0% | 0 / 2 / 3 / 0 |
| 2506.10972 | 1 | 0.0% | 0 / 1 / 0 / 0 |
| 2501.19393 | 5 | 20.0% | 1 / 4 / 0 / 0 |
| 2509.21144 | 5 | 20.0% | 3 / 2 / 0 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 153 | 132 | 45.5% | 46.2% | 2.40x |
| original | 48 | 44 | 31.8% | 47.7% | 2.09x |

## Usage

Prompt tokens 4,329,254; completion tokens 77,777 (reasoning 0); median latency 6.1 s; finish reasons {'stop': 228}; truncated or empty 0.
