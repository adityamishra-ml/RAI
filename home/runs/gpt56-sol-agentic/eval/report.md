# Evaluation: runs/gpt56-sol-agentic/

Model: gpt-5.6-sol

Result rows 414 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 414: scored 414, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 64.8% | 59.5% to 70.0% | 36.4% |
| Macro-F1 | 59.0% | 53.9% to 64.0% | 17.8% |
| Balanced accuracy | 58.8% | 54.1% to 63.8% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 74 | 24 | 24 | 0 | 122 |
| Not feasible | 8 | 121 | 17 | 0 | 146 |
| Cannot be decided | 13 | 32 | 22 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 77.9% | 60.7% | 68.2% |
| Not feasible | 146 | 68.4% | 82.9% | 74.9% |
| Cannot be decided | 67 | 34.9% | 32.8% | 33.8% |

## Original samples (n = 79)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 35.4% | 25.3% to 46.8% | 100.0% |
| Macro-F1 | 52.3% | 40.4% to 63.8% | 100.0% |
| Balanced accuracy | 35.4% | 25.3% to 46.8% | 100.0% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 28 | 47 | 4 | 0 | 79 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 79 | 100.0% | 35.4% | 52.3% |

## All samples (n = 414)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 59.2% | 53.8% to 64.5% | 48.6% |
| Macro-F1 | 53.7% | 48.7% to 58.6% | 21.8% |
| Balanced accuracy | 55.5% | 51.0% to 60.3% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 102 | 71 | 28 | 0 | 201 |
| Not feasible | 8 | 121 | 17 | 0 | 146 |
| Cannot be decided | 13 | 32 | 22 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 201 | 82.9% | 50.7% | 63.0% |
| Not feasible | 146 | 54.0% | 82.9% | 65.4% |
| Cannot be decided | 67 | 32.8% | 32.8% | 32.8% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| same | 197 | 56.9% | 52 / 95 / 50 / 0 |
| down | 138 | 76.1% | 43 / 82 / 13 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Not feasible | 146 | 82.9% | 8 / 121 / 17 / 0 |
| Feasible | 122 | 60.7% | 74 / 24 / 24 / 0 |
| Cannot be decided | 67 | 32.8% | 13 / 32 / 22 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 137 | 81.8% | 8 / 112 / 17 / 0 |
| memory | 9 | 100.0% | 0 / 9 / 0 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 17 | 52.9% | 4 / 9 / 4 / 0 |
| 1.1-1.25 | 16 | 50.0% | 8 / 5 / 3 / 0 |
| 1.25-1.5 | 37 | 70.3% | 6 / 24 / 7 / 0 |
| 1.5-2 | 56 | 76.8% | 15 / 32 / 9 / 0 |
| >=2 (easiest) | 133 | 75.2% | 49 / 66 / 18 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 84 | 77.4% | 33 / 43 / 8 / 0 |
| 1 | 141 | 58.2% | 38 / 64 / 39 / 0 |
| 2 | 66 | 57.6% | 18 / 40 / 8 / 0 |
| 3 | 31 | 77.4% | 4 / 24 / 3 / 0 |
| 4 | 13 | 61.5% | 2 / 6 / 5 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ambiguity | 166 | 58.4% | 36 / 88 / 42 / 0 |
| pipeline | 112 | 67.0% | 31 / 62 / 19 / 0 |
| distractor | 102 | 65.7% | 22 / 65 / 15 / 0 |
| none | 84 | 77.4% | 33 / 43 / 8 / 0 |
| workload | 30 | 63.3% | 4 / 21 / 5 / 0 |
| trap | 8 | 50.0% | 1 / 4 / 3 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| g_run_conflict | 110 | 56.4% | 31 / 61 / 18 / 0 |
| none | 84 | 77.4% | 33 / 43 / 8 / 0 |
| d_llm | 69 | 59.4% | 12 / 46 / 11 / 0 |
| g_grid | 48 | 62.5% | 14 / 24 / 10 / 0 |
| d_lr | 33 | 78.8% | 10 / 19 / 4 / 0 |
| g_seeds | 30 | 73.3% | 9 / 18 / 3 / 0 |
| v_epochs | 24 | 58.3% | 1 / 10 / 13 / 0 |
| g_cv | 22 | 63.6% | 7 / 11 / 4 / 0 |
| k_epochs | 15 | 73.3% | 1 / 12 / 2 / 0 |
| a_epochs_conflict | 13 | 84.6% | 3 / 7 / 3 / 0 |
| t_data | 8 | 50.0% | 1 / 4 / 3 / 0 |
| v_steps | 8 | 62.5% | 1 / 2 / 5 / 0 |
| v_batch | 7 | 42.9% | 0 / 4 / 3 / 0 |
| k_data | 6 | 33.3% | 1 / 3 / 2 / 0 |
| k_steps | 5 | 60.0% | 2 / 2 / 1 / 0 |
| p_full_lora | 5 | 40.0% | 0 / 3 / 2 / 0 |
| a_steps_conflict | 4 | 50.0% | 0 / 4 / 0 / 0 |
| p_scratch | 4 | 100.0% | 1 / 3 / 0 / 0 |
| k_res | 3 | 100.0% | 0 / 3 / 0 / 0 |
| p_shard_ddp | 3 | 100.0% | 0 / 3 / 0 / 0 |
| k_batch | 1 | 0.0% | 0 / 1 / 0 / 0 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| High | 207 | 54.6% | 3 / 163 / 41 / 0 |
| Medium | 206 | 63.6% | 120 / 61 / 25 / 0 |
| Low | 1 | 100.0% | 0 / 0 / 1 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 414 | 59.2% | 123 / 224 / 67 / 0 |

## Papers with the lowest accuracy (of 96)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2511.19269 | 5 | 0.0% | 0 / 3 / 2 / 0 |
| 2605.02772 | 3 | 0.0% | 0 / 3 / 0 / 0 |
| 2503.14505 | 2 | 0.0% | 0 / 1 / 1 / 0 |
| 2509.22622 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2512.08503 | 1 | 0.0% | 0 / 0 / 1 / 0 |
| 2609.36056 | 1 | 0.0% | 0 / 0 / 1 / 0 |
| 2508.00518 | 5 | 20.0% | 0 / 1 / 4 / 0 |
| 2604.09497 | 5 | 20.0% | 0 / 0 / 5 / 0 |
| 2506.19852 | 9 | 22.2% | 1 / 7 / 1 / 0 |
| 2512.14722 | 4 | 25.0% | 0 / 4 / 0 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 145 | 140 | 60.7% | 46.4% | 2.35x |
| original | 79 | 79 | 32.9% | 65.8% | 1.67x |

## Usage

Prompt tokens 9,169,197; completion tokens 1,543,317 (reasoning 1,354,566); median latency 49.4 s; finish reasons {'stop': 414}; truncated or empty 0.
