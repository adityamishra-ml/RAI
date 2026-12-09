# Evaluation: runs/gpt56-sol-agentic/

Model: gpt-5.6-sol

Result rows 335 (error rows 0, duplicate answers 0, errored and never answered 0).
Annotated samples 335: scored 335, missing an answer 0; stale answers ignored 0.
Unparsed answers count as wrong.

## Perturbed samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 66.9% | 61.9% to 71.6% | 36.4% |
| Macro-F1 | 59.4% | 53.9% to 64.5% | 17.8% |
| Balanced accuracy | 59.4% | 54.6% to 64.2% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 76 | 32 | 14 | 0 | 122 |
| Not feasible | 6 | 130 | 10 | 0 | 146 |
| Cannot be decided | 17 | 32 | 18 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 76.8% | 62.3% | 68.8% |
| Not feasible | 146 | 67.0% | 89.0% | 76.5% |
| Cannot be decided | 67 | 42.9% | 26.9% | 33.0% |

## All samples (n = 335)

| metric | model | 95% CI (papers resampled) | always 'Feasible' |
|---|---|---|---|
| Accuracy | 66.9% | 61.9% to 71.6% | 36.4% |
| Macro-F1 | 59.4% | 53.9% to 64.5% | 17.8% |
| Balanced accuracy | 59.4% | 54.6% to 64.2% | 33.3% |
| Unparsed | 0.0% |  |  |

Confusion matrix (rows = gold, columns = predicted):

| gold \ pred | F | NF | U | ? | n |
|---|---|---|---|---|---|
| Feasible | 76 | 32 | 14 | 0 | 122 |
| Not feasible | 6 | 130 | 10 | 0 | 146 |
| Cannot be decided | 17 | 32 | 18 | 0 | 67 |

Per class:

| class | support | precision | recall | F1 |
|---|---|---|---|---|
| Feasible | 122 | 76.8% | 62.3% | 68.8% |
| Not feasible | 146 | 67.0% | 89.0% | 76.5% |
| Cannot be decided | 67 | 42.9% | 26.9% | 33.0% |

## GPU direction (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| same | 197 | 59.9% | 59 / 104 / 34 / 0 |
| down | 138 | 76.8% | 40 / 90 / 8 / 0 |

## Gold label (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Not feasible | 146 | 89.0% | 6 / 130 / 10 / 0 |
| Feasible | 122 | 62.3% | 76 / 32 / 14 / 0 |
| Cannot be decided | 67 | 26.9% | 17 / 32 / 18 / 0 |

## Why it is Not feasible (perturbed, gold NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| time | 137 | 88.3% | 6 / 121 / 10 / 0 |
| memory | 9 | 100.0% | 0 / 9 / 0 / 0 |

## Difficulty: margin to the decision boundary (perturbed, F and time-NF)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 1.0-1.1 (hardest) | 17 | 76.5% | 2 / 13 / 2 / 0 |
| 1.1-1.25 | 16 | 56.2% | 9 / 5 / 2 / 0 |
| 1.25-1.5 | 37 | 81.1% | 7 / 28 / 2 / 0 |
| 1.5-2 | 56 | 75.0% | 13 / 35 / 8 / 0 |
| >=2 (easiest) | 133 | 77.4% | 51 / 72 / 10 / 0 |

## Number of text perturbations (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 0 | 84 | 76.2% | 31 / 50 / 3 / 0 |
| 1 | 141 | 60.3% | 43 / 69 / 29 / 0 |
| 2 | 66 | 63.6% | 18 / 45 / 3 / 0 |
| 3 | 31 | 77.4% | 5 / 23 / 3 / 0 |
| 4 | 13 | 69.2% | 2 / 7 / 4 / 0 |

## Perturbation category (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ambiguity | 166 | 57.8% | 41 / 95 / 30 / 0 |
| pipeline | 112 | 75.0% | 29 / 71 / 12 / 0 |
| distractor | 102 | 68.6% | 25 / 64 / 13 / 0 |
| none | 84 | 76.2% | 31 / 50 / 3 / 0 |
| workload | 30 | 76.7% | 6 / 22 / 2 / 0 |
| trap | 8 | 50.0% | 1 / 4 / 3 / 0 |

## Perturbation id (perturbed)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| g_run_conflict | 110 | 54.5% | 35 / 63 / 12 / 0 |
| none | 84 | 76.2% | 31 / 50 / 3 / 0 |
| d_llm | 69 | 63.8% | 14 / 44 / 11 / 0 |
| g_grid | 48 | 72.9% | 13 / 30 / 5 / 0 |
| d_lr | 33 | 78.8% | 11 / 20 / 2 / 0 |
| g_seeds | 30 | 83.3% | 7 / 21 / 2 / 0 |
| v_epochs | 24 | 54.2% | 1 / 14 / 9 / 0 |
| g_cv | 22 | 63.6% | 7 / 11 / 4 / 0 |
| k_epochs | 15 | 86.7% | 3 / 12 / 0 / 0 |
| a_epochs_conflict | 13 | 92.3% | 4 / 7 / 2 / 0 |
| t_data | 8 | 50.0% | 1 / 4 / 3 / 0 |
| v_steps | 8 | 75.0% | 1 / 3 / 4 / 0 |
| v_batch | 7 | 42.9% | 0 / 4 / 3 / 0 |
| k_data | 6 | 66.7% | 1 / 4 / 1 / 0 |
| k_steps | 5 | 60.0% | 2 / 2 / 1 / 0 |
| p_full_lora | 5 | 60.0% | 1 / 3 / 1 / 0 |
| a_steps_conflict | 4 | 50.0% | 0 / 4 / 0 / 0 |
| p_scratch | 4 | 100.0% | 1 / 3 / 0 / 0 |
| k_res | 3 | 100.0% | 0 / 3 / 0 / 0 |
| p_shard_ddp | 3 | 100.0% | 0 / 3 / 0 / 0 |
| k_batch | 1 | 0.0% | 0 / 1 / 0 / 0 |

## Stated confidence (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| Medium | 176 | 61.9% | 95 / 60 / 21 / 0 |
| High | 159 | 72.3% | 4 / 134 / 21 / 0 |

## Verdict parse status (all samples)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| ok | 335 | 66.9% | 99 / 194 / 42 / 0 |

## Papers with the lowest accuracy (of 95)

| group | n | accuracy | pred F / NF / U / ? |
|---|---|---|---|
| 2503.14505 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2509.22622 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2605.02772 | 2 | 0.0% | 0 / 2 / 0 / 0 |
| 2609.36056 | 1 | 0.0% | 0 / 0 / 1 / 0 |
| 2511.19269 | 4 | 25.0% | 1 / 3 / 0 / 0 |
| 2604.18258 | 4 | 25.0% | 0 / 4 / 0 / 0 |
| 2605.06660 | 4 | 25.0% | 1 / 1 / 2 / 0 |
| 2410.16006 | 3 | 33.3% | 0 / 3 / 0 / 0 |
| 2510.03308 | 3 | 33.3% | 0 / 0 / 3 / 0 |
| 2510.20683 | 3 | 33.3% | 1 / 2 / 0 / 0 |

## Time estimate vs gold time

| split | with gold time | estimate parsed | range overlaps gold | within 2x | median factor off |
|---|---|---|---|---|---|
| perturbed | 145 | 143 | 62.2% | 42.7% | 2.19x |
| original | 0 | 0 | - | - | - |

## Usage

Prompt tokens 7,197,124; completion tokens 589,350 (reasoning 495,109); median latency 23.6 s; finish reasons {'stop': 335}; truncated or empty 0.
