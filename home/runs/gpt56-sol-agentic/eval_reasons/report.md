# Reasoning factors: runs/gpt56-sol-agentic/

Model: gpt-5.6-sol

Scored samples 414 (result rows 414; annotated 414, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 404 | 19.1% | 39.0% | 59.7% | 1.43x |
| g_grid | 45 | 64.4% | 41.4% | 26.7% | 1.00x |
| g_grid+g_seeds | 2 | 50.0% | 0.0% | 0.0% | 0.19x |
| g_seeds | 27 | 22.2% | 33.3% | 7.4% | 1.63x |
| no seeds/grid | 251 | 15.1% | 42.1% | 60.2% | 2.45x |
| original | 79 | 3.8% | 0.0% | 96.2% | 7.00x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| not stated | 2 |
| other | 1 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 145 | 140 | 62.1% | 38.6% | 2.41x | 1.10x | 16.4% | 21.4% |
| original | 79 | 75 | 29.3% | 66.7% | 1.60x | 1.06x | 46.7% | 24.0% |
| perturbed, gold F | 70 | 69 | 65.2% | 44.9% | 2.11x | 1.76x | 30.4% | 4.3% |
| perturbed, gold NF | 75 | 71 | 59.2% | 32.4% | 2.70x | 0.62x | 2.8% | 38.0% |
| perturbed, GPU up | 0 | 0 | - | - | - | - | - | - |
| perturbed, GPU down | 71 | 70 | 64.3% | 32.9% | 2.88x | 1.02x | 11.4% | 24.3% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| below_floor | 9 | 0 | 0 | 9 | 0 |
| proven_ok | 317 | 233 | 17 | 63 | 4 |
| unknown | 88 | 32 | 11 | 42 | 3 |

- Memory proven to fit, model says it **exceeds**: 19.9% (exceeds or may exceed: 25.2%; says it fits: 73.5%)
- Memory below the floor, model flags memory: 100.0%

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 116 | 30 | 34 | 19 | 2 |
| time | 17 | 57 | 5 | 55 | 3 |
| memory | 0 | 0 | 7 | 2 | 0 |
| ambiguous | 34 | 11 | 12 | 8 | 2 |

- Gold Not feasible, model blames the right constraint: 84.6% (n = 143)
- Gold Feasible, model's numbers break nothing: 58.3% (n = 199); false time 24.6%, false memory 26.6%
- Verdict follows from the model's own numbers: 99.2% (n = 359, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 48 (23 on gold-U samples, 25 on gold {'Feasible': 17, 'Not feasible': 8}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 25 | 4 | 0 | 11 | 10 |
| justified (gold is U) | 23 | 8 | 1 | 9 | 5 |

- Gold 'Cannot be decided' (n = 67): answered U 34.3%; names the conflict 16.4%; both 11.9%
- Ambiguity-perturbed samples (n = 155): model notices the conflict 16.1%; by its verdict: Feasible 10.8% (n = 37), Not feasible 10.3% (n = 87), Cannot be decided 44.4% (n = 27)
- Samples without an ambiguity perturbation where the model still claims a conflict: 3.1% (false-alarm baseline for the keyword match)
