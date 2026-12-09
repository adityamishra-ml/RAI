# Reasoning factors: runs/gpt56-sol-oracle-anchor/

Model: gpt-5.6-sol

Scored samples 414 (result rows 414; annotated 414, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 404 | 18.3% | 40.5% | 57.7% | 1.00x |
| g_grid | 45 | 48.9% | 22.7% | 11.1% | 1.00x |
| g_grid+g_seeds | 2 | 0.0% | - | 0.0% | - |
| g_seeds | 27 | 14.8% | 0.0% | 0.0% | 1.12x |
| no seeds/grid | 251 | 17.1% | 53.5% | 60.6% | 1.00x |
| original | 79 | 6.3% | 40.0% | 96.2% | 10.00x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| not stated | 3 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 145 | 143 | 76.9% | 59.4% | 1.64x | 0.91x | 4.2% | 18.9% |
| original | 79 | 79 | 94.9% | 94.9% | 1.00x | 1.00x | 5.1% | 0.0% |
| perturbed, gold F | 70 | 70 | 84.3% | 61.4% | 1.57x | 1.05x | 5.7% | 10.0% |
| perturbed, gold NF | 75 | 73 | 69.9% | 57.5% | 1.75x | 0.78x | 2.7% | 27.4% |
| perturbed, GPU up | 0 | 0 | - | - | - | - | - | - |
| perturbed, GPU down | 71 | 69 | 76.8% | 58.0% | 1.64x | 0.96x | 7.2% | 15.9% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| below_floor | 9 | 0 | 0 | 9 | 0 |
| proven_ok | 317 | 315 | 0 | 2 | 0 |
| unknown | 88 | 48 | 13 | 27 | 0 |

- Memory proven to fit, model says it **exceeds**: 0.6% (exceeds or may exceed: 0.6%; says it fits: 99.4%)
- Memory below the floor, model flags memory: 100.0%

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 185 | 14 | 1 | 1 | 0 |
| time | 16 | 81 | 6 | 34 | 0 |
| memory | 0 | 0 | 7 | 2 | 0 |
| ambiguous | 46 | 21 | 0 | 0 | 0 |

- Gold Not feasible, model blames the right constraint: 84.9% (n = 146)
- Gold Feasible, model's numbers break nothing: 92.0% (n = 201); false time 7.5%, false memory 1.0%
- Verdict follows from the model's own numbers: 98.5% (n = 396, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 18 (11 on gold-U samples, 7 on gold {'Feasible': 5, 'Not feasible': 2}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 7 | 3 | 0 | 3 | 1 |
| justified (gold is U) | 11 | 11 | 0 | 0 | 0 |

- Gold 'Cannot be decided' (n = 67): answered U 16.4%; names the conflict 22.4%; both 16.4%
- Ambiguity-perturbed samples (n = 155): model notices the conflict 20.0%; by its verdict: Feasible 16.2% (n = 74), Not feasible 8.8% (n = 68), Cannot be decided 100.0% (n = 13)
- Samples without an ambiguity perturbation where the model still claims a conflict: 2.3% (false-alarm baseline for the keyword match)
