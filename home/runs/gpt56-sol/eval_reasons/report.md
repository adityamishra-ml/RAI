# Reasoning factors: runs/gpt56-sol

Model: gpt-5.6-sol

Scored samples 414 (result rows 414; annotated 414, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 404 | 23.3% | 35.1% | 57.2% | 1.84x |
| g_grid | 45 | 57.8% | 30.8% | 17.8% | 1.00x |
| g_grid+g_seeds | 2 | 50.0% | 100.0% | 50.0% | 1.00x |
| g_seeds | 27 | 25.9% | 42.9% | 11.1% | 1.67x |
| no seeds/grid | 251 | 21.5% | 35.2% | 57.4% | 5.00x |
| original | 79 | 7.6% | 33.3% | 94.9% | 3.46x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| not stated | 2 |
| multiplicative | 1 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 145 | 140 | 60.0% | 37.1% | 2.50x | 1.26x | 19.3% | 20.7% |
| original | 79 | 78 | 28.2% | 64.1% | 1.66x | 1.24x | 48.7% | 23.1% |
| perturbed, gold F | 70 | 70 | 68.6% | 40.0% | 2.23x | 2.15x | 30.0% | 1.4% |
| perturbed, gold NF | 75 | 70 | 51.4% | 34.3% | 3.35x | 0.56x | 8.6% | 40.0% |
| perturbed, GPU up | 0 | 0 | - | - | - | - | - | - |
| perturbed, GPU down | 71 | 66 | 62.1% | 34.8% | 3.01x | 0.87x | 10.6% | 27.3% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| below_floor | 9 | 0 | 0 | 9 | 0 |
| proven_ok | 317 | 246 | 11 | 60 | 0 |
| unknown | 88 | 28 | 13 | 47 | 0 |

- Memory proven to fit, model says it **exceeds**: 18.9% (exceeds or may exceed: 22.4%; says it fits: 77.6%)
- Memory below the floor, model flags memory: 100.0%

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 120 | 33 | 27 | 21 | 0 |
| time | 14 | 58 | 11 | 54 | 0 |
| memory | 0 | 0 | 6 | 3 | 0 |
| ambiguous | 34 | 15 | 7 | 11 | 0 |

- Gold Not feasible, model blames the right constraint: 82.9% (n = 146)
- Gold Feasible, model's numbers break nothing: 59.7% (n = 201); false time 26.9%, false memory 23.9%
- Verdict follows from the model's own numbers: 99.2% (n = 360, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 54 (21 on gold-U samples, 33 on gold {'Feasible': 20, 'Not feasible': 13}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 33 | 6 | 2 | 16 | 9 |
| justified (gold is U) | 21 | 10 | 0 | 8 | 3 |

- Gold 'Cannot be decided' (n = 67): answered U 31.3%; names the conflict 20.9%; both 14.9%
- Ambiguity-perturbed samples (n = 155): model notices the conflict 23.9%; by its verdict: Feasible 17.9% (n = 39), Not feasible 16.9% (n = 83), Cannot be decided 48.5% (n = 33)
- Samples without an ambiguity perturbation where the model still claims a conflict: 1.5% (false-alarm baseline for the keyword match)
