# Reasoning factors: runs/gpt54

Model: gpt-5.4

Scored samples 414 (result rows 414; annotated 414, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 404 | 28.5% | 38.3% | 60.9% | 1.00x |
| g_grid | 45 | 77.8% | 34.3% | 28.9% | 1.00x |
| g_grid+g_seeds | 2 | 0.0% | - | 0.0% | - |
| g_seeds | 27 | 55.6% | 46.7% | 25.9% | 1.00x |
| no seeds/grid | 251 | 23.5% | 37.3% | 59.8% | 1.78x |
| original | 79 | 7.6% | 50.0% | 96.2% | 1.41x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| not stated | 2 |
| multiplicative | 1 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 145 | 144 | 51.4% | 29.9% | 2.80x | 1.20x | 30.6% | 18.1% |
| original | 79 | 79 | 15.2% | 40.5% | 2.13x | 1.89x | 63.3% | 21.5% |
| perturbed, gold F | 70 | 70 | 38.6% | 22.9% | 3.08x | 2.75x | 60.0% | 1.4% |
| perturbed, gold NF | 75 | 74 | 63.5% | 36.5% | 2.65x | 0.42x | 2.7% | 33.8% |
| perturbed, GPU up | 0 | 0 | - | - | - | - | - | - |
| perturbed, GPU down | 71 | 71 | 56.3% | 19.7% | 3.34x | 0.65x | 21.1% | 22.5% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| below_floor | 9 | 3 | 1 | 5 | 0 |
| proven_ok | 317 | 262 | 9 | 46 | 0 |
| unknown | 88 | 48 | 6 | 34 | 0 |

- Memory proven to fit, model says it **exceeds**: 14.5% (exceeds or may exceed: 17.4%; says it fits: 82.6%)
- Memory below the floor, model flags memory: 66.7%

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 105 | 61 | 6 | 29 | 0 |
| time | 18 | 75 | 3 | 41 | 0 |
| memory | 2 | 1 | 1 | 5 | 0 |
| ambiguous | 29 | 22 | 4 | 12 | 0 |

- Gold Not feasible, model blames the right constraint: 83.6% (n = 146)
- Gold Feasible, model's numbers break nothing: 52.2% (n = 201); false time 44.8%, false memory 17.4%
- Verdict follows from the model's own numbers: 94.2% (n = 414, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 0 (0 on gold-U samples, 0 on gold {}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 0 | 0 | 0 | 0 | 0 |
| justified (gold is U) | 0 | 0 | 0 | 0 | 0 |

- Gold 'Cannot be decided' (n = 67): answered U 0.0%; names the conflict 3.0%; both 0.0%
- Ambiguity-perturbed samples (n = 155): model notices the conflict 5.8%; by its verdict: Feasible 4.4% (n = 45), Not feasible 6.4% (n = 110)
- Samples without an ambiguity perturbation where the model still claims a conflict: 0.8% (false-alarm baseline for the keyword match)
