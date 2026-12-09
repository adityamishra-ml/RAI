# Reasoning factors: runs/claude-opus-5-5

Model: claude-opus-5-5

Scored samples 335 (result rows 335; annotated 335, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 325 | 44.3% | 41.0% | 48.3% | 1.05x |
| g_grid | 45 | 97.8% | 43.2% | 42.2% | 1.00x |
| g_grid+g_seeds | 2 | 100.0% | 50.0% | 50.0% | 0.65x |
| g_seeds | 27 | 25.9% | 57.1% | 14.8% | 1.00x |
| no seeds/grid | 251 | 36.3% | 38.5% | 53.0% | 2.50x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| other | 1 |
| multiplicative | 1 |
| additive | 1 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 145 | 143 | 67.1% | 49.0% | 2.09x | 0.68x | 4.9% | 28.0% |
| original | 0 | 0 | - | - | - | - | - | - |
| perturbed, gold F | 70 | 70 | 85.7% | 60.0% | 1.64x | 0.89x | 8.6% | 5.7% |
| perturbed, gold NF | 75 | 73 | 49.3% | 38.4% | 2.72x | 0.43x | 1.4% | 49.3% |
| perturbed, GPU up | 0 | 0 | - | - | - | - | - | - |
| perturbed, GPU down | 71 | 69 | 62.3% | 43.5% | 2.32x | 0.49x | 2.9% | 34.8% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| below_floor | 9 | 0 | 0 | 9 | 0 |
| proven_ok | 238 | 226 | 2 | 10 | 0 |
| unknown | 88 | 60 | 4 | 24 | 0 |

- Memory proven to fit, model says it **exceeds**: 4.2% (exceeds or may exceed: 5.0%; says it fits: 95.0%)
- Memory below the floor, model flags memory: 100.0%

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 114 | 4 | 3 | 1 | 0 |
| time | 17 | 93 | 7 | 20 | 0 |
| memory | 0 | 0 | 8 | 1 | 0 |
| ambiguous | 45 | 13 | 7 | 2 | 0 |

- Gold Not feasible, model blames the right constraint: 83.6% (n = 146)
- Gold Feasible, model's numbers break nothing: 93.4% (n = 122); false time 4.1%, false memory 3.3%
- Verdict follows from the model's own numbers: 98.4% (n = 306, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 29 (21 on gold-U samples, 8 on gold {'Feasible': 3, 'Not feasible': 5}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 8 | 3 | 0 | 3 | 2 |
| justified (gold is U) | 21 | 12 | 0 | 6 | 3 |

- Gold 'Cannot be decided' (n = 67): answered U 31.3%; names the conflict 32.8%; both 17.9%
- Ambiguity-perturbed samples (n = 155): model notices the conflict 39.4%; by its verdict: Feasible 39.6% (n = 53), Not feasible 33.3% (n = 75), Cannot be decided 55.6% (n = 27)
- Samples without an ambiguity perturbation where the model still claims a conflict: 0.6% (false-alarm baseline for the keyword match)
