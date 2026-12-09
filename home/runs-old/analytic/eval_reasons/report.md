# Reasoning factors: runs/analytic

Model: analytical-estimator

Scored samples 335 (result rows 335; annotated 335, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 325 | 1.8% | 33.3% | 50.8% | 1.51x |
| g_grid | 45 | 4.4% | 0.0% | 2.2% | 1.51x |
| g_grid+g_seeds | 2 | 0.0% | - | 0.0% | - |
| g_seeds | 27 | 0.0% | - | 0.0% | - |
| no seeds/grid | 251 | 1.6% | 50.0% | 65.3% | 3.16x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| not stated | 3 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 145 | 88 | 10.2% | 6.8% | 498.08x | 0.00x | 4.5% | 85.2% |
| original | 0 | 0 | - | - | - | - | - | - |
| perturbed, gold F | 70 | 38 | 15.8% | 5.3% | 212.23x | 0.00x | 7.9% | 76.3% |
| perturbed, gold NF | 75 | 50 | 6.0% | 8.0% | 1150.53x | 0.00x | 2.0% | 92.0% |
| perturbed, GPU up | 0 | 0 | - | - | - | - | - | - |
| perturbed, GPU down | 71 | 44 | 6.8% | 4.5% | 756.12x | 0.00x | 6.8% | 86.4% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| below_floor | 9 | 0 | 0 | 9 | 0 |
| proven_ok | 238 | 132 | 0 | 28 | 78 |
| unknown | 88 | 45 | 0 | 35 | 8 |

- Memory proven to fit, model says it **exceeds**: 11.8% (exceeds or may exceed: 11.8%; says it fits: 55.5%)
- Memory below the floor, model flags memory: 100.0%

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 69 | 3 | 11 | 0 | 39 |
| time | 65 | 5 | 28 | 10 | 29 |
| memory | 0 | 0 | 8 | 1 | 0 |
| ambiguous | 35 | 0 | 13 | 1 | 18 |

- Gold Not feasible, model blames the right constraint: 20.5% (n = 117)
- Gold Feasible, model's numbers break nothing: 83.1% (n = 83); false time 3.6%, false memory 13.3%
- Verdict follows from the model's own numbers: 98.4% (n = 245, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 4 (2 on gold-U samples, 2 on gold {'Not feasible': 2}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 2 | 0 | 0 | 0 | 2 |
| justified (gold is U) | 2 | 0 | 0 | 0 | 2 |

- Gold 'Cannot be decided' (n = 67): answered U 3.0%; names the conflict 0.0%; both 0.0%
- Ambiguity-perturbed samples (n = 155): model notices the conflict 0.0%; by its verdict: Feasible 0.0% (n = 113), Not feasible 0.0% (n = 38), Cannot be decided 0.0% (n = 4)
- Samples without an ambiguity perturbation where the model still claims a conflict: 0.0% (false-alarm baseline for the keyword match)
