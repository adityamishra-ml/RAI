# Reasoning factors: runs/gpt56-sol

Model: gpt-5.6-sol

Scored samples 335 (result rows 335; annotated 335, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 325 | 26.2% | 32.9% | 48.6% | 1.43x |
| g_grid | 45 | 62.2% | 25.0% | 15.6% | 1.00x |
| g_grid+g_seeds | 2 | 100.0% | 100.0% | 100.0% | 1.00x |
| g_seeds | 27 | 25.9% | 42.9% | 11.1% | 1.00x |
| no seeds/grid | 251 | 19.1% | 33.3% | 58.2% | 4.00x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| multiplicative | 2 |
| not stated | 1 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 145 | 143 | 58.7% | 38.5% | 2.47x | 1.16x | 18.2% | 23.1% |
| original | 0 | 0 | - | - | - | - | - | - |
| perturbed, gold F | 70 | 70 | 70.0% | 51.4% | 1.95x | 1.91x | 30.0% | 0.0% |
| perturbed, gold NF | 75 | 73 | 47.9% | 26.0% | 3.30x | 0.41x | 6.8% | 45.2% |
| perturbed, GPU up | 0 | 0 | - | - | - | - | - | - |
| perturbed, GPU down | 71 | 69 | 62.3% | 34.8% | 3.17x | 1.11x | 10.1% | 27.5% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| below_floor | 9 | 0 | 0 | 9 | 0 |
| proven_ok | 238 | 185 | 5 | 48 | 0 |
| unknown | 88 | 29 | 15 | 44 | 0 |

- Memory proven to fit, model says it **exceeds**: 20.2% (exceeds or may exceed: 22.3%; says it fits: 77.7%)
- Memory below the floor, model flags memory: 100.0%

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 88 | 5 | 19 | 10 | 0 |
| time | 18 | 54 | 10 | 55 | 0 |
| memory | 0 | 0 | 8 | 1 | 0 |
| ambiguous | 34 | 15 | 8 | 10 | 0 |

- Gold Not feasible, model blames the right constraint: 80.8% (n = 146)
- Gold Feasible, model's numbers break nothing: 72.1% (n = 122); false time 12.3%, false memory 23.8%
- Verdict follows from the model's own numbers: 99.7% (n = 294, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 41 (18 on gold-U samples, 23 on gold {'Not feasible': 12, 'Feasible': 11}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 23 | 5 | 1 | 11 | 6 |
| justified (gold is U) | 18 | 5 | 0 | 7 | 6 |

- Gold 'Cannot be decided' (n = 67): answered U 26.9%; names the conflict 14.9%; both 7.5%
- Ambiguity-perturbed samples (n = 155): model notices the conflict 22.6%; by its verdict: Feasible 25.0% (n = 40), Not feasible 16.9% (n = 89), Cannot be decided 38.5% (n = 26)
- Samples without an ambiguity perturbation where the model still claims a conflict: 1.7% (false-alarm baseline for the keyword match)
