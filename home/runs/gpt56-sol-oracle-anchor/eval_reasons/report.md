# Reasoning factors: runs/gpt56-sol-oracle-anchor/

Model: gpt-5.6-sol

Scored samples 335 (result rows 335; annotated 335, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 325 | 22.5% | 41.1% | 48.6% | 1.00x |
| g_grid | 45 | 46.7% | 19.0% | 8.9% | 1.00x |
| g_grid+g_seeds | 2 | 50.0% | 0.0% | 0.0% | 0.33x |
| g_seeds | 27 | 18.5% | 20.0% | 3.7% | 0.33x |
| no seeds/grid | 251 | 18.3% | 54.3% | 61.0% | 1.00x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| not stated | 2 |
| other | 1 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 145 | 143 | 73.4% | 53.8% | 1.80x | 0.87x | 3.5% | 23.1% |
| original | 0 | 0 | - | - | - | - | - | - |
| perturbed, gold F | 70 | 70 | 80.0% | 61.4% | 1.56x | 0.99x | 4.3% | 15.7% |
| perturbed, gold NF | 75 | 73 | 67.1% | 46.6% | 2.12x | 0.60x | 2.7% | 30.1% |
| perturbed, GPU up | 0 | 0 | - | - | - | - | - | - |
| perturbed, GPU down | 71 | 69 | 75.4% | 52.2% | 1.84x | 0.85x | 5.8% | 18.8% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| below_floor | 9 | 0 | 0 | 9 | 0 |
| proven_ok | 238 | 238 | 0 | 0 | 0 |
| unknown | 88 | 46 | 11 | 31 | 0 |

- Memory proven to fit, model says it **exceeds**: 0.0% (exceeds or may exceed: 0.0%; says it fits: 100.0%)
- Memory below the floor, model flags memory: 100.0%

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 121 | 1 | 0 | 0 | 0 |
| time | 16 | 79 | 6 | 36 | 0 |
| memory | 0 | 0 | 7 | 2 | 0 |
| ambiguous | 47 | 20 | 0 | 0 | 0 |

- Gold Not feasible, model blames the right constraint: 84.9% (n = 146)
- Gold Feasible, model's numbers break nothing: 99.2% (n = 122); false time 0.8%, false memory 0.0%
- Verdict follows from the model's own numbers: 99.4% (n = 324, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 11 (8 on gold-U samples, 3 on gold {'Not feasible': 3}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 3 | 3 | 0 | 0 | 0 |
| justified (gold is U) | 8 | 7 | 0 | 0 | 1 |

- Gold 'Cannot be decided' (n = 67): answered U 11.9%; names the conflict 16.4%; both 10.4%
- Ambiguity-perturbed samples (n = 155): model notices the conflict 15.5%; by its verdict: Feasible 11.5% (n = 78), Not feasible 9.0% (n = 67), Cannot be decided 90.0% (n = 10)
- Samples without an ambiguity perturbation where the model still claims a conflict: 3.3% (false-alarm baseline for the keyword match)
