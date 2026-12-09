# Reasoning factors: runs/gpt54

Model: gpt-5.4

Scored samples 335 (result rows 335; annotated 335, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 325 | 30.2% | 34.7% | 52.0% | 1.00x |
| g_grid | 45 | 82.2% | 37.8% | 31.1% | 1.00x |
| g_grid+g_seeds | 2 | 0.0% | - | 0.0% | - |
| g_seeds | 27 | 48.1% | 38.5% | 18.5% | 1.00x |
| no seeds/grid | 251 | 19.1% | 31.2% | 59.8% | 2.50x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| not stated | 2 |
| other | 1 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 145 | 142 | 49.3% | 35.9% | 2.83x | 1.05x | 31.7% | 19.0% |
| original | 0 | 0 | - | - | - | - | - | - |
| perturbed, gold F | 70 | 70 | 37.1% | 28.6% | 4.40x | 3.69x | 61.4% | 1.4% |
| perturbed, gold NF | 75 | 72 | 61.1% | 43.1% | 2.18x | 0.56x | 2.8% | 36.1% |
| perturbed, GPU up | 0 | 0 | - | - | - | - | - | - |
| perturbed, GPU down | 71 | 71 | 52.1% | 31.0% | 3.54x | 0.68x | 22.5% | 25.4% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| below_floor | 9 | 3 | 1 | 5 | 0 |
| proven_ok | 238 | 205 | 6 | 27 | 0 |
| unknown | 88 | 50 | 5 | 33 | 0 |

- Memory proven to fit, model says it **exceeds**: 11.3% (exceeds or may exceed: 13.9%; says it fits: 86.1%)
- Memory below the floor, model flags memory: 66.7%

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 75 | 34 | 3 | 10 | 0 |
| time | 22 | 72 | 5 | 38 | 0 |
| memory | 2 | 1 | 2 | 4 | 0 |
| ambiguous | 27 | 25 | 3 | 12 | 0 |

- Gold Not feasible, model blames the right constraint: 79.5% (n = 146)
- Gold Feasible, model's numbers break nothing: 61.5% (n = 122); false time 36.1%, false memory 10.7%
- Verdict follows from the model's own numbers: 93.4% (n = 335, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 0 (0 on gold-U samples, 0 on gold {}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 0 | 0 | 0 | 0 | 0 |
| justified (gold is U) | 0 | 0 | 0 | 0 | 0 |

- Gold 'Cannot be decided' (n = 67): answered U 0.0%; names the conflict 0.0%; both 0.0%
- Ambiguity-perturbed samples (n = 155): model notices the conflict 1.9%; by its verdict: Feasible 0.0% (n = 43), Not feasible 2.7% (n = 112)
- Samples without an ambiguity perturbation where the model still claims a conflict: 2.2% (false-alarm baseline for the keyword match)
