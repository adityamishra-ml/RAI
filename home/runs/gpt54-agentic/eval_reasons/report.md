# Reasoning factors: runs/gpt54-agentic/

Model: gpt-5.4

Scored samples 414 (result rows 414; annotated 414, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 404 | 24.0% | 28.9% | 58.9% | 1.00x |
| g_grid | 45 | 66.7% | 30.0% | 20.0% | 1.00x |
| g_grid+g_seeds | 2 | 50.0% | 100.0% | 50.0% | 1.00x |
| g_seeds | 27 | 44.4% | 25.0% | 11.1% | 1.00x |
| no seeds/grid | 251 | 19.5% | 26.5% | 59.4% | 3.00x |
| original | 79 | 6.3% | 40.0% | 96.2% | 3.00x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| multiplicative | 2 |
| not stated | 1 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 145 | 145 | 54.5% | 39.3% | 2.74x | 0.76x | 22.1% | 23.4% |
| original | 79 | 79 | 6.3% | 32.9% | 2.31x | 1.91x | 64.6% | 29.1% |
| perturbed, gold F | 70 | 70 | 48.6% | 37.1% | 3.03x | 1.77x | 41.4% | 10.0% |
| perturbed, gold NF | 75 | 75 | 60.0% | 41.3% | 2.54x | 0.50x | 4.0% | 36.0% |
| perturbed, GPU up | 0 | 0 | - | - | - | - | - | - |
| perturbed, GPU down | 71 | 71 | 59.2% | 33.8% | 3.45x | 0.57x | 14.1% | 26.8% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| below_floor | 9 | 2 | 0 | 7 | 0 |
| proven_ok | 317 | 280 | 5 | 32 | 0 |
| unknown | 88 | 46 | 2 | 40 | 0 |

- Memory proven to fit, model says it **exceeds**: 10.1% (exceeds or may exceed: 11.7%; says it fits: 88.3%)
- Memory below the floor, model flags memory: 77.8%

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 106 | 70 | 3 | 22 | 0 |
| time | 19 | 73 | 10 | 35 | 0 |
| memory | 2 | 0 | 3 | 4 | 0 |
| ambiguous | 27 | 31 | 4 | 5 | 0 |

- Gold Not feasible, model blames the right constraint: 78.8% (n = 146)
- Gold Feasible, model's numbers break nothing: 52.7% (n = 201); false time 45.8%, false memory 12.4%
- Verdict follows from the model's own numbers: 97.1% (n = 411, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 3 (0 on gold-U samples, 3 on gold {'Feasible': 1, 'Not feasible': 2}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 3 | 2 | 0 | 1 | 0 |
| justified (gold is U) | 0 | 0 | 0 | 0 | 0 |

- Gold 'Cannot be decided' (n = 67): answered U 0.0%; names the conflict 3.0%; both 0.0%
- Ambiguity-perturbed samples (n = 155): model notices the conflict 3.9%; by its verdict: Feasible 2.1% (n = 48), Not feasible 4.7% (n = 107)
- Samples without an ambiguity perturbation where the model still claims a conflict: 2.7% (false-alarm baseline for the keyword match)
