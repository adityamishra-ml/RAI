# Reasoning factors: runs/gpt56-sol-agentic/

Model: gpt-5.6-sol

Scored samples 414 (result rows 414; annotated 414, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 404 | 20.5% | 36.1% | 59.9% | 1.00x |
| g_grid | 45 | 66.7% | 33.3% | 22.2% | 1.00x |
| g_grid+g_seeds | 2 | 100.0% | 100.0% | 100.0% | 1.00x |
| g_seeds | 27 | 25.9% | 57.1% | 14.8% | 1.00x |
| no seeds/grid | 251 | 16.3% | 34.1% | 59.8% | 1.67x |
| original | 79 | 3.8% | 0.0% | 96.2% | 7.00x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| multiplicative | 2 |
| not stated | 1 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 145 | 140 | 60.7% | 46.4% | 2.35x | 1.01x | 15.0% | 24.3% |
| original | 79 | 79 | 32.9% | 65.8% | 1.67x | 0.84x | 40.5% | 26.6% |
| perturbed, gold F | 70 | 69 | 75.4% | 59.4% | 1.83x | 1.69x | 24.6% | 0.0% |
| perturbed, gold NF | 75 | 71 | 46.5% | 33.8% | 3.29x | 0.45x | 5.6% | 47.9% |
| perturbed, GPU up | 0 | 0 | - | - | - | - | - | - |
| perturbed, GPU down | 71 | 67 | 62.7% | 37.3% | 3.07x | 0.88x | 9.0% | 28.4% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| below_floor | 9 | 0 | 0 | 9 | 0 |
| proven_ok | 317 | 242 | 9 | 66 | 0 |
| unknown | 88 | 30 | 10 | 48 | 0 |

- Memory proven to fit, model says it **exceeds**: 20.8% (exceeds or may exceed: 23.7%; says it fits: 76.3%)
- Memory below the floor, model flags memory: 100.0%

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 127 | 27 | 30 | 17 | 0 |
| time | 23 | 49 | 10 | 55 | 0 |
| memory | 0 | 0 | 8 | 1 | 0 |
| ambiguous | 34 | 12 | 12 | 9 | 0 |

- Gold Not feasible, model blames the right constraint: 77.4% (n = 146)
- Gold Feasible, model's numbers break nothing: 63.2% (n = 201); false time 21.9%, false memory 23.4%
- Verdict follows from the model's own numbers: 99.7% (n = 347, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 67 (22 on gold-U samples, 45 on gold {'Feasible': 28, 'Not feasible': 17}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 45 | 10 | 1 | 17 | 17 |
| justified (gold is U) | 22 | 6 | 1 | 11 | 4 |

- Gold 'Cannot be decided' (n = 67): answered U 32.8%; names the conflict 17.9%; both 9.0%
- Ambiguity-perturbed samples (n = 155): model notices the conflict 23.2%; by its verdict: Feasible 14.3% (n = 35), Not feasible 19.3% (n = 83), Cannot be decided 40.5% (n = 37)
- Samples without an ambiguity perturbation where the model still claims a conflict: 3.9% (false-alarm baseline for the keyword match)
