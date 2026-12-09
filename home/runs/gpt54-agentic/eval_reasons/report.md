# Reasoning factors: runs/gpt54-agentic/

Model: gpt-5.4

Scored samples 414 (result rows 414; annotated 414, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 404 | 26.7% | 35.2% | 58.9% | 1.12x |
| g_grid | 45 | 73.3% | 24.2% | 17.8% | 1.00x |
| g_grid+g_seeds | 2 | 50.0% | 100.0% | 50.0% | 1.00x |
| g_seeds | 27 | 48.1% | 46.2% | 22.2% | 1.00x |
| no seeds/grid | 251 | 21.9% | 36.4% | 58.6% | 2.50x |
| original | 79 | 7.6% | 50.0% | 96.2% | 2.45x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| other | 1 |
| not stated | 1 |
| multiplicative | 1 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 145 | 145 | 49.0% | 30.3% | 3.13x | 1.25x | 33.1% | 17.9% |
| original | 79 | 79 | 16.5% | 44.3% | 2.12x | 1.75x | 59.5% | 24.1% |
| perturbed, gold F | 70 | 70 | 32.9% | 28.6% | 4.00x | 4.00x | 65.7% | 1.4% |
| perturbed, gold NF | 75 | 75 | 64.0% | 32.0% | 2.62x | 0.47x | 2.7% | 33.3% |
| perturbed, GPU up | 0 | 0 | - | - | - | - | - | - |
| perturbed, GPU down | 71 | 71 | 52.1% | 26.8% | 3.58x | 0.70x | 25.4% | 22.5% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| below_floor | 9 | 2 | 1 | 6 | 0 |
| proven_ok | 317 | 260 | 16 | 41 | 0 |
| unknown | 88 | 47 | 4 | 37 | 0 |

- Memory proven to fit, model says it **exceeds**: 12.9% (exceeds or may exceed: 18.0%; says it fits: 82.0%)
- Memory below the floor, model flags memory: 77.8%

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 100 | 64 | 6 | 31 | 0 |
| time | 19 | 71 | 1 | 46 | 0 |
| memory | 2 | 0 | 4 | 3 | 0 |
| ambiguous | 26 | 27 | 2 | 12 | 0 |

- Gold Not feasible, model blames the right constraint: 84.9% (n = 146)
- Gold Feasible, model's numbers break nothing: 49.8% (n = 201); false time 47.3%, false memory 18.4%
- Verdict follows from the model's own numbers: 94.7% (n = 414, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 0 (0 on gold-U samples, 0 on gold {}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 0 | 0 | 0 | 0 | 0 |
| justified (gold is U) | 0 | 0 | 0 | 0 | 0 |

- Gold 'Cannot be decided' (n = 67): answered U 0.0%; names the conflict 6.0%; both 0.0%
- Ambiguity-perturbed samples (n = 155): model notices the conflict 5.2%; by its verdict: Feasible 4.4% (n = 45), Not feasible 5.5% (n = 110)
- Samples without an ambiguity perturbation where the model still claims a conflict: 1.9% (false-alarm baseline for the keyword match)
