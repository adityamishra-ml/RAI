# Reasoning factors: runs/gpt54-agentic/

Model: gpt-5.4

Scored samples 414 (result rows 414; annotated 414, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 404 | 15.1% | 32.8% | 60.6% | 1.00x |
| g_grid | 45 | 57.8% | 34.6% | 20.0% | 1.00x |
| g_grid+g_seeds | 2 | 50.0% | 0.0% | 0.0% | 0.43x |
| g_seeds | 27 | 29.6% | 37.5% | 11.1% | 1.00x |
| no seeds/grid | 251 | 8.4% | 38.1% | 63.3% | 1.00x |
| original | 79 | 6.3% | 0.0% | 93.7% | 3.00x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| other | 1 |
| not stated | 1 |
| additive | 1 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 145 | 141 | 51.8% | 31.9% | 3.15x | 0.59x | 18.4% | 29.8% |
| original | 79 | 77 | 11.7% | 41.6% | 2.12x | 1.66x | 54.5% | 33.8% |
| perturbed, gold F | 70 | 69 | 56.5% | 31.9% | 3.37x | 1.72x | 34.8% | 8.7% |
| perturbed, gold NF | 75 | 72 | 47.2% | 31.9% | 3.01x | 0.35x | 2.8% | 50.0% |
| perturbed, GPU up | 0 | 0 | - | - | - | - | - | - |
| perturbed, GPU down | 71 | 68 | 55.9% | 33.8% | 3.65x | 0.47x | 10.3% | 33.8% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| below_floor | 9 | 1 | 1 | 7 | 0 |
| proven_ok | 317 | 279 | 6 | 30 | 2 |
| unknown | 88 | 51 | 1 | 34 | 2 |

- Memory proven to fit, model says it **exceeds**: 9.5% (exceeds or may exceed: 11.4%; says it fits: 88.0%)
- Memory below the floor, model flags memory: 88.9%

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 127 | 49 | 6 | 17 | 2 |
| time | 19 | 78 | 11 | 27 | 2 |
| memory | 1 | 0 | 6 | 2 | 0 |
| ambiguous | 37 | 20 | 2 | 8 | 0 |

- Gold Not feasible, model blames the right constraint: 78.5% (n = 144)
- Gold Feasible, model's numbers break nothing: 63.8% (n = 199); false time 33.2%, false memory 11.6%
- Verdict follows from the model's own numbers: 95.8% (n = 408, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 2 (0 on gold-U samples, 2 on gold {'Not feasible': 2}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 2 | 0 | 0 | 2 | 0 |
| justified (gold is U) | 0 | 0 | 0 | 0 | 0 |

- Gold 'Cannot be decided' (n = 67): answered U 0.0%; names the conflict 1.5%; both 0.0%
- Ambiguity-perturbed samples (n = 155): model notices the conflict 5.2%; by its verdict: Feasible 3.3% (n = 61), Not feasible 6.5% (n = 93)
- Samples without an ambiguity perturbation where the model still claims a conflict: 1.9% (false-alarm baseline for the keyword match)
