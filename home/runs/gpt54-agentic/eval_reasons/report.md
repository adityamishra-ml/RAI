# Reasoning factors: runs/gpt54-agentic

Model: gpt-5.4

Scored samples 335 (result rows 335; annotated 335, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 325 | 31.1% | 38.6% | 52.3% | 1.00x |
| g_grid | 45 | 73.3% | 45.5% | 33.3% | 1.00x |
| g_grid+g_seeds | 2 | 0.0% | - | 0.0% | - |
| g_seeds | 27 | 55.6% | 46.7% | 25.9% | 1.00x |
| no seeds/grid | 251 | 21.1% | 32.1% | 59.0% | 2.50x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| not stated | 2 |
| other | 1 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 145 | 142 | 47.9% | 31.7% | 3.04x | 1.22x | 32.4% | 19.7% |
| original | 0 | 0 | - | - | - | - | - | - |
| perturbed, gold F | 70 | 69 | 36.2% | 24.6% | 3.63x | 3.25x | 60.9% | 2.9% |
| perturbed, gold NF | 75 | 73 | 58.9% | 38.4% | 2.58x | 0.55x | 5.5% | 35.6% |
| perturbed, GPU up | 0 | 0 | - | - | - | - | - | - |
| perturbed, GPU down | 71 | 71 | 53.5% | 26.8% | 4.18x | 0.80x | 23.9% | 22.5% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| below_floor | 9 | 3 | 2 | 4 | 0 |
| proven_ok | 238 | 207 | 4 | 27 | 0 |
| unknown | 88 | 49 | 6 | 33 | 0 |

- Memory proven to fit, model says it **exceeds**: 11.3% (exceeds or may exceed: 13.0%; says it fits: 87.0%)
- Memory below the floor, model flags memory: 66.7%

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 82 | 24 | 7 | 9 | 0 |
| time | 22 | 75 | 6 | 34 | 0 |
| memory | 3 | 0 | 2 | 4 | 0 |
| ambiguous | 21 | 32 | 2 | 12 | 0 |

- Gold Not feasible, model blames the right constraint: 78.8% (n = 146)
- Gold Feasible, model's numbers break nothing: 67.2% (n = 122); false time 27.0%, false memory 13.1%
- Verdict follows from the model's own numbers: 93.4% (n = 335, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 0 (0 on gold-U samples, 0 on gold {}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 0 | 0 | 0 | 0 | 0 |
| justified (gold is U) | 0 | 0 | 0 | 0 | 0 |

- Gold 'Cannot be decided' (n = 67): answered U 0.0%; names the conflict 6.0%; both 0.0%
- Ambiguity-perturbed samples (n = 155): model notices the conflict 6.5%; by its verdict: Feasible 11.6% (n = 43), Not feasible 4.5% (n = 112)
- Samples without an ambiguity perturbation where the model still claims a conflict: 2.2% (false-alarm baseline for the keyword match)
