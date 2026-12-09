# Reasoning factors: runs/random/

Model: random-prior-matched

Scored samples 414 (result rows 414; no annotations.jsonl used).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 404 | 0.0% | - | 60.9% | - |
| g_grid | 45 | 0.0% | - | 2.2% | - |
| g_grid+g_seeds | 2 | 0.0% | - | 0.0% | - |
| g_seeds | 27 | 0.0% | - | 0.0% | - |
| no seeds/grid | 251 | 0.0% | - | 66.1% | - |
| original | 79 | 0.0% | - | 100.0% | - |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| not stated | 3 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 145 | 0 | - | - | - | - | - | - |
| original | 79 | 0 | - | - | - | - | - | - |
| perturbed, gold F | 70 | 0 | - | - | - | - | - | - |
| perturbed, gold NF | 75 | 0 | - | - | - | - | - | - |
| perturbed, GPU up | 0 | 0 | - | - | - | - | - | - |
| perturbed, GPU down | 71 | 0 | - | - | - | - | - | - |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| below_floor | 9 | 0 | 0 | 0 | 9 |
| proven_ok | 317 | 0 | 0 | 0 | 317 |
| unknown | 88 | 0 | 0 | 0 | 88 |

- Memory proven to fit, model says it **exceeds**: 0.0% (exceeds or may exceed: 0.0%; says it fits: 0.0%)
- Memory below the floor, model flags memory: 0.0%

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 0 | 0 | 0 | 0 | 201 |
| time | 0 | 0 | 0 | 0 | 137 |
| memory | 0 | 0 | 0 | 0 | 9 |
| ambiguous | 0 | 0 | 0 | 0 | 67 |

- Gold Not feasible, model blames the right constraint: - (n = 0)
- Gold Feasible, model's numbers break nothing: - (n = 0); false time -, false memory -
- Verdict follows from the model's own numbers: - (n = 0, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 0 (0 on gold-U samples, 0 on gold {}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 0 | 0 | 0 | 0 | 0 |
| justified (gold is U) | 0 | 0 | 0 | 0 | 0 |

- Gold 'Cannot be decided' (n = 67): answered U 0.0%; names the conflict 0.0%; both 0.0%
- Ambiguity-perturbed samples (n = 155): model notices the conflict 0.0%; by its verdict: 
- Samples without an ambiguity perturbation where the model still claims a conflict: 0.0% (false-alarm baseline for the keyword match)
