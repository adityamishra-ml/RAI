# Reasoning factors: runs/claude-opus-5-5-agentic

Model: claude-opus-5-5

Scored samples 335 (result rows 335; annotated 335, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 325 | 48.0% | 35.3% | 45.5% | 1.30x |
| g_grid | 45 | 100.0% | 42.2% | 42.2% | 1.00x |
| g_grid+g_seeds | 2 | 100.0% | 100.0% | 100.0% | 1.00x |
| g_seeds | 27 | 59.3% | 12.5% | 7.4% | 0.33x |
| no seeds/grid | 251 | 37.1% | 34.4% | 49.8% | 3.57x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| multiplicative | 3 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 145 | 145 | 69.7% | 48.3% | 2.10x | 0.67x | 5.5% | 24.8% |
| original | 0 | 0 | - | - | - | - | - | - |
| perturbed, gold F | 70 | 70 | 87.1% | 58.6% | 1.70x | 0.89x | 7.1% | 5.7% |
| perturbed, gold NF | 75 | 75 | 53.3% | 38.7% | 3.32x | 0.47x | 4.0% | 42.7% |
| perturbed, GPU up | 0 | 0 | - | - | - | - | - | - |
| perturbed, GPU down | 71 | 71 | 64.8% | 40.8% | 2.35x | 0.55x | 4.2% | 31.0% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| below_floor | 9 | 0 | 0 | 9 | 0 |
| proven_ok | 238 | 224 | 4 | 10 | 0 |
| unknown | 88 | 60 | 6 | 22 | 0 |

- Memory proven to fit, model says it **exceeds**: 4.2% (exceeds or may exceed: 5.9%; says it fits: 94.1%)
- Memory below the floor, model flags memory: 100.0%

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 111 | 4 | 5 | 2 | 0 |
| time | 20 | 90 | 8 | 19 | 0 |
| memory | 0 | 0 | 6 | 3 | 0 |
| ambiguous | 46 | 13 | 4 | 4 | 0 |

- Gold Not feasible, model blames the right constraint: 80.8% (n = 146)
- Gold Feasible, model's numbers break nothing: 91.0% (n = 122); false time 4.9%, false memory 5.7%
- Verdict follows from the model's own numbers: 97.1% (n = 306, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 29 (22 on gold-U samples, 7 on gold {'Feasible': 4, 'Not feasible': 3}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 7 | 1 | 1 | 4 | 1 |
| justified (gold is U) | 22 | 11 | 0 | 6 | 5 |

- Gold 'Cannot be decided' (n = 67): answered U 32.8%; names the conflict 29.9%; both 16.4%
- Ambiguity-perturbed samples (n = 155): model notices the conflict 30.3%; by its verdict: Feasible 26.4% (n = 53), Not feasible 28.4% (n = 74), Cannot be decided 42.9% (n = 28)
- Samples without an ambiguity perturbation where the model still claims a conflict: 1.1% (false-alarm baseline for the keyword match)
