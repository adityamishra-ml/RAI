# Reasoning factors: runs/gpt56-sol-agentic/

Model: gpt-5.6-sol

Scored samples 335 (result rows 335; annotated 335, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 325 | 24.9% | 42.0% | 51.1% | 1.00x |
| g_grid | 45 | 57.8% | 42.3% | 24.4% | 1.00x |
| g_grid+g_seeds | 2 | 100.0% | 100.0% | 100.0% | 1.00x |
| g_seeds | 27 | 33.3% | 66.7% | 22.2% | 1.00x |
| no seeds/grid | 251 | 17.5% | 34.1% | 58.6% | 4.00x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| multiplicative | 2 |
| not stated | 1 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 145 | 143 | 62.2% | 42.7% | 2.19x | 1.32x | 19.6% | 18.2% |
| original | 0 | 0 | - | - | - | - | - | - |
| perturbed, gold F | 70 | 70 | 68.6% | 54.3% | 1.90x | 1.87x | 31.4% | 0.0% |
| perturbed, gold NF | 75 | 73 | 56.2% | 31.5% | 3.27x | 0.59x | 8.2% | 35.6% |
| perturbed, GPU up | 0 | 0 | - | - | - | - | - | - |
| perturbed, GPU down | 71 | 69 | 63.8% | 39.1% | 3.04x | 1.02x | 13.0% | 23.2% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| below_floor | 9 | 0 | 0 | 9 | 0 |
| proven_ok | 238 | 181 | 12 | 45 | 0 |
| unknown | 88 | 25 | 16 | 47 | 0 |

- Memory proven to fit, model says it **exceeds**: 18.9% (exceeds or may exceed: 23.9%; says it fits: 76.1%)
- Memory below the floor, model flags memory: 100.0%

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 88 | 4 | 21 | 9 | 0 |
| time | 8 | 60 | 11 | 58 | 0 |
| memory | 0 | 0 | 6 | 3 | 0 |
| ambiguous | 34 | 12 | 13 | 8 | 0 |

- Gold Not feasible, model blames the right constraint: 87.0% (n = 146)
- Gold Feasible, model's numbers break nothing: 72.1% (n = 122); false time 10.7%, false memory 24.6%
- Verdict follows from the model's own numbers: 100.0% (n = 293, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 42 (18 on gold-U samples, 24 on gold {'Not feasible': 10, 'Feasible': 14}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 24 | 5 | 1 | 12 | 6 |
| justified (gold is U) | 18 | 7 | 0 | 9 | 2 |

- Gold 'Cannot be decided' (n = 67): answered U 26.9%; names the conflict 17.9%; both 10.4%
- Ambiguity-perturbed samples (n = 155): model notices the conflict 18.1%; by its verdict: Feasible 10.3% (n = 39), Not feasible 13.5% (n = 89), Cannot be decided 44.4% (n = 27)
- Samples without an ambiguity perturbation where the model still claims a conflict: 2.8% (false-alarm baseline for the keyword match)
