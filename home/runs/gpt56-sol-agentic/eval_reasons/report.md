# Reasoning factors: runs/gpt56-sol-agentic/

Model: gpt-5.6-sol

Scored samples 414 (result rows 414; annotated 414, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 404 | 23.0% | 30.1% | 56.7% | 2.50x |
| g_grid | 45 | 55.6% | 20.0% | 13.3% | 1.14x |
| g_grid+g_seeds | 2 | 100.0% | 50.0% | 50.0% | 0.65x |
| g_seeds | 27 | 11.1% | 66.7% | 7.4% | 1.00x |
| no seeds/grid | 251 | 23.1% | 32.8% | 57.8% | 4.00x |
| original | 79 | 6.3% | 20.0% | 94.9% | 7.00x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| other | 1 |
| multiplicative | 1 |
| additive | 1 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 145 | 142 | 63.4% | 40.8% | 2.41x | 1.23x | 15.5% | 21.1% |
| original | 79 | 74 | 36.5% | 70.3% | 1.65x | 0.90x | 40.5% | 23.0% |
| perturbed, gold F | 70 | 70 | 74.3% | 51.4% | 1.95x | 1.83x | 25.7% | 0.0% |
| perturbed, gold NF | 75 | 72 | 52.8% | 30.6% | 3.40x | 0.48x | 5.6% | 41.7% |
| perturbed, GPU up | 0 | 0 | - | - | - | - | - | - |
| perturbed, GPU down | 71 | 69 | 65.2% | 31.9% | 2.96x | 1.19x | 8.7% | 26.1% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| below_floor | 9 | 0 | 0 | 9 | 0 |
| proven_ok | 317 | 234 | 16 | 67 | 0 |
| unknown | 88 | 29 | 16 | 43 | 0 |

- Memory proven to fit, model says it **exceeds**: 21.1% (exceeds or may exceed: 26.2%; says it fits: 73.8%)
- Memory below the floor, model flags memory: 100.0%

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 121 | 28 | 30 | 22 | 0 |
| time | 16 | 54 | 12 | 55 | 0 |
| memory | 0 | 0 | 6 | 3 | 0 |
| ambiguous | 32 | 12 | 14 | 9 | 0 |

- Gold Not feasible, model blames the right constraint: 80.8% (n = 146)
- Gold Feasible, model's numbers break nothing: 60.2% (n = 201); false time 24.9%, false memory 25.9%
- Verdict follows from the model's own numbers: 99.2% (n = 364, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 50 (21 on gold-U samples, 29 on gold {'Feasible': 19, 'Not feasible': 10}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 29 | 8 | 1 | 10 | 10 |
| justified (gold is U) | 21 | 10 | 1 | 8 | 2 |

- Gold 'Cannot be decided' (n = 67): answered U 31.3%; names the conflict 23.9%; both 14.9%
- Ambiguity-perturbed samples (n = 155): model notices the conflict 26.5%; by its verdict: Feasible 17.1% (n = 35), Not feasible 19.5% (n = 87), Cannot be decided 54.5% (n = 33)
- Samples without an ambiguity perturbation where the model still claims a conflict: 2.7% (false-alarm baseline for the keyword match)
