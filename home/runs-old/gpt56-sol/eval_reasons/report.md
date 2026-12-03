# Reasoning factors: /home/aditya.m11/tcs/p1_rai/home/runs/gpt56-sol

Model: gpt-5.6-sol

Scored samples 228 (result rows 228; annotated 228, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 228 | 21.9% | 26.0% | 75.4% | 2.50x |
| g_grid | 25 | 56.0% | 14.3% | 8.0% | 1.34x |
| g_grid+g_seeds | 8 | 37.5% | 66.7% | 25.0% | 1.00x |
| g_seeds | 4 | 25.0% | 0.0% | 0.0% | 3.00x |
| no seeds/grid | 143 | 16.1% | 26.1% | 88.1% | 6.00x |
| original | 48 | 18.8% | 33.3% | 87.5% | 3.00x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| not stated | 5 |
| multiplicative | 2 |
| additive | 1 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 153 | 115 | 36.5% | 34.8% | 3.19x | 2.28x | 53.0% | 10.4% |
| original | 48 | 37 | 62.2% | 70.3% | 1.33x | 1.00x | 29.7% | 8.1% |
| perturbed, gold F | 107 | 83 | 33.7% | 37.3% | 2.88x | 2.88x | 63.9% | 2.4% |
| perturbed, gold NF | 46 | 32 | 43.8% | 28.1% | 4.07x | 0.79x | 25.0% | 31.2% |
| perturbed, GPU up | 93 | 72 | 31.9% | 38.9% | 2.99x | 2.99x | 65.3% | 2.8% |
| perturbed, GPU down | 60 | 43 | 44.2% | 27.9% | 4.01x | 1.53x | 32.6% | 23.3% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| proven_ok | 171 | 119 | 29 | 23 | 0 |
| unknown | 57 | 18 | 13 | 26 | 0 |

- Memory proven to fit, model says it **exceeds**: 13.5% (exceeds or may exceed: 30.4%; says it fits: 69.6%)
- Memory below the floor, model flags memory: -

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 71 | 41 | 30 | 19 | 0 |
| time | 12 | 9 | 20 | 20 | 0 |
| ambiguous | 3 | 1 | 2 | 0 | 0 |

- Gold Not feasible, model blames the right constraint: 47.5% (n = 61)
- Gold Feasible, model's numbers break nothing: 44.1% (n = 161); false time 37.3%, false memory 30.4%
- Verdict follows from the model's own numbers: 89.7% (n = 126, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 102 (3 on gold-U samples, 99 on gold {'Feasible': 81, 'Not feasible': 18}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 99 | 11 | 5 | 79 | 4 |
| justified (gold is U) | 3 | 3 | 0 | 0 | 0 |

- Gold 'Cannot be decided' (n = 6): answered U 50.0%; names the conflict 50.0%; both 50.0%
- Ambiguity-perturbed samples (n = 27): model notices the conflict 25.9%; by its verdict: Feasible 0.0% (n = 2), Not feasible 7.1% (n = 14), Cannot be decided 54.5% (n = 11)
- Samples without an ambiguity perturbation where the model still claims a conflict: 5.0% (false-alarm baseline for the keyword match)
