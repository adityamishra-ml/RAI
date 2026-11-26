# Reasoning factors: /home/aditya.m11/tcs/p1_rai/home/runs/gpt54

Model: gpt-5.4

Scored samples 228 (result rows 228; annotated 228, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 228 | 27.2% | 45.2% | 76.8% | 1.00x |
| g_grid | 25 | 52.0% | 46.2% | 24.0% | 1.00x |
| g_grid+g_seeds | 8 | 37.5% | 0.0% | 0.0% | 0.30x |
| g_seeds | 4 | 50.0% | 0.0% | 0.0% | 5.20x |
| no seeds/grid | 143 | 25.9% | 51.4% | 87.4% | 1.00x |
| original | 48 | 14.6% | 42.9% | 91.7% | 5.00x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| not stated | 5 |
| additive | 2 |
| other | 1 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 153 | 143 | 28.0% | 38.5% | 2.71x | 1.52x | 55.2% | 16.8% |
| original | 48 | 42 | 54.8% | 69.0% | 1.24x | 1.00x | 26.2% | 19.0% |
| perturbed, gold F | 107 | 103 | 25.2% | 43.7% | 2.74x | 2.74x | 74.8% | 0.0% |
| perturbed, gold NF | 46 | 40 | 35.0% | 25.0% | 2.65x | 0.39x | 5.0% | 60.0% |
| perturbed, GPU up | 93 | 90 | 22.2% | 40.0% | 2.88x | 2.88x | 77.8% | 0.0% |
| perturbed, GPU down | 60 | 53 | 37.7% | 35.8% | 2.56x | 0.52x | 17.0% | 45.3% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| proven_ok | 171 | 161 | 3 | 7 | 0 |
| unknown | 57 | 45 | 4 | 8 | 0 |

- Memory proven to fit, model says it **exceeds**: 4.1% (exceeds or may exceed: 5.8%; says it fits: 94.2%)
- Memory below the floor, model flags memory: -

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 112 | 40 | 5 | 4 | 0 |
| time | 38 | 11 | 6 | 6 | 0 |
| ambiguous | 1 | 4 | 0 | 1 | 0 |

- Gold Not feasible, model blames the right constraint: 27.9% (n = 61)
- Gold Feasible, model's numbers break nothing: 69.6% (n = 161); false time 27.3%, false memory 5.6%
- Verdict follows from the model's own numbers: 59.6% (n = 203, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 25 (0 on gold-U samples, 25 on gold {'Feasible': 15, 'Not feasible': 10}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 25 | 3 | 1 | 21 | 0 |
| justified (gold is U) | 0 | 0 | 0 | 0 | 0 |

- Gold 'Cannot be decided' (n = 6): answered U 0.0%; names the conflict 0.0%; both 0.0%
- Ambiguity-perturbed samples (n = 27): model notices the conflict 18.5%; by its verdict: Feasible 33.3% (n = 3), Not feasible 13.6% (n = 22), Cannot be decided 50.0% (n = 2)
- Samples without an ambiguity perturbation where the model still claims a conflict: 4.5% (false-alarm baseline for the keyword match)
