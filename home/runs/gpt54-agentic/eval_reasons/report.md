# Reasoning factors: runs/gpt54-agentic

Model: gpt-5.4

Scored samples 228 (result rows 228; annotated 228, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 228 | 23.7% | 51.9% | 80.3% | 1.00x |
| g_grid | 25 | 52.0% | 61.5% | 32.0% | 1.00x |
| g_grid+g_seeds | 8 | 37.5% | 66.7% | 25.0% | 1.00x |
| g_seeds | 4 | 50.0% | 0.0% | 0.0% | 1.34x |
| no seeds/grid | 143 | 18.2% | 50.0% | 90.9% | 1.41x |
| original | 48 | 20.8% | 50.0% | 89.6% | 1.73x |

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
| perturbed | 153 | 132 | 45.5% | 46.2% | 2.40x | 1.25x | 40.2% | 14.4% |
| original | 48 | 44 | 31.8% | 47.7% | 2.09x | 1.08x | 47.7% | 20.5% |
| perturbed, gold F | 107 | 91 | 42.9% | 49.5% | 2.07x | 1.84x | 54.9% | 2.2% |
| perturbed, gold NF | 46 | 41 | 51.2% | 39.0% | 2.63x | 0.58x | 7.3% | 41.5% |
| perturbed, GPU up | 93 | 78 | 42.3% | 50.0% | 2.08x | 2.06x | 57.7% | 0.0% |
| perturbed, GPU down | 60 | 54 | 50.0% | 40.7% | 2.60x | 0.70x | 14.8% | 35.2% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| proven_ok | 171 | 157 | 8 | 6 | 0 |
| unknown | 57 | 36 | 5 | 16 | 0 |

- Memory proven to fit, model says it **exceeds**: 3.5% (exceeds or may exceed: 8.2%; says it fits: 91.8%)
- Memory below the floor, model flags memory: -

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 100 | 47 | 7 | 7 | 0 |
| time | 20 | 20 | 7 | 14 | 0 |
| ambiguous | 3 | 3 | 0 | 0 | 0 |

- Gold Not feasible, model blames the right constraint: 55.7% (n = 61)
- Gold Feasible, model's numbers break nothing: 62.1% (n = 161); false time 33.5%, false memory 8.7%
- Verdict follows from the model's own numbers: 81.2% (n = 218, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 10 (0 on gold-U samples, 10 on gold {'Feasible': 6, 'Not feasible': 4}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 10 | 1 | 2 | 4 | 3 |
| justified (gold is U) | 0 | 0 | 0 | 0 | 0 |

- Gold 'Cannot be decided' (n = 6): answered U 0.0%; names the conflict 0.0%; both 0.0%
- Ambiguity-perturbed samples (n = 27): model notices the conflict 3.7%; by its verdict: Feasible 0.0% (n = 7), Not feasible 5.6% (n = 18), Cannot be decided 0.0% (n = 2)
- Samples without an ambiguity perturbation where the model still claims a conflict: 3.5% (false-alarm baseline for the keyword match)
