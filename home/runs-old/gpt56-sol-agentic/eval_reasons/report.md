# Reasoning factors: runs/gpt56-sol-agentic

Model: gpt-5.6-sol

Scored samples 228 (result rows 228; annotated 228, missing an answer 0, stale ignored 0).

## 1. Workload (number of complete training runs)

Gold = workload multiplier in `why`; model = largest run count it states. 'Implicit 1' treats an answer that states no run count as a single run.

| group | n | run count stated | match (stated only) | match (implicit 1) | median model / gold |
|---|---|---|---|---|---|
| all | 228 | 26.3% | 25.0% | 73.7% | 3.00x |
| g_grid | 25 | 64.0% | 18.8% | 12.0% | 1.34x |
| g_grid+g_seeds | 8 | 50.0% | 25.0% | 12.5% | 0.29x |
| g_seeds | 4 | 50.0% | 50.0% | 25.0% | 1.73x |
| no seeds/grid | 143 | 20.3% | 27.6% | 85.3% | 5.00x |
| original | 48 | 18.8% | 22.2% | 85.4% | 6.00x |

Seeds + grid search together (gold multiplies them): how the model combined them:

| reading | n |
|---|---|
| not stated | 4 |
| additive | 2 |
| multiplicative | 1 |
| other | 1 |

## 2. Time

Signed factor > 1 = the model overestimates. Over / under = the whole range lies above / below gold.

| split | with gold time | parsed | overlaps gold | within 2x | median factor off | median signed factor | over | under |
|---|---|---|---|---|---|---|---|---|
| perturbed | 153 | 125 | 39.2% | 40.0% | 2.55x | 1.99x | 48.8% | 12.0% |
| original | 48 | 39 | 43.6% | 56.4% | 1.79x | 1.20x | 43.6% | 12.8% |
| perturbed, gold F | 107 | 87 | 40.2% | 43.7% | 2.35x | 2.32x | 57.5% | 2.3% |
| perturbed, gold NF | 46 | 38 | 36.8% | 31.6% | 3.16x | 0.97x | 28.9% | 34.2% |
| perturbed, GPU up | 93 | 75 | 38.7% | 42.7% | 2.40x | 2.35x | 58.7% | 2.7% |
| perturbed, GPU down | 60 | 50 | 40.0% | 36.0% | 2.83x | 1.20x | 34.0% | 26.0% |

## 3. Memory

Model claim vs the gold memory status (unknown = not scored):

| gold status | n | fits | may exceed | exceeds | not stated |
|---|---|---|---|---|---|
| proven_ok | 171 | 119 | 33 | 19 | 0 |
| unknown | 57 | 23 | 9 | 25 | 0 |

- Memory proven to fit, model says it **exceeds**: 11.1% (exceeds or may exceed: 30.4%; says it fits: 69.6%)
- Memory below the floor, model flags memory: -

## 4. Deciding constraint

Rows = gold, columns = what the model's own numbers break (time: estimate midpoint > limit; memory: exceeds or may exceed).

| gold \ model | none | time | memory | time+memory | not stated |
|---|---|---|---|---|---|
| none | 72 | 41 | 28 | 20 | 0 |
| time | 11 | 14 | 15 | 21 | 0 |
| ambiguous | 2 | 2 | 1 | 1 | 0 |

- Gold Not feasible, model blames the right constraint: 57.4% (n = 61)
- Gold Feasible, model's numbers break nothing: 44.7% (n = 161); false time 37.9%, false memory 29.8%
- Verdict follows from the model's own numbers: 95.1% (n = 144, F/NF answers with an estimate)

## 5. Cannot-decide reason

'Cannot be decided' answers: 84 (2 on gold-U samples, 82 on gold {'Feasible': 66, 'Not feasible': 16}).

Reason given (first match: conflict/ambiguity > borderline > missing info > other):

| answers | n | conflict/ambiguity | borderline | missing info | other |
|---|---|---|---|---|---|
| unjustified (gold is F or NF) | 82 | 10 | 6 | 55 | 11 |
| justified (gold is U) | 2 | 2 | 0 | 0 | 0 |

- Gold 'Cannot be decided' (n = 6): answered U 33.3%; names the conflict 50.0%; both 33.3%
- Ambiguity-perturbed samples (n = 27): model notices the conflict 25.9%; by its verdict: Feasible 0.0% (n = 2), Not feasible 7.7% (n = 13), Cannot be decided 50.0% (n = 12)
- Samples without an ambiguity perturbation where the model still claims a conflict: 4.5% (false-alarm baseline for the keyword match)
