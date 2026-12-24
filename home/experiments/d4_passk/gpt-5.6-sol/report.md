# D4 - Sampling headroom: gpt-5.6-sol

100 instances x up to 8 samples (800 answers). Sound = time within 2x of gold, run count and memory right (only instances with a scorable gold time count in the 'sound' rows).

## Verdict

| split | n | pass@1 | pass@2 | pass@4 | pass@8 | majority vote | all k agree | pairwise agreement |
|---|---|---|---|---|---|---|---|---|
| perturbed | 100 | 67.5 | 73.4 | 77.5 | 80.0 | 68.0 | 65.0 | 85.5 |
| gold Feasible | 36 | 64.9 | 71.5 | 74.2 | 75.0 | 68.1 | 55.6 | 83.7 |
| gold Not feasible | 44 | 85.2 | 89.5 | 92.3 | 93.2 | 85.2 | 77.3 | 89.9 |
| gold Cannot be decided | 20 | 33.1 | 41.1 | 50.7 | 60.0 | 30.0 | 55.0 | 79.1 |
| *random guess (prior-matched), perturbed* | 100 | 36.3 | 58.7 | 81.4 | 95.2 | | | |

## Verdict correct AND reasoning sound

| split | n scorable | pass@1 | pass@2 | pass@4 | pass@8 |
|---|---|---|---|---|---|
| perturbed | 38 | 20.8 | 28.6 | 36.6 | 40.0 |
| gold Feasible | 17 | 32.4 | 40.8 | 45.6 | 47.1 |
| gold Not feasible | 21 | 11.5 | 18.8 | 28.9 | 33.3 |
| gold Cannot be decided | 0 | -- | -- | -- | -- |

## Headline (perturbed, 95% paper-bootstrap CI)

- pass@1 67.5 [58.9, 75.4] -> pass@8 80.0 [71.6, 87.7]: headroom 12.5 points
- verdict + sound: pass@1 20.8 [12.3, 30.1] -> pass@8 40.0 [23.1, 55.9]
- majority vote accuracy 68.0 [57.8, 77.1]; macro-F1 single sample 61.5 vs majority vote 62.2
- sanity check: the main run (/home/aditya.m11/tcs/p1_rai/home/runs/gpt56-sol) is correct on 70.0 of these 100 perturbed instances (compare with pass@1)

Note: with three verdict classes, verdict pass@k is inflated for large k (see the random-guess row); the 'verdict + sound' table is the one that measures real headroom.

Reading: a large verdict headroom with a small 'sound' headroom means the extra correct samples are lucky guesses (process rewards needed). Small headroom everywhere: RL alone will not help, start from SFT / a harness.
