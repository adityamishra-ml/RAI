# D4 - Sampling headroom: gpt-5.6-sol

1 instances x up to 8 samples (2 answers). Sound = time within 2x of gold, run count and memory right (only instances with a scorable gold time count in the 'sound' rows).

## Verdict

| split | n | pass@1 | pass@2 | pass@4 | pass@8 | majority vote | all k agree | pairwise agreement |
|---|---|---|---|---|---|---|---|---|
| perturbed | 1 | 100.0 | 100.0 | -- | -- | 100.0 | 100.0 | 100.0 |
| gold Not feasible | 1 | 100.0 | 100.0 | -- | -- | 100.0 | 100.0 | 100.0 |
| *random guess (prior-matched), perturbed* | 1 | 100.0 | 100.0 | 100.0 | 100.0 | | | |

## Verdict correct AND reasoning sound

| split | n scorable | pass@1 | pass@2 | pass@4 | pass@8 |
|---|---|---|---|---|---|
| perturbed | 1 | 0.0 | 0.0 | -- | -- |
| gold Not feasible | 1 | 0.0 | 0.0 | -- | -- |

## Headline (perturbed, 95% paper-bootstrap CI)

- pass@1 100.0 -> pass@8 --: headroom -100.0 points
- verdict + sound: pass@1 0.0 -> pass@8 --
- majority vote accuracy 100.0; macro-F1 single sample 100.0 vs majority vote 100.0
- sanity check: the main run (/home/aditya.m11/tcs/p1_rai/home/runs/gpt56-sol) is correct on 100.0 of these 1 perturbed instances (compare with pass@1)

Note: with three verdict classes, verdict pass@k is inflated for large k (see the random-guess row); the 'verdict + sound' table is the one that measures real headroom.

Reading: a large verdict headroom with a small 'sound' headroom means the extra correct samples are lucky guesses (process rewards needed). Small headroom everywhere: RL alone will not help, start from SFT / a harness.
