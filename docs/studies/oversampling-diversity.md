# Study: oversampling diversity

Does communication help more when the experts are more different, and does it
matter how they were made different? The [channel ladder](channel-ladder.md)
held the experts fixed and varied the channel. This study holds the channel
fixed and varies how the experts were trained, along two dials and a control.
The study's code is `studies/oversampling_diversity/`.

## The experiment

Proposed and accepted 2026-11-15. The rules below are fixed before any run.

**Held from the ladder.** Every arm is level 3 at $r = 8$, a `linear_taper_gelu`
encoder and decoder, at the ladder's chosen pairs: forward stage2 → stage3, and
backward stage3 → stage1 with one round. The mixers are `self`, the control
that hears only itself, `mean` and `rmsnorm_attention`. The soft-gated MoE
reading stage3 is the baseline that weighs the experts' answers instead. Runs
use trial seeds 0–14, learning rate 1e-3 and the joint loss, on Fashion-MNIST
with split seed 0. Each group is three `cnn3` experts trained for 10 epochs,
and the pool is the group.

**Changed from the ladder: 60 epochs, not 30** (see below). Each run is read as
the median test accuracy over the 5 epochs around its best joint_val epoch
(`testbed/results.py`), over all 60 epochs. The joint learning rate is
constant, so a run's first 30 epochs are exactly a 30-epoch run: the same rule
over epochs 1–30 reads every arm at the ladder's horizon too.

**What changes: how the experts were trained.**

| setting | scheme | what changes | values |
|---|---|---|---|
| `alpha<A>` | `class_skew` | each expert's class mix, rolled from a Dirichlet(α): small α is lopsided | α = 0.1, 0.3, 1, 3, 10 |
| `epsilon<E>` | `disjoint_subset` | the classes are split 4/3/3 among the experts; ε is the share of each expert's draws from the other classes | ε = 0, 0.003, 0.01, 0.1, 0.3 |
| `shard` | `data_shard` | the control for ε = 0: the images are cut within every class, 4/3/3 tenths, so every expert sees every class | — |

Each setting gets 7 arms: the three mixers in both directions, and the MoE.
That is 11 settings, 77 arms and 1,155 runs. Arms compare trial seed by trial
seed: on a trial seed every arm of a setting has the same experts, and every
ε has the same split of the classes.

Two choices are defaults the user hasn't confirmed: the classes are grouped at
random, not by which ones the experts confuse, and each shard holds the same
share of the images as the matching class subset.

### Choosing the dial values

The values were picked from the experts alone, with no channel, before any arm
ran. Trial seeds 0–2, on the lab, on joint_val, averaged over trial seeds:

| setting | agreement | bagging | some expert right | expert accuracy |
|---|---|---|---|---|
| α = 0.03 (dropped) | 17.4 | 27.9 | 63.5 | 26.2 |
| **α = 0.1** | 41.0 | 66.4 | 82.1 | 52.2 |
| **α = 0.3** | 58.0 | 85.6 | 94.9 | 72.1 |
| **α = 1** | 82.6 | 89.4 | 95.5 | 85.3 |
| **α = 3** | 88.9 | 90.4 | 95.4 | 88.6 |
| **α = 10** | 91.4 | 90.7 | 94.8 | 89.5 |
| α = 30, 100 | 91.8, 92.1 | 90.9, 91.0 | 94.8, 94.8 | 89.8, 89.9 |
| **ε = 0** | 0.0 | 43.3 | 95.8 | 31.9 (96.1 on its own classes) |
| ε = 0.001 | 14.8 | 72.5 | 96.2 | 43.2 |
| **ε = 0.003** | 38.9 | 80.2 | 96.8 | 59.6 |
| **ε = 0.01** | 54.4 | 84.6 | 97.0 | 69.5 |
| ε = 0.03 | 70.0 | 86.9 | 96.8 | 78.5 |
| **ε = 0.1** | 77.6 | 89.3 | 96.8 | 83.3 |
| **ε = 0.3** | 88.0 | 90.7 | 95.7 | 88.3 |
| ε = 0.6 | 92.4 | 90.9 | 94.5 | 89.9 |
| **shard** | 88.6 | 90.4 | 95.1 | 88.3 |
| seed-only, for reference | 92.6 | 91.3 | 94.8 | 90.2 |

Agreement is how often two experts give the same answer, averaged over pairs.
Some expert right is the share of images at least one expert gets right. The
run's code and pools are in `cache/oversampling_dial_check/` on the lab.

The values pair up across the two dials at about the same agreement:

| agreement | `class_skew` | `disjoint_subset` |
|---|---|---|
| 0 | — | ε = 0, with the shard control |
| about 40 | α = 0.1 | ε = 0.003 |
| about 56 | α = 0.3 | ε = 0.01 |
| about 80 | α = 1 | ε = 0.1 |
| about 88 | α = 3 | ε = 0.3 |
| about 91 | α = 10, close to seed-only | — |

The three upper pairs also match on bagging and expert accuracy, so there the
two ways of making experts differ compare like for like. The pair at 40 matches
on agreement only. At α = 0.1, about 4 of the 10 classes get almost no training
from any expert (each expert draws them at under half the usual rate), so some
expert is right on 82% of images, against 97% for ε = 0.003. Disjoint subsets
always give every class an expert. α = 0.03 was dropped: it leaves about 5 classes
unlearned and bagging at 28%.

Three things the check already shows:

- **Fewer images alone barely changes the experts.** Shard experts agree 88.6%
  of the time, about as often as at α = 3 or ε = 0.3. Splitting by class at
  ε = 0 drops agreement to 0.
- **ε does nearly all its work below 0.03.** Specialists keep 94–96% on their
  own classes up to ε = 0.1.
- **ε = 0 varies a lot with how the classes happen to be grouped.** Its bagging
  ranged from 39% to 51% over these three trial seeds, and was 53% and 70% in an
  earlier check, so expect wide intervals there.

### Why 60 epochs

Check runs on trial seed 0, before the study ran, showed the most diverse
settings still learning at the ladder's 30 epochs. On joint_val:

| arm | epoch 30 | 40 | 60 | 150 |
|---|---|---|---|---|
| ε = 0, forward, `rmsnorm_attention` | 57.7 | 61.3 | 62.1 | 64.5 |
| ε = 0, forward, `mean` | 52.9 | 55.3 | 58.1 | 62.5 |
| α = 0.1, backward, `rmsnorm_attention` | 63.4 | 76.0 | 86.6 | — |
| ε = 0.003, forward, `rmsnorm_attention` | 90.0 | 90.0 | 89.7 | — |

α = 0.1 backward dips through epochs 15–30, then climbs, so 30 epochs would
read it at the bottom of the dip. Settings further from the diverse end level
off well before 30. Stopping at 30 would therefore undercount communication
only at the diverse end, which is the end the study is about. At 60, ε = 0
forward still creeps up a little, so its reading there is a slight undercount.
This is one trial seed; the runs are in the MLflow experiment
`oversampling-diversity-smoke` on the lab.

### Comparisons, fixed before reading

1. **What communication adds.** `rmsnorm_attention` − `self` and `mean` − `self`,
   for each setting and direction, paired by trial seed: the mean ± 2 SE over
   the 15 trial seeds, read at 60 epochs and, for the ladder, at 30.
2. **Against diversity.** The same gaps against agreement before communication,
   `joint_val/joint_answer_shift/agreement_pre` at step 0, averaged over trial
   seeds. Both dials share this axis. The three like-for-like pairs compare the
   two ways of making experts differ at the same agreement.
3. **Classes or fewer images.** ε = 0 minus the shard control, for each arm's
   accuracy and for the gaps in 1.
4. **Communicating or weighing answers.** Each channel arm minus the MoE, for
   each setting.

Compare trained arms with each other, not their gain over bagging: at ε = 0
bagging is about 43%, so every arm gains a lot over it. Anything else read off
the runs is exploratory.

## Running it

One arm, on the trial seeds 0–14:

```
uv run python -m studies.oversampling_diversity.run --alpha 0.3 --direction forward --mixer mean
uv run python -m studies.oversampling_diversity.run --epsilon 0 --moe
uv run python -m studies.oversampling_diversity.run --shard --direction backward --mixer self
```

`uv run python -m studies.oversampling_diversity.plan` prints all 77. Every run
goes to the MLflow experiment `oversampling-diversity`, tagged with the study,
the scheme, its dial value, and `level=3` or `baseline=moe`.

On the lab, one driver per GPU runs every (trial seed, arm) pair, trial seed
first, and picks up where it stopped if run again:

```
.venv/bin/python -u -m studies.oversampling_diversity.drive 0
.venv/bin/python -u -m studies.oversampling_diversity.drive 1
```

Start the second once the first has begun its first run, so the two don't race
to create the experiment. The results come back to the laptop through
`testbed/merge_runs.py`.
