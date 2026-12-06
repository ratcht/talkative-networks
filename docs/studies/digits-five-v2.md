# Study: experts from different digit datasets, second experiment

**Question.** The [first experiment](digits-five.md) found that no mixer in
which the experts hear each other was more accurate than the `self` mixer,
and it compared the channel with references that were not fair to it. This
experiment asks two things. Does communication beat the `self` mixer when the
channel has fewer images to train on, or a narrower taper? And how does the
channel compare with a pooled model that is trained on the same images, and
with gates of several sizes and read points?

This page reports the first pass (`pass=1`) of the study tagged
`multiple-datasets-v2`: 182 arms on 5 trial seeds, 910 runs.

## Background

In the first experiment the three experts were trained on MNIST, SVHN and
USPS, and a channel between them was trained and tested for MNIST-M, which
none of them saw. The channel raised accuracy by a large amount, but the
`self` mixer, where each expert hears only its own message, was as good as or
better than every communicating mixer. Two references were weaker than they
should have been. The pooled model had the size of one expert and never saw
the images the channel was trained on. The gate of the MoE was run in one configuration, with several
times fewer trained weights than the channel.

This experiment keeps the datasets, the expert architecture and the channel,
and changes four things. The pooled model gets a second training phase on the
images the channel trains on, and is run at two sizes. The gate is run at
three read points and two widths. The channel is trained on 1,200 images as
well as 8,700. The taper of the encoder and decoder is run at 4 and 2 as well
as 8. The `attention` mixer of the first experiment is not run.

### Setup

| item | value |
|---|---|
| expert datasets | MNIST, SVHN, USPS |
| target dataset | MNIST-M |
| expert architecture | `cnn3` |
| expert images per dataset (cap) | 3,600 |
| expert epochs | 10 |
| channel encoder and decoder | `linear_taper_gelu` |
| channel, gate and pooled phase 2 epochs | 30 |
| learning rate, batch size | 0.001, 128 |
| key and value dimensions of the channel | 16, 64 |
| split seed | 0 |
| trial seeds | 0, 1, 2, 3, 4 |
| study tag | `multiple-datasets-v2` |
| pass tag | 1 |

Each dataset's training set is split as in the first experiment: an expert
part, a joint part that the channel trains on, and a joint_val part that
picks the epochs a run is read at. In every trained arm joint_val and the
test set are MNIST-M's. Expert *i* is trained only on dataset *i* and then
frozen. A trial seed gives the same three experts to every gate and channel
arm.

### Images the channel trains on

| setting | large | small |
|---|---|---|
| target | 8,700 from MNIST-M | 1,200 from MNIST-M |
| source | 2,900 each from MNIST, SVHN, USPS | 400 each from MNIST, SVHN, USPS |

In the source setting no trained weight sees an MNIST-M image. The gates and
the second phase of the pooled models train on the same images as the
channel of that setting and image count.

### Arms

| arms | axes | count | arm name |
|---|---|---:|---|
| experts alone | tested on MNIST-M, MNIST, SVHN, USPS | 4 | `experts-on-{test set}` |
| pooled, phase 1 only | `cnn3`, `cnn3_large` | 2 | `pooled-{arch}` |
| pooled, phase 1 then phase 2 | `cnn3`, `cnn3_large` × 2 settings × 2 image counts | 8 | `pooled-{arch}-{setting}{images}` |
| gate | 3 read points × 2 widths × 2 settings × 2 image counts | 24 | `{setting}{images}-moe-{read}-w{width}` |
| channel | 3 mixers × 3 tapers × 2 losses × 2 directions × 2 settings × 2 image counts | 144 | `{setting}{images}-{loss}-{direction}-{mixer}-r{taper}` |
| total | | 182 | |

| axis | values |
|---|---|
| mixer | `rmsnorm_attention`, `self`, `mean` |
| taper `r` (`--width`) | 8, 4, 2 |
| loss | joint loss (`--loss ensemble`), individual loss (`--loss per_expert`) |
| direction | forward (`fwd`, `stage1 → stage2`), backward (`bwd`, `stage2 → stage1`, one round) |
| gate architecture | `linear_taper_gelu` |
| gate read point | `stage1`, `stage2`, `stage3` |
| gate width (`--width`) | 8, 32 |

With 5 seeds that is 910 runs. Under the `self` mixer each expert's decoder
is fed only that expert's own message, so the whole channel is kept and
trained and only the exchange between experts is removed. Under the `mean`
mixer every receiver hears the plain average of all messages, and under
`rmsnorm_attention` an attention-weighted average with the query and key
normalised.

### Pooled model

| phase | data | epochs |
|---|---|---:|
| 1 | the experts' 10,800 images | 10 |
| 2 | the same images the channel trains on in that setting and image count | 30 |

Phase 1 is expert training (`--scheme seed_only`, one model). Phase 2 is the
testbed's joint training with the model's own weights as the trained part,
run by the study's `pooled.py`, so it is evaluated after every epoch and read
at its best joint_val epochs, the same way as a channel run. Step 0 of a
phase 2 run is the model after phase 1. `cnn3_large` is `cnn3` at twice the
width. Its weight count, against the three experts and their channel at taper
8, from the logged `weights.experts` and `weights.trained`:

| direction | three experts | channel at taper 8 | experts + channel | `cnn3_large` pooled model | pooled − (experts + channel) | `cnn3` pooled model |
|---|---|---|---|---|---|---|
| fwd | 468,222 | 151,632 | 619,854 | 620,362 | +508 | 156,074 |
| bwd | 468,222 | 151,632 | 619,854 | 620,362 | +508 | 156,074 |

The `cnn3_large` pooled model has 620,362 weights and the three experts with
their channel at taper 8 have 619,854, in both directions. The second phase
trains all of the pooled model's weights. A channel arm trains only the
channel, 151,632 weights at taper 8, with the 468,222 expert weights frozen.

## Hypotheses

The plan named two conditions under which the `self` mixer was expected to
weaken, and two references to compare against. They are tested here as
follows.

- **H1, fewer images.** With 1,200 images for the channel, the communicating
  mixers lead the `self` mixer, or lead it by more than with 8,700.
- **H2, narrower taper.** At taper 4 and 2 the communicating mixers lead the
  `self` mixer, or lead it by more than at taper 8.
- **Reference 1, pooled model.** Whether the channel is as accurate as a
  pooled model trained on the same images, at the size of one expert and at
  the size of the experts and channel together.
- **Reference 2, gate.** Whether the channel is more accurate than the best
  of six gates, and whether a gate's accuracy depends on its read point and
  width.

A mixer's **lead over the `self` mixer** is its accuracy minus the accuracy
of the `self` mixer with the same setting, image count, loss, direction,
taper and seed. `rmsnorm_attention` and `mean` are the two communicating
mixers.

## Results

Each trained run is one number (`testbed/results.py`): the median of test
accuracy over the 5 trained epochs around its best joint_val epoch. Step 0 is
the run before any joint training: bagging for a gate or channel arm, the
model after phase 1 for a pooled arm. Values are accuracy on MNIST-M's test
set in points (×100), mean ± SE over the 5 trial seeds. Every difference is
paired by seed, and the bracket after it gives the number of seeds on which
it is above zero. "Averaged over" an axis averages the arms of each seed
first, so n stays 5. With 5 seeds a difference under 2.78 SE is treated as
not established.

### Checks made before reading the results

The job's log has no line starting with `FAILED` and no `failed arms:` list,
and it has 182 per-arm summary lines. The server holds 910 runs with these
tags over the 182 arms that `run.py` builds, each arm with seeds 0 to 4, all
`FINISHED`; no arm is missing, duplicated or incomplete. Every run has 30
joint epochs and an expert cap of 3,600. Within a trial seed, step-0 test
and joint_val accuracy are identical across the 6 gate and 36 channel arms of
every setting and image count, and across the four groups as well.

One thing is not as the design assumed. `pool.digest` identifies the
experts' weights:

| arms | count | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
|---|---|---|---|---|---|---|
| `experts-on-*` arms | 4 | d5810249 | 72f5d231 | cbe47d14 | b11b30da | 499bb3ef |
| gate and channel arms | 168 | dc2c19e8 | 6a488b56 | f0ab3f5e | dec01b31 | 7e381a7c |
| `cnn3` pooled arms | 5 | 3c50983c | 1e7fb4fc | 907668fd | f7af9699 | fab35763 |
| `cnn3_large` pooled arms | 5 | 5c7aa774 | 2877149f | ae5cb720 | cf72d26e | 45e3bbf0 |

The four `experts-on-*` arms used experts with different weights from the
168 gate and channel arms, on every seed. Both sets come from the same recipe
and the same trial seeds. The cached files of the first set are dated 16
November 2026 and those of the second 22 November 2026; this was read from
the file dates in `cache/experts`, not by the analysis script, and why the
two trainings differ was not investigated. The consequence is limited to the
table of the experts on each test set, below.

### The experts alone

Test accuracy of the experts of the `experts-on-*` arms on each dataset's
test set. These are not the weights the gate and channel arms use:

| model | mnist_m | mnist | svhn | usps |
|---|---|---|---|---|
| mnist expert | 42.24 ± 1.46 | 96.81 ± 0.14 | 23.00 ± 1.79 | 69.58 ± 1.56 |
| svhn expert | 30.99 ± 1.75 | 49.11 ± 1.60 | 74.00 ± 1.76 | 50.13 ± 1.89 |
| usps expert | 15.72 ± 0.31 | 47.09 ± 3.02 | 14.18 ± 0.50 | 94.37 ± 0.15 |
| bagging | 38.63 ± 0.66 | 85.15 ± 0.93 | 44.91 ± 3.01 | 87.49 ± 0.64 |

On MNIST-M the experts that the gate and channel arms use can be read from
step 0 of those arms. The table gives them with bagging and with the two
pooled models before their second phase:

| model | accuracy on mnist_m | minus bagging | minus the same model in the `experts-on-mnist_m` arm |
|---|---|---|---|
| mnist expert | 41.99 ± 0.63 | +3.48 ± 0.87 [5/5] | −0.25 ± 1.63 [2/5] |
| svhn expert | 30.17 ± 1.43 | −8.35 ± 1.19 [0/5] | −0.82 ± 1.02 [2/5] |
| usps expert | 17.37 ± 0.70 | −21.14 ± 0.55 [0/5] | +1.65 ± 0.73 [5/5] |
| bagging | 38.51 ± 0.84 |  | −0.12 ± 0.47 [2/5] |
| pooled `cnn3`, first phase only | 53.23 ± 1.11 | +14.72 ± 1.23 [5/5] |  |
| pooled `cnn3_large`, first phase only | 54.36 ± 1.02 | +15.84 ± 1.19 [5/5] |  |

Per seed:

| seed | mnist expert | svhn expert | usps expert | bagging | bagging, `experts-on-mnist_m` arm | pooled `cnn3` | pooled `cnn3_large` |
|---|---|---|---|---|---|---|---|
| 0 | 42.73 | 32.71 | 17.50 | 40.54 | 40.75 | 53.29 | 54.73 |
| 1 | 42.38 | 31.06 | 19.91 | 40.61 | 39.31 | 54.58 | 55.34 |
| 2 | 41.51 | 33.33 | 15.82 | 37.41 | 36.85 | 50.47 | 50.39 |
| 3 | 43.51 | 27.80 | 16.42 | 36.94 | 38.12 | 51.24 | 55.18 |
| 4 | 39.83 | 25.94 | 17.20 | 37.07 | 38.13 | 56.57 | 56.14 |

Each expert is accurate on its own dataset and poor elsewhere, and the USPS
expert is near chance on MNIST-M and SVHN. The two sets of experts do not
differ beyond 2.78 SE on MNIST-M: bagging differs by −0.12 ± 0.47, and the
largest gap, the USPS expert's +1.65 ± 0.73, is on the same side on all 5
seeds but under the bound. The other three columns of the first table
therefore describe experts of the same recipe, not the experts the channel
was trained on.

Bagging of the experts that the channel uses scores 38.51 ± 0.84 and is
3.48 ± 0.87 below the MNIST expert alone, on 5 of 5 seeds. The pooled `cnn3`
model after its first phase scores 53.23 ± 1.11 and the pooled `cnn3_large`
model 54.36 ± 1.02, which is 14.72 ± 1.23 and 15.84 ± 1.19 above bagging, on
5 of 5 seeds each. The larger model is +1.12 ± 0.78 above the smaller, on 3
of 5 seeds, which is not established. Step 0 of every second-phase pooled run
equals the first-phase-only run of its seed and architecture.

### Communication against the `self` mixer

Test accuracy of every channel arm:

| setting | images | loss | direction | taper | `rmsnorm_attention` | `self` | `mean` |
|---|---|---|---|---|---|---|---|
| target | 8,700 | joint loss | fwd | 8 | 74.24 ± 0.22 | 74.87 ± 0.27 | 74.25 ± 0.18 |
| target | 8,700 | joint loss | fwd | 4 | 71.06 ± 0.75 | 72.26 ± 0.69 | 72.65 ± 0.30 |
| target | 8,700 | joint loss | fwd | 2 | 68.25 ± 1.59 | 65.73 ± 1.79 | 66.26 ± 2.02 |
| target | 8,700 | joint loss | bwd | 8 | 75.15 ± 0.77 | 77.30 ± 0.42 | 77.28 ± 0.33 |
| target | 8,700 | joint loss | bwd | 4 | 72.51 ± 0.53 | 72.50 ± 0.85 | 73.56 ± 0.74 |
| target | 8,700 | joint loss | bwd | 2 | 68.55 ± 1.54 | 68.06 ± 1.90 | 67.47 ± 1.56 |
| target | 8,700 | individual loss | fwd | 8 | 75.90 ± 0.31 | 76.77 ± 0.35 | 75.64 ± 0.40 |
| target | 8,700 | individual loss | fwd | 4 | 72.42 ± 0.80 | 74.34 ± 0.81 | 72.82 ± 0.53 |
| target | 8,700 | individual loss | fwd | 2 | 66.30 ± 2.50 | 66.31 ± 1.33 | 64.51 ± 2.55 |
| target | 8,700 | individual loss | bwd | 8 | 78.37 ± 0.55 | 79.60 ± 0.37 | 78.71 ± 0.28 |
| target | 8,700 | individual loss | bwd | 4 | 74.54 ± 0.83 | 74.50 ± 1.33 | 74.74 ± 0.62 |
| target | 8,700 | individual loss | bwd | 2 | 69.22 ± 1.88 | 68.68 ± 2.66 | 68.99 ± 1.73 |
| target | 1,200 | joint loss | fwd | 8 | 62.23 ± 0.60 | 62.59 ± 0.44 | 62.47 ± 0.31 |
| target | 1,200 | joint loss | fwd | 4 | 60.74 ± 0.38 | 61.05 ± 0.36 | 60.51 ± 0.72 |
| target | 1,200 | joint loss | fwd | 2 | 56.02 ± 2.69 | 56.09 ± 1.48 | 57.64 ± 1.53 |
| target | 1,200 | joint loss | bwd | 8 | 62.68 ± 0.53 | 63.61 ± 0.17 | 62.27 ± 1.03 |
| target | 1,200 | joint loss | bwd | 4 | 59.16 ± 1.22 | 59.16 ± 1.18 | 58.85 ± 1.40 |
| target | 1,200 | joint loss | bwd | 2 | 57.37 ± 1.66 | 56.72 ± 2.13 | 56.26 ± 1.89 |
| target | 1,200 | individual loss | fwd | 8 | 65.44 ± 0.40 | 65.07 ± 0.41 | 65.17 ± 0.20 |
| target | 1,200 | individual loss | fwd | 4 | 62.34 ± 1.00 | 63.43 ± 0.44 | 62.96 ± 0.24 |
| target | 1,200 | individual loss | fwd | 2 | 56.90 ± 3.15 | 56.88 ± 2.13 | 55.79 ± 1.77 |
| target | 1,200 | individual loss | bwd | 8 | 66.39 ± 0.38 | 66.95 ± 0.41 | 65.64 ± 0.41 |
| target | 1,200 | individual loss | bwd | 4 | 60.47 ± 1.98 | 63.17 ± 0.93 | 61.15 ± 1.51 |
| target | 1,200 | individual loss | bwd | 2 | 59.42 ± 1.90 | 59.76 ± 1.39 | 57.52 ± 2.17 |
| source | 8,700 | joint loss | fwd | 8 | 49.60 ± 0.93 | 49.63 ± 0.59 | 49.70 ± 0.70 |
| source | 8,700 | joint loss | fwd | 4 | 49.27 ± 0.69 | 49.01 ± 1.07 | 50.29 ± 0.52 |
| source | 8,700 | joint loss | fwd | 2 | 47.89 ± 0.86 | 47.45 ± 1.71 | 47.15 ± 0.71 |
| source | 8,700 | joint loss | bwd | 8 | 50.14 ± 0.67 | 50.79 ± 0.64 | 50.71 ± 0.37 |
| source | 8,700 | joint loss | bwd | 4 | 48.99 ± 1.06 | 49.95 ± 0.75 | 50.21 ± 0.83 |
| source | 8,700 | joint loss | bwd | 2 | 48.41 ± 1.42 | 49.92 ± 1.34 | 49.61 ± 0.93 |
| source | 8,700 | individual loss | fwd | 8 | 49.91 ± 0.80 | 50.74 ± 0.79 | 51.43 ± 0.62 |
| source | 8,700 | individual loss | fwd | 4 | 50.03 ± 0.62 | 50.67 ± 0.55 | 50.58 ± 0.60 |
| source | 8,700 | individual loss | fwd | 2 | 48.69 ± 1.38 | 49.56 ± 0.80 | 49.91 ± 1.31 |
| source | 8,700 | individual loss | bwd | 8 | 52.35 ± 0.75 | 52.74 ± 0.45 | 52.12 ± 0.94 |
| source | 8,700 | individual loss | bwd | 4 | 50.58 ± 1.15 | 51.08 ± 0.67 | 51.51 ± 0.99 |
| source | 8,700 | individual loss | bwd | 2 | 50.34 ± 0.40 | 51.06 ± 1.01 | 50.93 ± 1.25 |
| source | 1,200 | joint loss | fwd | 8 | 47.64 ± 0.62 | 48.08 ± 0.86 | 47.10 ± 0.74 |
| source | 1,200 | joint loss | fwd | 4 | 47.65 ± 0.33 | 48.75 ± 0.67 | 47.85 ± 0.78 |
| source | 1,200 | joint loss | fwd | 2 | 44.75 ± 1.50 | 47.51 ± 1.08 | 46.12 ± 1.41 |
| source | 1,200 | joint loss | bwd | 8 | 46.95 ± 1.14 | 47.31 ± 0.72 | 47.95 ± 0.82 |
| source | 1,200 | joint loss | bwd | 4 | 45.15 ± 0.86 | 47.86 ± 0.67 | 45.98 ± 0.60 |
| source | 1,200 | joint loss | bwd | 2 | 45.24 ± 0.96 | 46.03 ± 0.96 | 45.67 ± 1.02 |
| source | 1,200 | individual loss | fwd | 8 | 49.40 ± 0.68 | 49.39 ± 0.71 | 49.11 ± 0.59 |
| source | 1,200 | individual loss | fwd | 4 | 48.81 ± 0.74 | 49.38 ± 0.68 | 49.68 ± 0.61 |
| source | 1,200 | individual loss | fwd | 2 | 47.05 ± 1.71 | 47.78 ± 1.38 | 48.58 ± 1.63 |
| source | 1,200 | individual loss | bwd | 8 | 49.05 ± 0.93 | 49.68 ± 0.68 | 49.94 ± 0.70 |
| source | 1,200 | individual loss | bwd | 4 | 48.63 ± 1.19 | 49.31 ± 0.67 | 48.93 ± 1.35 |
| source | 1,200 | individual loss | bwd | 2 | 48.35 ± 0.41 | 49.10 ± 0.92 | 47.82 ± 1.02 |

Lead over the `self` mixer in every cell. The bracket is the number of seeds
on which the communicating mixer is ahead:

| setting | images | loss | direction | taper | `rmsnorm_attention` − `self` | `mean` − `self` |
|---|---|---|---|---|---|---|
| target | 8,700 | joint loss | fwd | 8 | −0.63 ± 0.40 [1/5] | −0.62 ± 0.40 [2/5] |
| target | 8,700 | joint loss | fwd | 4 | −1.20 ± 0.81 [1/5] | +0.39 ± 0.41 [3/5] |
| target | 8,700 | joint loss | fwd | 2 | +2.52 ± 2.30 [4/5] | +0.53 ± 2.76 [3/5] |
| target | 8,700 | joint loss | bwd | 8 | −2.15 ± 0.55 [0/5] | −0.02 ± 0.24 [1/5] |
| target | 8,700 | joint loss | bwd | 4 | +0.01 ± 0.90 [1/5] | +1.06 ± 1.48 [3/5] |
| target | 8,700 | joint loss | bwd | 2 | +0.49 ± 0.79 [4/5] | −0.59 ± 1.70 [2/5] |
| target | 8,700 | individual loss | fwd | 8 | −0.87 ± 0.64 [1/5] | −1.13 ± 0.42 [0/5] |
| target | 8,700 | individual loss | fwd | 4 | −1.92 ± 0.75 [0/5] | −1.52 ± 0.58 [1/5] |
| target | 8,700 | individual loss | fwd | 2 | −0.01 ± 2.93 [2/5] | −1.80 ± 1.46 [1/5] |
| target | 8,700 | individual loss | bwd | 8 | −1.22 ± 0.50 [1/5] | −0.88 ± 0.31 [0/5] |
| target | 8,700 | individual loss | bwd | 4 | +0.04 ± 2.02 [2/5] | +0.24 ± 1.75 [2/5] |
| target | 8,700 | individual loss | bwd | 2 | +0.53 ± 1.01 [3/5] | +0.30 ± 2.17 [3/5] |
| target | 1,200 | joint loss | fwd | 8 | −0.36 ± 0.36 [1/5] | −0.12 ± 0.41 [2/5] |
| target | 1,200 | joint loss | fwd | 4 | −0.31 ± 0.34 [2/5] | −0.54 ± 0.55 [3/5] |
| target | 1,200 | joint loss | fwd | 2 | −0.07 ± 3.02 [2/5] | +1.55 ± 1.88 [3/5] |
| target | 1,200 | joint loss | bwd | 8 | −0.93 ± 0.58 [1/5] | −1.34 ± 1.08 [2/5] |
| target | 1,200 | joint loss | bwd | 4 | −0.00 ± 2.33 [2/5] | −0.31 ± 2.56 [3/5] |
| target | 1,200 | joint loss | bwd | 2 | +0.65 ± 0.94 [4/5] | −0.45 ± 1.59 [3/5] |
| target | 1,200 | individual loss | fwd | 8 | +0.37 ± 0.21 [4/5] | +0.10 ± 0.41 [3/5] |
| target | 1,200 | individual loss | fwd | 4 | −1.08 ± 1.17 [2/5] | −0.47 ± 0.39 [2/5] |
| target | 1,200 | individual loss | fwd | 2 | +0.02 ± 3.52 [2/5] | −1.09 ± 1.17 [1/5] |
| target | 1,200 | individual loss | bwd | 8 | −0.56 ± 0.34 [1/5] | −1.31 ± 0.38 [0/5] |
| target | 1,200 | individual loss | bwd | 4 | −2.70 ± 2.86 [2/5] | −2.02 ± 2.34 [2/5] |
| target | 1,200 | individual loss | bwd | 2 | −0.34 ± 0.98 [3/5] | −2.24 ± 2.53 [3/5] |
| source | 8,700 | joint loss | fwd | 8 | −0.02 ± 0.64 [2/5] | +0.07 ± 0.29 [3/5] |
| source | 8,700 | joint loss | fwd | 4 | +0.26 ± 0.50 [3/5] | +1.28 ± 0.67 [4/5] |
| source | 8,700 | joint loss | fwd | 2 | +0.45 ± 1.92 [3/5] | −0.30 ± 1.12 [3/5] |
| source | 8,700 | joint loss | bwd | 8 | −0.66 ± 0.67 [1/5] | −0.09 ± 0.39 [2/5] |
| source | 8,700 | joint loss | bwd | 4 | −0.96 ± 0.62 [1/5] | +0.26 ± 0.78 [4/5] |
| source | 8,700 | joint loss | bwd | 2 | −1.51 ± 1.74 [1/5] | −0.31 ± 1.29 [2/5] |
| source | 8,700 | individual loss | fwd | 8 | −0.83 ± 0.63 [1/5] | +0.70 ± 0.48 [4/5] |
| source | 8,700 | individual loss | fwd | 4 | −0.64 ± 0.44 [1/5] | −0.09 ± 0.36 [2/5] |
| source | 8,700 | individual loss | fwd | 2 | −0.87 ± 1.83 [3/5] | +0.35 ± 1.03 [4/5] |
| source | 8,700 | individual loss | bwd | 8 | −0.39 ± 0.58 [2/5] | −0.62 ± 0.66 [1/5] |
| source | 8,700 | individual loss | bwd | 4 | −0.50 ± 0.79 [2/5] | +0.43 ± 0.58 [3/5] |
| source | 8,700 | individual loss | bwd | 2 | −0.71 ± 0.74 [2/5] | −0.13 ± 1.13 [3/5] |
| source | 1,200 | joint loss | fwd | 8 | −0.44 ± 0.63 [2/5] | −0.98 ± 0.60 [2/5] |
| source | 1,200 | joint loss | fwd | 4 | −1.10 ± 0.37 [0/5] | −0.90 ± 0.47 [1/5] |
| source | 1,200 | joint loss | fwd | 2 | −2.76 ± 1.98 [1/5] | −1.38 ± 0.99 [1/5] |
| source | 1,200 | joint loss | bwd | 8 | −0.36 ± 0.51 [2/5] | +0.63 ± 0.15 [5/5] |
| source | 1,200 | joint loss | bwd | 4 | −2.70 ± 0.48 [0/5] | −1.88 ± 0.65 [0/5] |
| source | 1,200 | joint loss | bwd | 2 | −0.79 ± 1.32 [2/5] | −0.36 ± 1.21 [3/5] |
| source | 1,200 | individual loss | fwd | 8 | +0.01 ± 0.29 [3/5] | −0.28 ± 0.44 [3/5] |
| source | 1,200 | individual loss | fwd | 4 | −0.58 ± 0.38 [1/5] | +0.30 ± 0.52 [4/5] |
| source | 1,200 | individual loss | fwd | 2 | −0.74 ± 1.39 [1/5] | +0.80 ± 0.82 [3/5] |
| source | 1,200 | individual loss | bwd | 8 | −0.63 ± 0.56 [1/5] | +0.26 ± 0.10 [4/5] |
| source | 1,200 | individual loss | bwd | 4 | −0.68 ± 1.11 [3/5] | −0.38 ± 1.04 [2/5] |
| source | 1,200 | individual loss | bwd | 2 | −0.74 ± 0.72 [1/5] | −1.28 ± 1.05 [1/5] |

Of the 48 cells of `rmsnorm_attention`, 37 have a lead below zero. None is
above zero beyond 2.78 SE and 3 are below it beyond 2.78 SE. It is ahead on
all 5 seeds in no cell and behind on all 5 in 4. Of the 48 cells of `mean`,
31 are below zero, 3 of them beyond 2.78 SE, and 1 is above zero beyond 2.78
SE. That one cell is the source setting with 1,200 images, joint loss,
backward exchange and taper 8, at +0.63 ± 0.15 on 5 of 5 seeds. It is one of
96 tests, and the same cell at taper 4 is −1.88 ± 0.65 on 0 of 5 seeds, so it
is not counted as an effect.

The lead at each taper, averaged over loss and direction:

| setting | images | mixer | taper 8 | taper 4 | taper 2 |
|---|---|---|---|---|---|
| target | 8,700 | `rmsnorm_attention` | −1.22 ± 0.34 [0/5] | −0.77 ± 0.82 [2/5] | +0.88 ± 1.14 [3/5] |
| target | 8,700 | `mean` | −0.66 ± 0.17 [0/5] | +0.04 ± 0.88 [2/5] | −0.39 ± 1.22 [2/5] |
| target | 1,200 | `rmsnorm_attention` | −0.37 ± 0.25 [2/5] | −1.02 ± 1.46 [2/5] | +0.06 ± 1.84 [3/5] |
| target | 1,200 | `mean` | −0.66 ± 0.35 [1/5] | −0.83 ± 1.37 [2/5] | −0.56 ± 0.51 [3/5] |
| source | 8,700 | `rmsnorm_attention` | −0.48 ± 0.39 [2/5] | −0.46 ± 0.14 [0/5] | −0.66 ± 0.69 [2/5] |
| source | 8,700 | `mean` | +0.01 ± 0.10 [1/5] | +0.47 ± 0.36 [4/5] | −0.10 ± 0.34 [2/5] |
| source | 1,200 | `rmsnorm_attention` | −0.35 ± 0.18 [0/5] | −1.27 ± 0.17 [0/5] | −1.26 ± 0.74 [2/5] |
| source | 1,200 | `mean` | −0.09 ± 0.11 [2/5] | −0.71 ± 0.27 [1/5] | −0.56 ± 0.39 [1/5] |

The change of that lead when the taper is lowered:

| setting | images | mixer | taper 4 − taper 8 | taper 2 − taper 8 |
|---|---|---|---|---|
| target | 8,700 | `rmsnorm_attention` | +0.45 ± 0.83 [3/5] | +2.10 ± 1.27 [4/5] |
| target | 8,700 | `mean` | +0.71 ± 0.87 [3/5] | +0.27 ± 1.36 [3/5] |
| target | 1,200 | `rmsnorm_attention` | −0.66 ± 1.55 [3/5] | +0.43 ± 1.88 [3/5] |
| target | 1,200 | `mean` | −0.17 ± 1.43 [3/5] | +0.11 ± 0.83 [3/5] |
| source | 8,700 | `rmsnorm_attention` | +0.02 ± 0.31 [3/5] | −0.19 ± 0.84 [3/5] |
| source | 8,700 | `mean` | +0.45 ± 0.37 [4/5] | −0.11 ± 0.38 [2/5] |
| source | 1,200 | `rmsnorm_attention` | −0.91 ± 0.11 [0/5] | −0.90 ± 0.88 [2/5] |
| source | 1,200 | `mean` | −0.62 ± 0.24 [1/5] | −0.46 ± 0.43 [1/5] |
| both | both | `rmsnorm_attention` | −0.27 ± 0.56 [2/5] | +0.36 ± 1.02 [3/5] |
| both | both | `mean` | +0.09 ± 0.66 [3/5] | −0.05 ± 0.67 [3/5] |

**Does the lead change with the taper?** At taper 8 with 8,700 target
images the `self` mixer is ahead of both communicating mixers beyond 2.78 SE:
−1.22 ± 0.34 for `rmsnorm_attention` and −0.66 ± 0.17 for `mean`, each on 0
of 5 seeds. The first experiment found the same sign. At taper 4 and 2 no
lead in any setting is above zero beyond 2.78 SE. Two are below zero beyond
it, both for `rmsnorm_attention` at taper 4 in the source setting: −0.46 ±
0.14 with 8,700 images and −1.27 ± 0.17 with 1,200, each on 0 of 5 seeds. Only
one change of the lead with the taper is established, and it is a fall: in
the source setting with 1,200 images the lead of `rmsnorm_attention` at taper
4 is 0.91 ± 0.11 lower than at taper 8, on 5 of 5 seeds. The largest rise,
+2.10 ± 1.27 on 4 of 5 seeds for `rmsnorm_attention` at taper 2 with 8,700
target images, is under 2.78 SE. Over all four groups the change from taper
8 to taper 2 is +0.36 ± 1.02 for `rmsnorm_attention` and −0.05 ± 0.67 for
`mean`. H2 is not supported. At taper 2 single arms have an SE of up to 3.15
points and the averaged leads an SE of 0.34 to 1.84, so a change of the lead
of one or two points at taper 2 cannot be excluded by this data.

The lead at each image count, averaged over loss, direction and taper, and
its change:

| setting | mixer | 8,700 images | 1,200 images | 1,200 − 8,700 |
|---|---|---|---|---|
| target | `rmsnorm_attention` | −0.37 ± 0.36 [2/5] | −0.44 ± 0.60 [1/5] | −0.08 ± 0.26 [2/5] |
| target | `mean` | −0.34 ± 0.56 [2/5] | −0.69 ± 0.50 [2/5] | −0.35 ± 0.27 [2/5] |
| source | `rmsnorm_attention` | −0.53 ± 0.24 [1/5] | −0.96 ± 0.16 [0/5] | −0.43 ± 0.19 [1/5] |
| source | `mean` | +0.13 ± 0.21 [4/5] | −0.45 ± 0.17 [0/5] | −0.58 ± 0.10 [0/5] |

The same change at each taper:

| setting | mixer | taper 8 | taper 4 | taper 2 |
|---|---|---|---|---|
| target | `rmsnorm_attention` | +0.85 ± 0.19 [5/5] | −0.26 ± 0.69 [3/5] | −0.82 ± 0.92 [2/5] |
| target | `mean` | −0.00 ± 0.24 [3/5] | −0.88 ± 0.76 [1/5] | −0.17 ± 0.77 [2/5] |
| source | `rmsnorm_attention` | +0.12 ± 0.30 [3/5] | −0.81 ± 0.15 [0/5] | −0.59 ± 0.65 [1/5] |
| source | `mean` | −0.11 ± 0.16 [2/5] | −1.18 ± 0.31 [0/5] | −0.46 ± 0.43 [2/5] |

**Does the lead change with the image count?** With 1,200 images no lead is
above zero, in either setting. In the source setting it is lower than with
8,700 images: for `mean` by 0.58 ± 0.10 on 5 of 5 seeds, which is
established, and for `rmsnorm_attention` by 0.43 ± 0.19 on 4 of 5 seeds,
which is not. With 1,200 source images `rmsnorm_attention` is 0.96 ± 0.16
behind the `self` mixer on 5 of 5 seeds. In the target setting the change is
−0.08 ± 0.26 and −0.35 ± 0.27, not established. Taper by taper, one change is
a rise: at taper 8 in the target setting the lead of `rmsnorm_attention` is
0.85 ± 0.19 higher with 1,200 images than with 8,700, on 5 of 5 seeds, which
moves it from −1.22 to −0.37 and leaves it below zero. Two changes at taper
4 in the source setting are falls beyond 2.78 SE, −0.81 ± 0.15 and −1.18 ±
0.31, each on 0 of 5 seeds. H1 is not supported: fewer images did not put a
communicating mixer ahead of the `self` mixer, and where the lead moved
beyond 2.78 SE it moved down in three cases and up in one.

### The taper

Trained weights of the channel, from `weights.trained`:

| taper | fwd, `rmsnorm_attention` | fwd, `self` | fwd, `mean` | bwd, `rmsnorm_attention` | bwd, `self` | bwd, `mean` | share of the count at taper 8 |
|---|---|---|---|---|---|---|---|
| 8 | 151,632 | 151,632 | 151,632 | 151,632 | 151,632 | 151,632 | 1.000 |
| 4 | 75,960 | 75,960 | 75,960 | 75,960 | 75,960 | 75,960 | 0.501 |
| 2 | 38,124 | 38,124 | 38,124 | 38,124 | 38,124 | 38,124 | 0.251 |

Accuracy at each taper, averaged over loss and direction:

| setting | images | mixer | taper 8 | taper 4 | taper 2 | taper 4 − taper 8 | taper 2 − taper 8 | taper 2 − taper 4 |
|---|---|---|---|---|---|---|---|---|
| target | 8,700 | `rmsnorm_attention` | 75.91 ± 0.32 | 72.64 ± 0.32 | 68.08 ± 1.44 | −3.28 ± 0.51 [0/5] | −7.84 ± 1.42 [0/5] | −4.56 ± 1.61 [1/5] |
| target | 8,700 | `self` | 77.13 ± 0.28 | 73.40 ± 0.72 | 67.20 ± 0.71 | −3.73 ± 0.58 [0/5] | −9.94 ± 0.57 [0/5] | −6.20 ± 0.97 [0/5] |
| target | 8,700 | `mean` | 76.47 ± 0.24 | 73.44 ± 0.27 | 66.81 ± 1.23 | −3.03 ± 0.36 [0/5] | −9.67 ± 1.26 [0/5] | −6.64 ± 1.01 [0/5] |
| target | 1,200 | `rmsnorm_attention` | 64.19 ± 0.34 | 60.68 ± 0.97 | 57.43 ± 1.83 | −3.51 ± 1.00 [0/5] | −6.76 ± 1.90 [0/5] | −3.25 ± 2.21 [1/5] |
| target | 1,200 | `self` | 64.55 ± 0.23 | 61.70 ± 0.54 | 57.36 ± 0.71 | −2.85 ± 0.59 [0/5] | −7.19 ± 0.55 [0/5] | −4.34 ± 0.99 [0/5] |
| target | 1,200 | `mean` | 63.89 ± 0.44 | 60.87 ± 0.86 | 56.80 ± 0.83 | −3.02 ± 0.89 [0/5] | −7.08 ± 0.79 [0/5] | −4.06 ± 0.71 [0/5] |
| source | 8,700 | `rmsnorm_attention` | 50.50 ± 0.70 | 49.72 ± 0.78 | 48.83 ± 0.50 | −0.78 ± 0.37 [1/5] | −1.67 ± 0.37 [0/5] | −0.89 ± 0.58 [1/5] |
| source | 8,700 | `self` | 50.97 ± 0.53 | 50.18 ± 0.70 | 49.50 ± 1.08 | −0.80 ± 0.17 [0/5] | −1.48 ± 0.63 [1/5] | −0.68 ± 0.53 [2/5] |
| source | 8,700 | `mean` | 50.99 ± 0.62 | 50.65 ± 0.72 | 49.40 ± 0.94 | −0.34 ± 0.32 [2/5] | −1.59 ± 0.54 [0/5] | −1.25 ± 0.34 [0/5] |
| source | 1,200 | `rmsnorm_attention` | 48.26 ± 0.68 | 47.56 ± 0.55 | 46.35 ± 0.80 | −0.70 ± 0.15 [0/5] | −1.91 ± 0.60 [0/5] | −1.21 ± 0.63 [2/5] |
| source | 1,200 | `self` | 48.62 ± 0.64 | 48.83 ± 0.51 | 47.60 ± 0.96 | +0.21 ± 0.18 [3/5] | −1.01 ± 0.42 [1/5] | −1.22 ± 0.48 [1/5] |
| source | 1,200 | `mean` | 48.53 ± 0.61 | 48.11 ± 0.72 | 47.05 ± 1.06 | −0.41 ± 0.24 [1/5] | −1.48 ± 0.66 [1/5] | −1.07 ± 0.44 [1/5] |

The same comparison under each loss and direction, averaged over the three
mixers:

| setting | images | joint loss, fwd | joint loss, bwd | individual loss, fwd | individual loss, bwd |
|---|---|---|---|---|---|
| target | 8,700 | −7.71 ± 1.02 [0/5] | −8.55 ± 1.26 [0/5] | −10.39 ± 1.72 [0/5] | −9.93 ± 1.75 [0/5] |
| target | 1,200 | −5.84 ± 1.23 [0/5] | −6.07 ± 1.66 [0/5] | −8.70 ± 1.86 [0/5] | −7.42 ± 1.50 [0/5] |
| source | 8,700 | −2.15 ± 0.36 [0/5] | −1.23 ± 0.58 [1/5] | −1.31 ± 0.63 [1/5] | −1.63 ± 0.37 [0/5] |
| source | 1,200 | −1.48 ± 0.87 [1/5] | −1.76 ± 0.43 [0/5] | −1.50 ± 1.00 [1/5] | −1.14 ± 0.32 [0/5] |

The trained weight count of the channel halves with the taper: 151,632 at
taper 8, 75,960 at taper 4 and 38,124 at taper 2, a share of 0.501 and 0.251
of the count at taper 8. It is the same for the three mixers and both
directions.

Lowering the taper lowers accuracy for every mixer. In the target setting
taper 4 costs 2.85 to 3.73 points and taper 2 costs 6.76 to 9.94 points
against taper 8, on 0 of 5 seeds above zero in all twelve comparisons and
beyond 2.78 SE in all twelve. In the source setting the cost is smaller:
taper 2 is 1.01 to 1.91 points below taper 8, beyond 2.78 SE for
`rmsnorm_attention` at both image counts and for `mean` with 8,700 images,
and under it in the other three comparisons. Taper 4 in the source setting is
between +0.21 and −0.80 against taper 8, and two of those six differences are
beyond 2.78 SE, both falls. Cell by cell, taper 2 is below taper 8 in all 48
cells, and beyond 2.78 SE in 14 of the 24 cells with 8,700 images and 11 of
the 24 with 1,200.

The three mixers lose about the same amount. In the target setting with
8,700 images the `self` mixer loses 9.94 ± 0.57 from taper 8 to taper 2,
`mean` 9.67 ± 1.26 and `rmsnorm_attention` 7.84 ± 1.42. The script does not
test these losses against each other directly; the table of the change of
the lead above is that test, and it is not established.

### The channel against the pooled models trained on the same images

The pooled models before and after their second phase:

| setting | images | architecture | trained weights | before the second phase | after the second phase | after − before |
|---|---|---|---|---|---|---|
| target | 8,700 | `cnn3` | 156,074 | 53.23 ± 1.11 | 87.76 ± 0.38 | +34.53 ± 0.93 [5/5] |
| target | 8,700 | `cnn3_large` | 620,362 | 54.36 ± 1.02 | 89.58 ± 0.11 | +35.22 ± 1.01 [5/5] |
| target | 1,200 | `cnn3` | 156,074 | 53.23 ± 1.11 | 76.23 ± 0.22 | +23.00 ± 1.24 [5/5] |
| target | 1,200 | `cnn3_large` | 620,362 | 54.36 ± 1.02 | 78.12 ± 0.15 | +23.76 ± 1.01 [5/5] |
| source | 8,700 | `cnn3` | 156,074 | 53.23 ± 1.11 | 54.73 ± 0.74 | +1.49 ± 1.32 [4/5] |
| source | 8,700 | `cnn3_large` | 620,362 | 54.36 ± 1.02 | 55.50 ± 0.64 | +1.14 ± 1.25 [2/5] |
| source | 1,200 | `cnn3` | 156,074 | 53.23 ± 1.11 | 52.68 ± 0.68 | −0.55 ± 0.93 [2/5] |
| source | 1,200 | `cnn3_large` | 620,362 | 54.36 ± 1.02 | 53.76 ± 0.56 | −0.60 ± 0.76 [2/5] |

| setting | images | `cnn3_large` − `cnn3` |
|---|---|---|
| target | 8,700 | +1.82 ± 0.30 [5/5] |
| target | 1,200 | +1.89 ± 0.30 [5/5] |
| source | 8,700 | +0.77 ± 1.01 [3/5] |
| source | 1,200 | +1.08 ± 0.24 [5/5] |

The 36 channel arms of each setting and image count against each pooled
model after its second phase:

| setting | images | pooled model | pooled accuracy | least accurate channel arm − pooled | most accurate channel arm − pooled | channel arms above pooled | above beyond 2.78 SE | below beyond 2.78 SE |
|---|---|---|---|---|---|---|---|---|
| target | 8,700 | `cnn3` | 87.76 ± 0.38 | −23.25 ± 2.76 [0/5] | −8.16 ± 0.38 [0/5] | 0 | 0 | 36 |
| target | 8,700 | `cnn3_large` | 89.58 ± 0.11 | −25.07 ± 2.58 [0/5] | −9.98 ± 0.38 [0/5] | 0 | 0 | 36 |
| target | 1,200 | `cnn3` | 76.23 ± 0.22 | −20.44 ± 1.82 [0/5] | −9.29 ± 0.61 [0/5] | 0 | 0 | 36 |
| target | 1,200 | `cnn3_large` | 78.12 ± 0.15 | −22.33 ± 1.85 [0/5] | −11.17 ± 0.36 [0/5] | 0 | 0 | 36 |
| source | 8,700 | `cnn3` | 54.73 ± 0.74 | −7.57 ± 0.56 [0/5] | −1.99 ± 0.59 [0/5] | 0 | 0 | 33 |
| source | 8,700 | `cnn3_large` | 55.50 ± 0.64 | −8.34 ± 0.72 [0/5] | −2.76 ± 0.62 [0/5] | 0 | 0 | 36 |
| source | 1,200 | `cnn3` | 52.68 ± 0.68 | −7.93 ± 1.09 [0/5] | −2.74 ± 0.88 [0/5] | 0 | 0 | 33 |
| source | 1,200 | `cnn3_large` | 53.76 ± 0.56 | −9.01 ± 1.26 [0/5] | −3.82 ± 0.75 [0/5] | 0 | 0 | 36 |

The channel arm with the highest joint_val accuracy, mean over seeds, in
each setting and image count:

| setting | images | channel arm | joint_val accuracy | test accuracy | minus bagging | minus pooled `cnn3` after its second phase | minus pooled `cnn3_large` after its second phase | minus pooled `cnn3`, first phase only | minus pooled `cnn3_large`, first phase only |
|---|---|---|---|---|---|---|---|---|---|
| target | 8,700 | `target8700-per_expert-bwd-self-r8` | 78.38 ± 0.32 | 79.60 ± 0.37 | +41.08 ± 1.19 [5/5] | −8.16 ± 0.38 [0/5] | −9.98 ± 0.38 [0/5] | +26.36 ± 1.25 [5/5] | +25.24 ± 1.23 [5/5] |
| target | 1,200 | `target1200-per_expert-bwd-self-r8` | 65.45 ± 0.41 | 66.95 ± 0.41 | +28.43 ± 0.87 [5/5] | −9.29 ± 0.61 [0/5] | −11.17 ± 0.36 [0/5] | +13.71 ± 0.81 [5/5] | +12.59 ± 0.82 [5/5] |
| source | 8,700 | `source8700-per_expert-bwd-self-r8` | 51.10 ± 0.51 | 52.74 ± 0.45 | +14.23 ± 0.75 [5/5] | −1.99 ± 0.59 [0/5] | −2.76 ± 0.62 [0/5] | −0.49 ± 1.46 [3/5] | −1.62 ± 1.23 [1/5] |
| source | 1,200 | `source1200-per_expert-bwd-mean-r8` | 47.97 ± 0.64 | 49.94 ± 0.70 | +11.43 ± 0.71 [5/5] | −2.74 ± 0.88 [0/5] | −3.82 ± 0.75 [0/5] | −3.29 ± 1.42 [0/5] | −4.42 ± 1.35 [0/5] |

At taper 8, averaged over direction, channel minus the pooled `cnn3_large`
model after its second phase:

| setting | images | loss | `rmsnorm_attention` | `self` | `mean` |
|---|---|---|---|---|---|
| target | 8,700 | joint loss | −14.88 ± 0.48 [0/5] | −13.49 ± 0.27 [0/5] | −13.81 ± 0.20 [0/5] |
| target | 8,700 | individual loss | −12.45 ± 0.43 [0/5] | −11.40 ± 0.30 [0/5] | −12.40 ± 0.39 [0/5] |
| target | 1,200 | joint loss | −15.66 ± 0.48 [0/5] | −15.02 ± 0.20 [0/5] | −15.75 ± 0.66 [0/5] |
| target | 1,200 | individual loss | −12.20 ± 0.29 [0/5] | −12.11 ± 0.21 [0/5] | −12.71 ± 0.35 [0/5] |
| source | 8,700 | joint loss | −5.62 ± 0.59 [0/5] | −5.28 ± 0.38 [0/5] | −5.29 ± 0.28 [0/5] |
| source | 8,700 | individual loss | −4.37 ± 0.34 [0/5] | −3.76 ± 0.30 [0/5] | −3.72 ± 0.45 [0/5] |
| source | 1,200 | joint loss | −6.46 ± 0.52 [0/5] | −6.06 ± 0.57 [0/5] | −6.24 ± 0.66 [0/5] |
| source | 1,200 | individual loss | −4.53 ± 0.98 [0/5] | −4.22 ± 0.78 [0/5] | −4.24 ± 0.64 [0/5] |

The same against the pooled `cnn3` model:

| setting | images | loss | `rmsnorm_attention` | `self` | `mean` |
|---|---|---|---|---|---|
| target | 8,700 | joint loss | −13.06 ± 0.50 [0/5] | −11.67 ± 0.21 [0/5] | −11.99 ± 0.29 [0/5] |
| target | 8,700 | individual loss | −10.62 ± 0.66 [0/5] | −9.57 ± 0.30 [0/5] | −10.58 ± 0.48 [0/5] |
| target | 1,200 | joint loss | −13.78 ± 0.64 [0/5] | −13.13 ± 0.31 [0/5] | −13.86 ± 0.82 [0/5] |
| target | 1,200 | individual loss | −10.32 ± 0.47 [0/5] | −10.22 ± 0.47 [0/5] | −10.83 ± 0.49 [0/5] |
| source | 8,700 | joint loss | −4.85 ± 0.68 [0/5] | −4.51 ± 0.88 [0/5] | −4.52 ± 0.86 [0/5] |
| source | 8,700 | individual loss | −3.60 ± 0.97 [0/5] | −2.99 ± 0.92 [0/5] | −2.95 ± 1.04 [0/5] |
| source | 1,200 | joint loss | −5.38 ± 0.61 [0/5] | −4.98 ± 0.61 [0/5] | −5.16 ± 0.77 [0/5] |
| source | 1,200 | individual loss | −3.45 ± 1.11 [0/5] | −3.14 ± 0.89 [0/5] | −3.16 ± 0.73 [0/5] |

No channel arm is as accurate as a pooled model trained on the same images.
All 36 channel arms are below both pooled models in all four groups, and
below the `cnn3_large` model beyond 2.78 SE in every case. In the target
setting the most accurate channel arm is 8.16 ± 0.38 below the pooled `cnn3`
model and 9.98 ± 0.38 below the pooled `cnn3_large` model with 8,700 images,
and 9.29 ± 0.61 and 11.17 ± 0.36 below with 1,200, on 0 of 5 seeds ahead in
each case. In the source setting it is 1.99 ± 0.59 and 2.76 ± 0.62 below with
8,700 images, and 2.74 ± 0.88 and 3.82 ± 0.75 below with 1,200, again on 0 of
5 seeds. Against the pooled `cnn3` model in the source setting, 33 of the 36
arms are below beyond 2.78 SE at each image count.

The second phase is what separates the settings. On target images it raises
the pooled models by 34.53 ± 0.93 and 35.22 ± 1.01 points with 8,700 images
and by 23.00 ± 1.24 and 23.76 ± 1.01 with 1,200. On source images it changes
them by +1.49 ± 1.32, +1.14 ± 1.25, −0.55 ± 0.93 and −0.60 ± 0.76, none of
which is established. So in the source setting the comparison can also be
made with the pooled model after its first phase only, which never saw the
channel's images. The best channel arm is then −0.49 ± 1.46 and −1.62 ± 1.23
against the two pooled models with 8,700 images, not established, and −3.29
± 1.42 and −4.42 ± 1.35 with 1,200 images, of which only the second is
beyond 2.78 SE.

The pooled `cnn3_large` model is more accurate than the pooled `cnn3` model
after the second phase by 1.82 ± 0.30 and 1.89 ± 0.30 in the target setting
and by 1.08 ± 0.24 in the source setting with 1,200 images, on 5 of 5 seeds
each. With 8,700 source images the difference, +0.77 ± 1.01, is not
established. A pooled model of one expert's size, with 156,074 weights, is
already ahead of three experts and a channel.

### The channel against the gate

All six gates of each setting and image count. Trained weights are the
gate's. The last column marks the gate with the highest joint_val accuracy,
mean over seeds:

| setting | images | read point | width | trained weights | joint_val accuracy | test accuracy | minus bagging | highest joint_val |
|---|---|---|---|---|---|---|---|---|
| target | 8,700 | stage1 | 8 | 98,403 | 48.10 ± 0.78 | 49.55 ± 0.88 | +11.04 ± 1.13 [5/5] |  |
| target | 8,700 | stage1 | 32 | 393,603 | 48.14 ± 0.77 | 49.59 ± 0.90 | +11.08 ± 1.12 [5/5] |  |
| target | 8,700 | stage2 | 8 | 49,251 | 48.28 ± 0.70 | 50.12 ± 0.82 | +11.61 ± 1.07 [5/5] |  |
| target | 8,700 | stage2 | 32 | 196,995 | 48.69 ± 0.76 | 50.31 ± 0.83 | +11.79 ± 1.02 [5/5] |  |
| target | 8,700 | stage3 | 8 | 24,675 | 48.72 ± 0.74 | 50.54 ± 0.84 | +12.03 ± 1.08 [5/5] |  |
| target | 8,700 | stage3 | 32 | 98,691 | 49.18 ± 0.62 | 50.92 ± 0.81 | +12.41 ± 1.01 [5/5] | yes |
| target | 1,200 | stage1 | 8 | 98,403 | 46.81 ± 0.86 | 48.57 ± 0.95 | +10.06 ± 1.09 [5/5] |  |
| target | 1,200 | stage1 | 32 | 393,603 | 46.81 ± 0.87 | 48.35 ± 0.96 | +9.84 ± 1.12 [5/5] |  |
| target | 1,200 | stage2 | 8 | 49,251 | 46.82 ± 0.85 | 48.50 ± 1.02 | +9.99 ± 1.15 [5/5] |  |
| target | 1,200 | stage2 | 32 | 196,995 | 46.67 ± 0.77 | 48.23 ± 0.89 | +9.71 ± 1.01 [5/5] |  |
| target | 1,200 | stage3 | 8 | 24,675 | 46.83 ± 0.79 | 48.76 ± 0.92 | +10.25 ± 1.04 [5/5] |  |
| target | 1,200 | stage3 | 32 | 98,691 | 47.24 ± 0.79 | 49.19 ± 0.88 | +10.67 ± 0.97 [5/5] | yes |
| source | 8,700 | stage1 | 8 | 98,403 | 37.27 ± 0.95 | 38.77 ± 1.07 | +0.25 ± 1.02 [2/5] |  |
| source | 8,700 | stage1 | 32 | 393,603 | 37.45 ± 0.91 | 38.99 ± 1.07 | +0.48 ± 1.06 [3/5] |  |
| source | 8,700 | stage2 | 8 | 49,251 | 39.92 ± 0.80 | 41.11 ± 0.92 | +2.60 ± 0.79 [5/5] |  |
| source | 8,700 | stage2 | 32 | 196,995 | 40.69 ± 1.17 | 41.76 ± 1.27 | +3.24 ± 1.23 [5/5] |  |
| source | 8,700 | stage3 | 8 | 24,675 | 41.17 ± 0.84 | 42.75 ± 0.89 | +4.24 ± 1.11 [5/5] | yes |
| source | 8,700 | stage3 | 32 | 98,691 | 40.92 ± 0.87 | 42.29 ± 0.98 | +3.78 ± 0.79 [5/5] |  |
| source | 1,200 | stage1 | 8 | 98,403 | 36.77 ± 1.29 | 38.30 ± 1.40 | −0.21 ± 1.27 [2/5] |  |
| source | 1,200 | stage1 | 32 | 393,603 | 35.38 ± 1.39 | 37.08 ± 1.50 | −1.44 ± 1.51 [2/5] |  |
| source | 1,200 | stage2 | 8 | 49,251 | 41.35 ± 1.01 | 42.72 ± 1.16 | +4.20 ± 1.02 [5/5] |  |
| source | 1,200 | stage2 | 32 | 196,995 | 39.93 ± 1.48 | 41.19 ± 1.54 | +2.68 ± 1.56 [4/5] |  |
| source | 1,200 | stage3 | 8 | 24,675 | 43.23 ± 0.96 | 44.89 ± 1.03 | +6.37 ± 1.20 [5/5] | yes |
| source | 1,200 | stage3 | 32 | 98,691 | 42.80 ± 0.96 | 44.22 ± 1.03 | +5.71 ± 1.27 [5/5] |  |

Read point and width. The first three columns average over the two widths
and the last over the three read points:

| setting | images | `stage2` − `stage1` | `stage3` − `stage2` | `stage3` − `stage1` | width 32 − width 8 |
|---|---|---|---|---|---|
| target | 8,700 | +0.64 ± 0.20 [5/5] | +0.52 ± 0.07 [5/5] | +1.16 ± 0.23 [5/5] | +0.20 ± 0.07 [5/5] |
| target | 1,200 | −0.10 ± 0.11 [2/5] | +0.61 ± 0.09 [5/5] | +0.51 ± 0.17 [5/5] | −0.02 ± 0.06 [2/5] |
| source | 8,700 | +2.56 ± 0.28 [5/5] | +1.09 ± 0.43 [4/5] | +3.64 ± 0.40 [5/5] | +0.14 ± 0.40 [4/5] |
| source | 1,200 | +4.27 ± 0.14 [5/5] | +2.60 ± 0.71 [5/5] | +6.86 ± 0.79 [5/5] | −1.14 ± 0.30 [0/5] |

| setting | images | `stage1` | `stage2` | `stage3` |
|---|---|---|---|---|
| target | 8,700 | +0.04 ± 0.09 [3/5] | +0.18 ± 0.10 [4/5] | +0.38 ± 0.08 [5/5] |
| target | 1,200 | −0.22 ± 0.08 [1/5] | −0.28 ± 0.15 [2/5] | +0.43 ± 0.10 [5/5] |
| source | 8,700 | +0.22 ± 0.14 [4/5] | +0.64 ± 0.64 [2/5] | −0.46 ± 0.94 [4/5] |
| source | 1,200 | −1.22 ± 0.33 [0/5] | −1.52 ± 0.69 [0/5] | −0.66 ± 0.55 [1/5] |

The 36 channel arms against the gate with the highest joint_val accuracy:

| setting | images | gate | gate accuracy | least accurate channel arm − gate | most accurate channel arm − gate | channel arm with the highest joint_val − gate | channel arms above the gate | above beyond 2.78 SE | below beyond 2.78 SE |
|---|---|---|---|---|---|---|---|---|---|
| target | 8,700 | `target8700-moe-stage3-w32` | 50.92 ± 0.81 | +13.59 ± 2.01 [5/5] | +28.67 ± 0.99 [5/5] | +28.67 ± 0.99 [5/5] | 36 | 36 | 0 |
| target | 1,200 | `target1200-moe-stage3-w32` | 49.19 ± 0.88 | +6.61 ± 1.29 [5/5] | +17.76 ± 1.09 [5/5] | +17.76 ± 1.09 [5/5] | 36 | 35 | 0 |
| source | 8,700 | `source8700-moe-stage3-w8` | 42.75 ± 0.89 | +4.40 ± 0.58 [5/5] | +9.99 ± 0.53 [5/5] | +9.99 ± 0.53 [5/5] | 36 | 36 | 0 |
| source | 1,200 | `source1200-moe-stage3-w8` | 44.89 ± 1.03 | −0.14 ± 2.06 [2/5] | +5.05 ± 0.54 [5/5] | +5.05 ± 0.54 [5/5] | 35 | 23 | 0 |

That gate against the pooled models after their second phase:

| setting | images | gate − pooled `cnn3` | gate − pooled `cnn3_large` |
|---|---|---|---|
| target | 8,700 | −36.83 ± 1.17 [0/5] | −38.66 ± 0.90 [0/5] |
| target | 1,200 | −27.05 ± 0.88 [0/5] | −28.93 ± 1.02 [0/5] |
| source | 8,700 | −11.97 ± 1.01 [0/5] | −12.75 ± 0.68 [0/5] |
| source | 1,200 | −7.79 ± 1.40 [0/5] | −8.87 ± 1.27 [0/5] |

The gate with the highest joint_val accuracy reads `stage3` in all four
groups, at width 32 in the target setting and width 8 in the source setting.
The channel is more accurate than it. With 8,700 images all 36 channel arms
are above the best gate beyond 2.78 SE in both settings, by 13.59 to 28.67
points in the target setting and 4.40 to 9.99 in the source setting. With
1,200 target images all 36 are above it and 35 beyond 2.78 SE. With 1,200
source images 35 of 36 are above it, 23 beyond 2.78 SE, and the least
accurate channel arm is −0.14 ± 2.06 against it. The channel arm with the
highest joint_val accuracy is ahead of the best gate on 5 of 5 seeds in every
group, by 28.67 ± 0.99, 17.76 ± 1.09, 9.99 ± 0.53 and 5.05 ± 0.54.

A gate's accuracy depends on its read point. `stage3` is ahead of `stage1`
on 5 of 5 seeds in every group and beyond 2.78 SE in every group: by 1.16 ±
0.23 and 0.51 ± 0.17 in the target setting and by 3.64 ± 0.40 and 6.86 ± 0.79
in the source setting. In the source setting a gate that reads `stage1` is
not established to be better than bagging at either width or image count
(+0.25 ± 1.02, +0.48 ± 1.06, −0.21 ± 1.27, −1.44 ± 1.51), while every gate in
the target setting is 9.71 to 12.41 points above bagging on 5 of 5 seeds.

The width matters less and not in one direction. Width 32 is 0.20 ± 0.07
above width 8 with 8,700 target images, on 5 of 5 seeds, and 1.14 ± 0.30
below it with 1,200 source images, on 0 of 5 seeds. The other two groups are
within 2.78 SE. More trained weights do not make a more accurate gate: the
gate with the most, 393,603 at `stage1` and width 32, is never the one with
the highest joint_val accuracy, and the one that is has 98,691 or 24,675.
The six gates span 24,675 to 393,603 trained weights and the channel 38,124
to 151,632, so the channel's advantage over the gate in this experiment is
not one of size.

With 1,200 source images the gates are read almost at the start of training,
which the last section shows.

### Joint loss against individual loss

Accuracy under each loss, averaged over direction and taper:

| setting | images | mixer | joint loss | individual loss | individual loss − joint loss |
|---|---|---|---|---|---|
| target | 8,700 | `rmsnorm_attention` | 71.63 ± 0.50 | 72.79 ± 0.50 | +1.16 ± 0.32 [4/5] |
| target | 8,700 | `self` | 71.79 ± 0.34 | 73.37 ± 0.57 | +1.58 ± 0.33 [5/5] |
| target | 8,700 | `mean` | 71.91 ± 0.65 | 72.57 ± 0.47 | +0.65 ± 0.53 [3/5] |
| target | 1,200 | `rmsnorm_attention` | 59.70 ± 0.67 | 61.83 ± 0.65 | +2.13 ± 0.23 [5/5] |
| target | 1,200 | `self` | 59.87 ± 0.41 | 62.54 ± 0.25 | +2.67 ± 0.25 [5/5] |
| target | 1,200 | `mean` | 59.67 ± 0.73 | 61.37 ± 0.56 | +1.70 ± 0.63 [5/5] |
| source | 8,700 | `rmsnorm_attention` | 49.05 ± 0.69 | 50.31 ± 0.62 | +1.26 ± 0.43 [5/5] |
| source | 8,700 | `self` | 49.46 ± 0.93 | 50.97 ± 0.60 | +1.52 ± 0.43 [5/5] |
| source | 8,700 | `mean` | 49.61 ± 0.63 | 51.08 ± 0.85 | +1.47 ± 0.29 [5/5] |
| source | 1,200 | `rmsnorm_attention` | 46.23 ± 0.67 | 48.55 ± 0.72 | +2.32 ± 0.62 [5/5] |
| source | 1,200 | `self` | 47.59 ± 0.65 | 49.11 ± 0.76 | +1.52 ± 0.28 [5/5] |
| source | 1,200 | `mean` | 46.78 ± 0.74 | 49.01 ± 0.83 | +2.23 ± 0.32 [5/5] |

At each direction and taper, averaged over the three mixers:

| setting | images | direction | taper 8 | taper 4 | taper 2 |
|---|---|---|---|---|---|
| target | 8,700 | fwd | +1.65 ± 0.10 [5/5] | +1.20 ± 0.34 [5/5] | −1.04 ± 1.11 [2/5] |
| target | 8,700 | bwd | +2.31 ± 0.31 [5/5] | +1.73 ± 0.23 [5/5] | +0.94 ± 0.55 [4/5] |
| target | 1,200 | fwd | +2.80 ± 0.28 [5/5] | +2.14 ± 0.15 [5/5] | −0.06 ± 0.82 [2/5] |
| target | 1,200 | bwd | +3.47 ± 0.44 [5/5] | +2.54 ± 0.66 [5/5] | +2.12 ± 0.46 [5/5] |
| source | 8,700 | fwd | +1.05 ± 0.36 [4/5] | +0.91 ± 0.23 [4/5] | +1.89 ± 0.35 [5/5] |
| source | 8,700 | bwd | +1.85 ± 0.27 [5/5] | +1.34 ± 0.34 [5/5] | +1.46 ± 0.29 [5/5] |
| source | 1,200 | fwd | +1.69 ± 0.28 [5/5] | +1.21 ± 0.24 [5/5] | +1.68 ± 0.87 [4/5] |
| source | 1,200 | bwd | +2.16 ± 0.78 [4/5] | +2.63 ± 0.86 [5/5] | +2.78 ± 0.40 [5/5] |

The lead over the `self` mixer under each loss, averaged over direction and
taper:

| setting | images | mixer | joint loss | individual loss |
|---|---|---|---|---|
| target | 8,700 | `rmsnorm_attention` | −0.16 ± 0.29 [3/5] | −0.57 ± 0.60 [1/5] |
| target | 8,700 | `mean` | +0.12 ± 0.58 [3/5] | −0.80 ± 0.79 [2/5] |
| target | 1,200 | `rmsnorm_attention` | −0.17 ± 0.61 [3/5] | −0.72 ± 0.63 [1/5] |
| target | 1,200 | `mean` | −0.20 ± 0.58 [2/5] | −1.17 ± 0.55 [0/5] |
| source | 8,700 | `rmsnorm_attention` | −0.41 ± 0.53 [2/5] | −0.66 ± 0.24 [0/5] |
| source | 8,700 | `mean` | +0.15 ± 0.48 [2/5] | +0.10 ± 0.32 [3/5] |
| source | 1,200 | `rmsnorm_attention` | −1.36 ± 0.33 [0/5] | −0.56 ± 0.07 [0/5] |
| source | 1,200 | `mean` | −0.81 ± 0.19 [0/5] | −0.10 ± 0.18 [2/5] |

The individual loss gives a more accurate ensemble than the joint loss. All
twelve averaged differences are above zero, by 0.65 to 2.67 points, and ten
are beyond 2.78 SE. The two that are not are both for `mean` in the target
setting: +0.65 ± 0.53 on 3 of 5 seeds with 8,700 images and +1.70 ± 0.63 on 5
of 5 seeds with 1,200. Cell by cell, the individual loss is ahead in 69 of
the 72 cells and beyond 2.78 SE in 36; it is behind beyond 2.78 SE in none.

The exception is the forward exchange at taper 2 in the target setting,
where the difference is −1.04 ± 1.11 with 8,700 images and −0.06 ± 0.82 with
1,200, each on 2 of 5 seeds. The data cannot say whether the individual loss
helps there.

The `self` mixer gains from the individual loss as the communicating mixers
do, by 1.52 to 2.67 points, so the individual loss does not turn the lead
over the `self` mixer positive. Under the individual loss no averaged lead
is above zero beyond 2.78 SE, and `rmsnorm_attention` with 1,200 source
images is −0.56 ± 0.07, on 0 of 5 seeds. The script does not compute the
paired change of the lead between the two losses, so whether the loss
changes the lead is not tested here.

### Was joint_val accuracy still rising at epoch 30

For each group of arms: where the best joint_val epoch falls, and the mean
accuracy over epochs 26 to 30 minus the mean over epochs 21 to 25, averaged
over the group's arms within each seed:

| setting | images | arms | runs | best joint_val epoch is 30 | 5-epoch window reaches 30 | best joint_val epoch ≤ 5 | median best epoch | joint_val, epochs 26–30 minus 21–25 | test, epochs 26–30 minus 21–25 |
|---|---|---|---|---|---|---|---|---|---|
| target | 8,700 | channel, joint loss | 90 | 21 | 48 | 0 | 28 | +0.67 ± 0.11 [5/5] | +0.70 ± 0.10 [5/5] |
| target | 8,700 | channel, individual loss | 90 | 28 | 56 | 0 | 29 | +0.51 ± 0.08 [5/5] | +0.57 ± 0.07 [5/5] |
| target | 8,700 | gate | 30 | 2 | 2 | 0 | 21.5 | −0.04 ± 0.04 [2/5] | −0.01 ± 0.04 [1/5] |
| target | 8,700 | pooled `cnn3` | 5 | 1 | 2 | 0 | 26 | +0.20 ± 0.15 [4/5] | +0.19 ± 0.09 [5/5] |
| target | 8,700 | pooled `cnn3_large` | 5 | 0 | 1 | 0 | 27 | +0.19 ± 0.11 [3/5] | +0.21 ± 0.10 [5/5] |
| target | 1,200 | channel, joint loss | 90 | 30 | 77 | 0 | 29 | +0.84 ± 0.09 [5/5] | +0.82 ± 0.09 [5/5] |
| target | 1,200 | channel, individual loss | 90 | 38 | 73 | 0 | 29 | +0.72 ± 0.16 [5/5] | +0.73 ± 0.15 [5/5] |
| target | 1,200 | gate | 30 | 1 | 2 | 3 | 14.5 | −0.07 ± 0.06 [1/5] | −0.06 ± 0.04 [1/5] |
| target | 1,200 | pooled `cnn3` | 5 | 0 | 1 | 0 | 26 | +0.02 ± 0.29 [3/5] | +0.08 ± 0.24 [4/5] |
| target | 1,200 | pooled `cnn3_large` | 5 | 0 | 0 | 0 | 23 | +0.04 ± 0.04 [2/5] | +0.08 ± 0.03 [5/5] |
| source | 8,700 | channel, joint loss | 90 | 4 | 12 | 5 | 18.5 | −0.21 ± 0.09 [1/5] | −0.26 ± 0.08 [1/5] |
| source | 8,700 | channel, individual loss | 90 | 1 | 7 | 9 | 14 | −0.13 ± 0.11 [2/5] | −0.17 ± 0.10 [1/5] |
| source | 8,700 | gate | 30 | 1 | 3 | 7 | 14.5 | +0.02 ± 0.13 [2/5] | −0.00 ± 0.13 [2/5] |
| source | 8,700 | pooled `cnn3` | 5 | 0 | 0 | 2 | 8 | −0.50 ± 0.12 [0/5] | −0.53 ± 0.13 [0/5] |
| source | 8,700 | pooled `cnn3_large` | 5 | 1 | 1 | 3 | 2 | −0.41 ± 0.70 [1/5] | −0.73 ± 0.68 [1/5] |
| source | 1,200 | channel, joint loss | 90 | 6 | 14 | 0 | 19 | +0.03 ± 0.12 [2/5] | −0.01 ± 0.13 [1/5] |
| source | 1,200 | channel, individual loss | 90 | 8 | 14 | 1 | 22 | −0.03 ± 0.08 [2/5] | −0.10 ± 0.11 [2/5] |
| source | 1,200 | gate | 30 | 0 | 1 | 28 | 1 | −0.03 ± 0.13 [2/5] | −0.03 ± 0.14 [2/5] |
| source | 1,200 | pooled `cnn3` | 5 | 0 | 0 | 4 | 4 | −0.15 ± 0.05 [0/5] | −0.15 ± 0.04 [0/5] |
| source | 1,200 | pooled `cnn3_large` | 5 | 0 | 0 | 3 | 5 | −0.09 ± 0.04 [0/5] | −0.10 ± 0.02 [0/5] |

joint_val accuracy by epoch, mean over seeds and arms:

| setting | images | arms | epoch 0 | epoch 1 | epoch 2 | epoch 5 | epoch 10 | epoch 15 | epoch 20 | epoch 25 | epoch 30 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| target | 8,700 | channel, joint loss | 37.3 | 51.6 | 56.2 | 62.2 | 66.0 | 68.0 | 69.3 | 69.9 | 70.4 |
| target | 8,700 | channel, individual loss | 37.3 | 54.0 | 58.4 | 63.8 | 67.1 | 69.4 | 70.6 | 71.4 | 71.6 |
| target | 8,700 | gate | 37.3 | 46.9 | 47.2 | 47.8 | 47.9 | 48.3 | 48.4 | 48.4 | 48.4 |
| target | 8,700 | pooled `cnn3` | 51.6 | 74.4 | 78.3 | 83.7 | 85.8 | 85.6 | 85.9 | 86.8 | 86.7 |
| target | 8,700 | pooled `cnn3_large` | 52.9 | 78.5 | 82.4 | 86.6 | 87.7 | 88.1 | 88.2 | 88.8 | 88.8 |
| target | 1,200 | channel, joint loss | 37.3 | 41.0 | 44.3 | 49.4 | 53.4 | 55.4 | 57.0 | 57.9 | 58.6 |
| target | 1,200 | channel, individual loss | 37.3 | 41.2 | 45.8 | 51.7 | 55.4 | 57.7 | 58.7 | 60.0 | 60.7 |
| target | 1,200 | gate | 37.3 | 45.9 | 46.3 | 46.7 | 46.8 | 46.7 | 46.8 | 46.6 | 46.7 |
| target | 1,200 | pooled `cnn3` | 51.6 | 59.8 | 64.8 | 71.2 | 73.2 | 74.3 | 74.7 | 74.8 | 75.0 |
| target | 1,200 | pooled `cnn3_large` | 52.9 | 61.9 | 68.1 | 74.2 | 75.9 | 76.5 | 76.8 | 76.8 | 76.9 |
| source | 8,700 | channel, joint loss | 37.3 | 43.3 | 45.3 | 46.4 | 47.2 | 47.1 | 47.2 | 46.9 | 47.0 |
| source | 8,700 | channel, individual loss | 37.3 | 46.1 | 47.5 | 48.5 | 48.9 | 48.9 | 49.1 | 48.5 | 48.5 |
| source | 8,700 | gate | 37.3 | 39.2 | 39.2 | 39.5 | 38.9 | 39.5 | 39.2 | 39.6 | 39.6 |
| source | 8,700 | pooled `cnn3` | 51.6 | 51.9 | 52.3 | 52.6 | 52.3 | 51.8 | 53.4 | 53.7 | 53.3 |
| source | 8,700 | pooled `cnn3_large` | 52.9 | 52.9 | 53.7 | 52.2 | 54.4 | 54.4 | 54.0 | 54.3 | 54.8 |
| source | 1,200 | channel, joint loss | 37.3 | 38.8 | 41.0 | 43.1 | 44.4 | 44.7 | 44.6 | 44.3 | 44.8 |
| source | 1,200 | channel, individual loss | 37.3 | 40.5 | 42.7 | 45.5 | 46.4 | 46.5 | 46.5 | 46.5 | 46.9 |
| source | 1,200 | gate | 37.3 | 43.3 | 40.0 | 39.0 | 38.8 | 39.6 | 39.2 | 39.3 | 39.5 |
| source | 1,200 | pooled `cnn3` | 51.6 | 49.5 | 49.3 | 51.9 | 50.5 | 50.1 | 50.0 | 49.7 | 49.6 |
| source | 1,200 | pooled `cnn3_large` | 52.9 | 50.7 | 51.1 | 52.8 | 52.2 | 51.9 | 51.9 | 51.7 | 51.7 |

Test accuracy by epoch:

| setting | images | arms | epoch 0 | epoch 1 | epoch 2 | epoch 5 | epoch 10 | epoch 15 | epoch 20 | epoch 25 | epoch 30 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| target | 8,700 | channel, joint loss | 38.5 | 52.9 | 57.6 | 63.8 | 67.5 | 69.6 | 70.8 | 71.4 | 71.9 |
| target | 8,700 | channel, individual loss | 38.5 | 55.5 | 60.0 | 65.4 | 68.8 | 70.8 | 72.2 | 72.8 | 73.2 |
| target | 8,700 | gate | 38.5 | 48.7 | 49.0 | 49.5 | 49.6 | 50.0 | 50.1 | 50.2 | 50.1 |
| target | 8,700 | pooled `cnn3` | 53.2 | 75.5 | 79.7 | 84.8 | 87.0 | 86.8 | 86.9 | 87.7 | 87.6 |
| target | 8,700 | pooled `cnn3_large` | 54.4 | 79.1 | 83.0 | 87.4 | 88.5 | 88.7 | 88.9 | 89.6 | 89.6 |
| target | 1,200 | channel, joint loss | 38.5 | 42.2 | 45.3 | 50.5 | 54.6 | 56.9 | 58.3 | 59.4 | 59.9 |
| target | 1,200 | channel, individual loss | 38.5 | 42.3 | 46.9 | 53.1 | 56.9 | 59.2 | 60.3 | 61.6 | 62.2 |
| target | 1,200 | gate | 38.5 | 47.5 | 48.0 | 48.4 | 48.5 | 48.3 | 48.6 | 48.4 | 48.5 |
| target | 1,200 | pooled `cnn3` | 53.2 | 60.6 | 66.0 | 72.6 | 74.7 | 75.7 | 76.1 | 76.0 | 76.4 |
| target | 1,200 | pooled `cnn3_large` | 54.4 | 62.9 | 69.2 | 75.5 | 77.1 | 77.9 | 78.1 | 78.1 | 78.2 |
| source | 8,700 | channel, joint loss | 38.5 | 45.2 | 47.2 | 48.6 | 49.2 | 49.1 | 49.0 | 48.8 | 48.7 |
| source | 8,700 | channel, individual loss | 38.5 | 48.1 | 49.4 | 50.4 | 50.7 | 50.6 | 50.8 | 50.2 | 50.1 |
| source | 8,700 | gate | 38.5 | 40.6 | 40.6 | 41.0 | 40.4 | 40.9 | 40.6 | 41.0 | 41.0 |
| source | 8,700 | pooled `cnn3` | 53.2 | 53.1 | 53.6 | 53.6 | 53.8 | 53.1 | 54.6 | 54.8 | 54.7 |
| source | 8,700 | pooled `cnn3_large` | 54.4 | 54.5 | 55.5 | 54.1 | 55.9 | 56.3 | 55.7 | 56.1 | 56.5 |
| source | 1,200 | channel, joint loss | 38.5 | 40.2 | 42.7 | 45.0 | 46.3 | 46.6 | 46.5 | 46.2 | 46.6 |
| source | 1,200 | channel, individual loss | 38.5 | 41.7 | 44.0 | 47.5 | 48.4 | 48.5 | 48.5 | 48.6 | 48.8 |
| source | 1,200 | gate | 38.5 | 45.0 | 41.5 | 40.5 | 40.3 | 41.1 | 40.7 | 40.8 | 40.9 |
| source | 1,200 | pooled `cnn3` | 53.2 | 51.0 | 50.7 | 53.2 | 52.0 | 51.7 | 51.4 | 51.2 | 51.2 |
| source | 1,200 | pooled `cnn3_large` | 54.4 | 52.2 | 52.6 | 54.1 | 53.5 | 53.3 | 53.3 | 53.2 | 53.1 |

The picked score minus the last epoch's test accuracy:

| setting | images | arms | picked − last epoch |
|---|---|---|---|
| target | 8,700 | channel, joint loss | −0.16 ± 0.10 [2/5] |
| target | 8,700 | channel, individual loss | −0.26 ± 0.16 [1/5] |
| target | 8,700 | gate | +0.06 ± 0.09 [4/5] |
| target | 8,700 | pooled `cnn3` | +0.11 ± 0.33 [2/5] |
| target | 8,700 | pooled `cnn3_large` | −0.02 ± 0.02 [1/5] |
| target | 1,200 | channel, joint loss | −0.13 ± 0.18 [2/5] |
| target | 1,200 | channel, individual loss | −0.29 ± 0.06 [0/5] |
| target | 1,200 | gate | +0.09 ± 0.08 [3/5] |
| target | 1,200 | pooled `cnn3` | −0.22 ± 0.11 [1/5] |
| target | 1,200 | pooled `cnn3_large` | −0.04 ± 0.03 [2/5] |
| source | 8,700 | channel, joint loss | +0.68 ± 0.07 [5/5] |
| source | 8,700 | channel, individual loss | +0.65 ± 0.14 [5/5] |
| source | 8,700 | gate | −0.04 ± 0.22 [2/5] |
| source | 8,700 | pooled `cnn3` | +0.03 ± 0.52 [2/5] |
| source | 8,700 | pooled `cnn3_large` | −1.02 ± 0.53 [1/5] |
| source | 1,200 | channel, joint loss | +0.23 ± 0.18 [3/5] |
| source | 1,200 | channel, individual loss | +0.08 ± 0.13 [3/5] |
| source | 1,200 | gate | +0.47 ± 0.30 [4/5] |
| source | 1,200 | pooled `cnn3` | +1.51 ± 0.29 [5/5] |
| source | 1,200 | pooled `cnn3_large` | +0.66 ± 0.18 [4/5] |

**The 1,200-image channel runs in the target setting were stopped early.**
Their joint_val accuracy is still rising at epoch 30: the mean over epochs
26 to 30 is 0.84 ± 0.09 above the mean over epochs 21 to 25 with the joint
loss and 0.72 ± 0.16 with the individual loss, on 5 of 5 seeds each. The best
joint_val epoch is epoch 30 in 30 and 38 of the 90 runs, and the 5-epoch
window reaches epoch 30 in 77 and 73 of 90. Their scores are therefore lower
than a longer run would give. The 8,700-image channel runs in the target
setting were stopped early as well, with a rise of 0.67 ± 0.11 and 0.51 ±
0.08 on 5 of 5 seeds.

The 1,200-image channel runs in the source setting were not still rising:
+0.03 ± 0.12 and −0.03 ± 0.08, with the best epoch at 30 in 6 and 8 of 90
runs. Neither were the gates with 1,200 images (−0.07 ± 0.06 and −0.03 ±
0.13) or the pooled models with 1,200 target images (+0.02 ± 0.29 and +0.04
± 0.04). With 1,200 source images the pooled models' joint_val accuracy changed by
−0.15 ± 0.05 and −0.09 ± 0.04 over the same epochs, on 0 of 5 seeds above
zero.

So in the target setting the channel is compared with pooled models and
gates that had levelled off while it had not. The channel was gaining 0.5 to
0.8 points per 5 epochs at the end and its most accurate arm is 8 to 11 points below the
pooled models, so this experiment cannot say how much of that gap more epochs would
close, only that the gap at 30 epochs is as reported.

In the source setting the picked epochs matter more than the last ones. The
gates with 1,200 source images have their best joint_val epoch at epoch 5 or
earlier in 28 of 30 runs, with a median best epoch of 1: their mean test
accuracy is 45.0 after epoch 1 and 40.9 after epoch 30. The pooled `cnn3`
model with 1,200 source images is read 1.51 ± 0.29 above its last epoch, on 5
of 5 seeds, and the channel with 8,700 source images 0.68 ± 0.07 and 0.65 ±
0.14 above, on 5 of 5 seeds. These picks use MNIST-M labels.

## Summary

**Supported.**
- The channel is more accurate than the best of six gates in every setting
  and image count, on 5 of 5 seeds for the channel arm picked by joint_val.
- A gate's accuracy depends on its read point: `stage3` is ahead of
  `stage1` on 5 of 5 seeds in all four groups.
- Lowering the taper lowers accuracy for every mixer, by 7 to 10 points at
  taper 2 in the target setting and by 1 to 2 in the source setting, while
  the channel's trained weights fall to a quarter.
- The individual loss is more accurate than the joint loss in ten of twelve
  averaged comparisons.
- The 1,200-image and 8,700-image channel runs in the target setting were
  still improving at epoch 30.

**Not supported.**
- H1 and H2. Neither fewer images nor a narrower taper puts a communicating
  mixer ahead of the `self` mixer. One of 96 cells is above zero beyond 2.78
  SE and six are below.
- The channel does not match a pooled model trained on the same images, at
  either size, in any setting or image count. All 144 channel arms are below
  the pooled `cnn3_large` model of their group beyond 2.78 SE.

**Not decided by this data.**
- Whether the lead over the `self` mixer changes at taper 2, where the
  seed-to-seed spread is several points.
- How much of the gap to the pooled models in the target setting would
  remain if the channel were trained until its joint_val accuracy levelled
  off.
- Whether the channel in the source setting with 8,700 images is below a
  pooled model that never saw the channel's images.
- Whether gate width matters: the two established differences have opposite
  signs.
- Whether the individual loss helps at taper 2 with the forward exchange in
  the target setting.

## Known limits

- joint_val is MNIST-M's in the source setting too, so the epochs a run is
  read at are picked with target labels there. This applies to every arm
  equally, but it does not affect every arm equally: it is worth 0.7 points
  to the channel with 8,700 source images, 1.5 to the pooled `cnn3` model
  with 1,200, and it reads the gates with 1,200 source images at their first
  epochs.
- The pooled model's second phase trains all of its weights. The channel
  arms train only the channel, with the experts frozen. The comparison is of
  two ways to use the same images, not of equal numbers of trained weights.
- The experts differ from those of the first report: 3,600 images per
  dataset here, up to 10,000 there. Numbers are not comparable across the
  two reports.
- The experts in the `experts-on-*` arms do not have the weights of the
  experts in the gate and channel arms. The accuracies on the MNIST, SVHN
  and USPS test sets are of experts of the same recipe.
- n = 5. The lead tables hold 96 per-cell tests, so a single value near 3 SE
  can be chance.
- The best gate and the best channel arm of a group are chosen by mean
  joint_val accuracy, among 6 and among 36 arms. A choice among 36 favours
  the channel. Against the gate the differences it is used for are 5 points
  or more, and against the pooled models the channel is behind in spite of
  it.
- The channel runs in the target setting had not levelled off at 30 epochs.
- At taper 2 runs of one arm differ by many points between seeds, so every
  comparison at taper 2 has a wide SE.
- The home expert is not masked, MNIST-M is built from MNIST digits, and
  USPS is upscaled from 16×16, as in the first experiment.

## What was not done

- The classifier on all experts' final features was not run.
- PACS was not run; it becomes its own study.
- The `attention` mixer of the first experiment was not run.
- The pooled models were not tested on the MNIST, SVHN and USPS test sets.
- No routing, message or answer-grid metric was read. The runs log them, and
  this report reads only test and joint_val accuracy and each expert's own
  accuracy at step 0.
- No run was trained longer than 30 epochs, and no source joint_val was used
  to pick epochs in the source setting.
- The paired change of the lead over the `self` mixer between the two losses
  was not computed.

## Details

- MLflow: the team's server, experiment `v3`, tags
  `study=multiple-datasets-v2` and `pass=1`: 910 runs over 182 arms. The
  experiment `scratch` holds a test pass and is not read.
- The job: `uv run python -m studies.multiple_datasets.run`, with its console
  log in `studies/multiple_datasets/run.log`.
- Every table on this page is printed by
  `uv run python -m studies.multiple_datasets.analyse`, which reads the
  server with the mlflow client. Its checks stop it if the log lists a
  failed arm, if the runs are not 182 arms × 5 seeds all `FINISHED`, or if
  step 0 differs within a seed, setting and image count.
- Run score (`testbed/results.py`): the median over the 5 trained epochs
  around the best joint_val epoch. Step 0 is never in the window. The gates
  and the second phase of the pooled models are scored the same way; the
  experts alone and the first-phase-only pooled models are read at step 0.
- Run name `{arm}-trial{seed}`.
