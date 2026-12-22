# v4 end-to-end: experts trained together from scratch

The study asks whether experts that train together from random weights,
hearing each other through their residual streams, beat the same experts
trained without hearing, and which of two levers against fitting together
makes the difference: smaller experts, or dropout. It uses the
[end-to-end group](../testbed/end-to-end.md) and runs on the lab PC, in the
MLflow experiment `v4-end-to-end`, tagged `study=v4-end-to-end`. Study code
is in `studies/v4_end_to_end/`. The proposal, with its sources, is
`cache/v4_end_to_end/proposal.md`.

## 1. Settings

The user approved the proposal's recommendations (2026-11-29): "i trust your
recommendation. Build it and queue the experiment on both GPUs."

- **Data.** The expert and joint splits together, 45,000 training images.
  joint_val picks the epochs (the same images as every v4 study); test is
  only read.
- **Groups.** Three seed-only experts per trial seed, each starting from the
  weights the seed-only scheme gives it. Trial seeds 0–4.
- **Recipe.** Each family's own, for experts and writes alike, crop and flip
  included:
  - ResNet: SGD at 0.1, cosine, 100 epochs;
  - ViT: AdamW at 10⁻³, warm-up then cosine, 200 epochs, label smoothing 0.1,
    clipping 1.
- **Exchanges.** After block 4 and block 8, read and written at the same
  point, with zero-start per-position linear writes.
- **Loss.** The individual loss in every arm except the half-loss cell.
- **Sizes.**

  | | full | small (three = one full) | wide (one = three full) |
  |---|---|---|---|
  | ResNet | 12×64 | 12×37 | 12×112 |
  | ViT | 12×96 | 12×56, heads of 28 | 12×160 |

## 2. Arms

| arm | each expert hears | dropout or loss | what it rules out |
|---|---|---|---|
| `self` | itself | — | the bar, an independent ensemble with the same add-on weights; the twin of the hearing arms |
| `mean` | the average of all three | — | — |
| `mean-message-dropout` | the average of itself and the others it keeps | message, $q = 0.3$ | whether hearing must be made unreliable before it helps; its twin is `self` |
| `self-expert-dropout` | itself | expert, $\pi = 2/3$ | that expert dropout helps without hearing; it also trains each expert on fewer images |
| `mean-expert-dropout` | the average of the experts present | expert, $\pi = 2/3$ | — (its twin is `self-expert-dropout`) |
| `self-half-loss`, `mean-half-loss` | itself / the average | half the loss on the group's answer; small ResNets only | whether training together pays for experts too small to fit their images alone, as in the literature |
| `deep-ensemble` | — | each expert its own batches and crops | that hearing beats only an ensemble weakened by sharing batches and crops |
| `wide-single` | — | one expert of three experts' size | that a communicating group is just one wider network |

For the small groups, one full-size expert with the same parameters is each
expert of the full `self` group answering alone.

## 3. Reading, fixed before any run

Per family and size, each run is reduced by the testbed's rule. Runs are then
compared trial seed by trial seed, on test and joint_val:

- **hearing**:
  - `mean` − `self`;
  - `mean-message-dropout` − `self`;
  - `mean-expert-dropout` − `self-expert-dropout`;
- **expert dropout alone**: `self-expert-dropout` − `self`;
- **the bar**: each arm − `self`, and `self` − `deep-ensemble`;
- **the half-loss cell**:
  - `self-half-loss` − `self`;
  - `mean-half-loss` − `self-half-loss`;
- **size**: the same comparisons for small groups against full ones, and the
  small `self` group against one full expert.

**Worth confirming on 15 trial seeds.** A design is worth confirming if both
hold:
- it beats its twin on average on test and joint_val, with at least 4 of 5
  trial seeds above zero on both;
- it doesn't lose to `deep-ensemble` on test.

Five trial seeds resolve about 0.4–0.5 points, against the literature's 0.2–0.6
for exchange between networks trained together.

**The gate.** The ViT runs the two expert-dropout arms only if, on the ResNet's
joint_val, at either size, either expert-dropout arm averages above its
no-dropout counterpart.

## 4. The queue

`studies/v4_end_to_end/queue.py`, one worker per slot on each GPU, in this
order. Within each block it goes trial seed by trial seed.

| block | runs |
|---|---|
| 1 | ResNet: 5 arms × 2 sizes, the half-loss cell (small), `deep-ensemble` (both sizes) and `wide-single`: 75 |
| 2 | ViT: `self`, `mean`, `mean-message-dropout` at both sizes: 30 |
| 2-gated | ViT: the expert-dropout arms at both sizes, if the gate passes: 20 |
| references | ViT: `deep-ensemble` (both sizes) and `wide-single`: 15 |
| confirm | ViT, full size, trial seeds 5 to 14: `self`, `mean-message-dropout`, `deep-ensemble`: 30 (added 2026-12-10, section 5) |

Files on the lab are in `cache/v4_end_to_end/` (README there).

## 5. Added on 2026-12-10: confirming message dropout on the ViT

On trial seeds 0 to 4 the full-size ViT's `mean-message-dropout` beat its
`self` twin by 0.6 points on test (4 of 5 trial seeds) and did not lose to
the deep ensemble, which made it worth confirming. The `confirm` block runs
the three arms on ten new trial seeds, 5 to 14.

**Rule, fixed before the runs.** Read on the ten new trial seeds alone, since
the first five are the ones that picked the design. It is confirmed if all
three hold:

- `mean-message-dropout` − `self` on test is above zero on average and on at least 8 of the 10 trial seeds;
- the same on joint_val;
- its test accuracy, averaged, is not below `deep-ensemble`'s.

The 15 trial seeds together are reported alongside.

**Expectation, written before the runs** (a guess): the sign holds and the
difference stays under a point.

Left out of this block for time: the small size, and the expert-dropout pair.

**Result (30 runs, read 2026-12-14): confirmed.** On trial seeds 5 to 14,
`mean-message-dropout` − `self` is +1.13 on test (10 of 10 above zero) and
+0.89 on joint_val (9 of 10); its test accuracy is 60.1% against 58.8% for
`deep-ensemble` (+1.25, 10 of 10) and 58.9% for `self`. Over all 15 trial
seeds: +0.95 on test (14 of 15), +0.96 on joint_val (13 of 15). With hearing
switched off the trained group is at 58.1% on joint_val, below `self` (58.8%).
Report: `docs/reports/split-image-overnight/claude-fable-5-2/report.pdf`.

## 6. Added on 2026-12-14: the confirmed design at one expert's cost, and its settings

The `confirm` block confirmed `mean-message-dropout` on the full-size ViT
(§5). Seven more blocks follow, 90 runs. The first is a confirmation; the
other six are a **first look** at one setting each on three trial seeds
(0 to 2), meant to pick what deserves a confirmation, not to confirm. The
references on those trial seeds exist from blocks 1, 2 and `references`:
`self`, `mean`, `mean-message-dropout` (dropout 0.3) and `deep-ensemble`.

| block | arms | runs | what it answers | what its control removes |
|---|---|---|---|---|
| `confirm-small` | ViT, small size, trial seeds 5 to 14: `self`, `mean-message-dropout`, `deep-ensemble` | 30 | does the gain hold when the three experts together have one expert's parameters and compute? | `self` has the same added weights and batches; `deep-ensemble` is the usual way to build the group |
| `dropout-rate` | `mean-message-dropout-10`, `-50`, `-70`, `-90` | 12 | is 0.3 the right probability? | nothing new: each rate is read against 0.3 and `self` on the same trial seeds |
| `attention` | `attention`, `attention-message-dropout` | 6 | on whole images, does choosing whom to hear add over the average? | `attention` without dropout separates the mixer from the dropout |
| `one-point` | `mean-message-dropout-block8-only`, `-block4-only`, each with its `self` twin | 12 | does hearing once, or only late, leave the experts more different? | a group with one exchange point has half the added weights, so each gets a `self` twin with the same single point |
| `sender-gradient` | `mean-no-sender-gradient`, `mean-message-dropout-no-sender-gradient` | 6 | do the experts grow alike because senders are trained to suit receivers? | the run without dropout separates the gradient from the dropout |
| `five-experts` | `self-five`, `mean-message-dropout-five`, `deep-ensemble-five` | 9 | does the gain hold in a group of five? | the same two controls as the confirmation, at five |
| `resnet-settings` | ResNet: `mean-message-dropout-50`, `-70`, `mean-message-dropout-block8-only` with `self-block8-only`, `mean-message-dropout-no-sender-gradient` | 15 | does any setting put a ResNet group ahead of `self`? | the block-8 twin, as above; the others are read against the ResNet's `self` |

**No sender gradient** (`sender_gradient=False`, `testbed/end_to_end.py`): what a
receiver hears from the other experts is a constant to its loss, so each
expert's weights are trained by its own cross-entropy alone. The receiver's
own stream, its write maps and its attention maps keep their gradient. This
is the stop-gradient that separates trained from untrained messages in work
on learned communication; here it is a switch on the existing exchange, not a
new part. *(A choice of mine.)*

**Message dropout under attention**: a dropped sender is left out of the
softmax, as an absent expert is.

**Five experts**: experts 0 to 2 start from the weights they have in the
group of three on the same trial seed; with dropout each of the four others
is dropped with probability 0.3, independently.

### Reading, fixed before any run of these blocks

- **`confirm-small`**: the rule of §5, on the ten trial seeds 5 to 14 at the
  small size. Confirmed if `mean-message-dropout` − `self` is above zero on
  average and on at least 8 of the 10 trial seeds, on test and on joint_val,
  and its test accuracy is not below `deep-ensemble`'s. Trial seeds 0 to 4 at
  the small size (blocks 2 and `references`) are reported beside it, not
  pooled into the rule.
- **The six first-look blocks**: an arm goes forward to a confirmation on ten
  new trial seeds if it is ahead of `mean-message-dropout` (0.3, the same
  family, size and group size) on joint_val on all three trial seeds **and**
  by at least 0.5 points on average on test. For `five-experts` the reference
  is `self-five` and `deep-ensemble-five`, and the rule is the direction only:
  three trial seeds cannot confirm it. For `resnet-settings` an arm goes
  forward if it is ahead of the ResNet's `self` (its twin for block 8) on
  joint_val on all three trial seeds. Whatever the rule says, each arm is
  reported as each expert's accuracy, agreement and the group's accuracy
  beside its reference.
- Everything else is the study's reading (§3): each run's median over the 5
  epochs around its best joint_val accuracy, arms paired by trial seed.

### Expectations, written before any run of these blocks (guesses)

- `confirm-small` confirms.
- The group's accuracy is about level between dropout 0.3 and 0.5, lower at
  0.1 and clearly lower at 0.9.
- `attention-message-dropout` is within 0.3 points of `mean-message-dropout`.
- Hearing only after block 8 lowers agreement and leaves the group about
  level; block 4 only is closer to the two-point design.
- Without the gradient to senders, agreement is lower; the group is within
  half a point either way.
- With five experts the gain over `deep-ensemble-five` stays near a point.
- No ResNet arm is ahead of its `self` reference on all three trial seeds.

### Result (90 runs, all finished; read 2026-12-20)

Test, each run's median around its best joint_val epoch, paired by trial
seed; in brackets the trial seeds above zero. Report:
`docs/reports/message-dropout-design/claude-fable-5-2/`.

**`confirm-small`: confirmed.** On trial seeds 5 to 14 at the small size,
`mean-message-dropout` − `self` is +1.23 on test (10 of 10; +0.64 to +1.66)
and +1.44 on joint_val (10 of 10), and it is +1.19 above `deep-ensemble`
(10 of 10): 59.2% against 57.9% and 58.0%. Trial seeds 0 to 4, beside the
rule: +1.07 (5 of 5). Three small experts with the design reach 59.2% with
1.42 million weights; one full-size expert alone (1.36 million) reaches 52.7%.

**The first looks: no arm goes forward.** ViT, full size, trial seeds 0 to 2;
the last two columns are the arm minus `mean-message-dropout` (0.3).

| arm | group | each expert | agreement | hearing off (joint_val) | test | joint_val |
|---|---|---|---|---|---|---|
| `mean-message-dropout` (0.3) | 59.9 | 56.1 | 62.4 | 57.8 | | |
| `mean` (dropout 0) | 58.9 | 56.1 | 67.1 | 5.9 | −1.01 (0/3) | −0.32 (1/3) |
| dropout 0.1 | 59.4 | 56.5 | 66.2 | 55.9 | −0.49 (0/3) | −0.24 (1/3) |
| dropout 0.5 | 59.8 | 55.5 | 59.7 | 58.4 | −0.10 (1/3) | −0.15 (1/3) |
| dropout 0.7 | 59.9 | 54.8 | 57.4 | 58.4 | +0.01 (1/3) | −0.13 (1/3) |
| dropout 0.9 | 59.3 | 54.0 | 55.2 | 58.2 | −0.63 (0/3) | −1.01 (0/3) |
| `attention` | 59.3 | 56.5 | 66.8 | 11.1 | −0.58 (0/3) | −0.49 (0/3) |
| `attention-message-dropout` | 60.0 | 56.2 | 61.9 | 57.8 | +0.12 (2/3) | −0.03 (2/3) |
| block 8 only | 59.4 | 56.0 | 63.1 | 57.6 | −0.50 (0/3) | −0.13 (1/3) |
| block 4 only | 59.5 | 54.3 | 55.8 | 57.8 | −0.35 (0/3) | −0.46 (0/3) |
| `mean-no-sender-gradient` | 57.7 | 53.7 | 59.0 | 3.3 | −2.20 (0/3) | −2.10 (0/3) |
| `mean-message-dropout-no-sender-gradient` | 58.6 | 54.0 | 57.0 | 57.2 | −1.27 (0/3) | −1.09 (0/3) |

Each one-point arm still beats its own `self` twin: +0.59 on test on all
three trial seeds, for block 8 only and for block 4 only.

**`five-experts`: the direction holds.** `mean-message-dropout-five` is
61.5%, +0.46 above `self-five` and +1.02 above `deep-ensemble-five`, each on
all three trial seeds on test and on joint_val. Agreement is 69.0% against
53.3% for `self-five`.

**`resnet-settings`: no arm goes forward.** Against the ResNet's `self`
(73.5%): dropout 0.5 −0.91, dropout 0.7 −0.77, no sender gradient −0.06
(ahead on 1 of 3 on joint_val), block 8 only −1.68 against its twin (0 of 3
each otherwise). `deep-ensemble` is +0.60 above `self` on all three.

**The expectations.** Held: the first, the third, the sixth and the seventh.
The second held in part (0.9 is not clearly lower than 0.1 on test). Wrong:
the fourth (block 8 only does not lower agreement, 63.1 against 62.4; block 4
only does, 55.8) and the second half of the fifth (without the gradient to
senders the group lost 1.27, not within half a point).

### Running it

The same queue (`studies/v4_end_to_end/queue.py`), which takes only jobs
nobody has claimed, so the 170 runs done are left alone. Order:
`confirm-small`, `dropout-rate`, `attention`, `one-point`, `sender-gradient`,
`five-experts`, `resnet-settings`, then the split-image study's two dropout
arms (docs/studies/split-image.md §7a). If time runs short the queue is
stopped from the end.
