# Split image

Three ViT experts are trained together from scratch, and each is given a
part of every image. The question: **when the image is split among the
experts, does hearing each other raise the group's answer, and is that
because their parts differ?**

It follows the different-views study, where frozen whole-image experts were
handed crops. There the ViT group gained 3.6 points (`mean`) and 6.2
(attention) over `self` when every copy was cropped, and stayed 10.8 below a
group given whole images. Two readings fit that gain: the experts hold
*different parts*, or each is simply *weak alone* on a crop. This study
trains the experts on their parts, so a part is something they have seen, and
adds a pair of arms that tells the two readings apart.

Each expert seeing only a part of the image was set aside on 2026-10-23 as
"no longer ensembling"; running it here was approved on 2026-12-10.

Toy example: a truck image cut into 64 patches. Under the `split` deal,
expert 1 holds about a third of them (say most of the cab), expert 2 another
third and expert 3 the rest. Under `self` each answers from its third and the
three answers are averaged. Under attention, at a position an expert lacks,
it can take the stream of the expert that holds it.

## 1. Settings

Everything not listed is the v4 end-to-end study's
([v4 end-to-end](v4-end-to-end.md), [the trainer](../testbed/end-to-end.md)).

| | |
|---|---|
| data | CIFAR-100; 45,000 training images (the expert and joint splits), 5,000 joint_val, 10,000 test |
| experts | 3 full-size ViTs (12×96, 4×4 patches), random start, the ViT's recipe: AdamW, 200 epochs, batch 256 |
| exchanges | after block 4 and after block 8; each expert adds a per-position linear map, starting at zero, of what it hears |
| loss | each expert's own cross-entropy |
| trial seeds | 0 to 4; every arm of a trial seed starts from the same weights, sees the same batches and the same deals |

## 2. The deal

The image is cut into the ViT's own 4×4 patches, an 8×8 grid of 64. What an
expert isn't dealt is black (the padding colour), so its copy keeps the
image's size and every patch stays where it was. Position $p$ of one expert's
stream is the same place in the image as position $p$ of another's.

| deal | what expert $i$'s copy holds |
|---|---|
| `split` | every patch goes to exactly one expert, at random; each gets a third (22, 21 and 21 patches; who gets the 22 is random) |
| `same_third` | every expert gets the same third: the patches `split` deals to expert 0. Nobody holds the other two thirds |
| `whole` | the whole image |

In training a batch is dealt afresh at every step, after the group's shared
shift and flip. Each split that is measured has one deal per trial seed, the
same for every arm.

Black patches keep the full computation: this study measures accuracy only.
Dropping the missing patches, which is where the saving would come from, is
left for later (section 8).

## 3. Arms, and what each rules out

| arm | deal | mixer | what it rules out |
|---|---|---|---|
| `split-attention` | `split` | `expert_attention` | none: the design |
| `split-self` | `split` | `self` | that splitting the image and averaging the answers does it, with no hearing |
| `split-mean` | `split` | `mean` | that hearing everyone alike is enough, without choosing whom to hear at each position |
| `same-third-attention` | `same_third` | `expert_attention` | that hearing helps only because each expert is weak alone, not because the parts differ |
| `same-third-self` | `same_third` | `self` | the control for the row above |
| `whole-self` | `whole` | `self` | that today's code trains differently from the code the references were run on (one run, trial seed 0) |

`expert_attention` here is the frozen channel's mixer without translations:
at each position, a softmax over the three experts of query · key / √32. The
query is a linear map of the receiver's own stream at the position, an
expert's key a linear map of that expert's stream there (both the receiver's
own maps, 32 dimensions, shared by the class token and the patches).

**References** are the v4 end-to-end study's whole-image runs on the same
trial seeds (test, mean of five): one expert trained alone 52.6% (a member of
the deep ensemble), the `self` group 59.3%, the deep ensemble 58.8%.
*Corrected 2026-12-14:* this line first called 52.6% "one expert of the `self`
group"; one expert of the `self` group is at 53.3%. The bar of rule 2 stays
the number fixed before the runs, 52.6%.

## 4. What is measured

The trainer's metrics ([§6](../testbed/end-to-end.md#6-metrics)), all on each
split's fixed copies. Besides the group's and each expert's accuracy:

- `joint_val/hearing_off/...`: the same weights, each expert hearing only itself;
- `joint_val/shuffled_senders/accuracy`: each expert hears the others' streams for another image;
- `*/whole_images/...`: the same group with every expert given the whole image;
- `joint_val/attention_own/{point}`: the weight a receiver gives its own stream (1/3 if it weighs the three alike).

Each run's weights are kept, so what the attention weighs at positions an
expert holds and at positions it lacks can be measured afterwards.

## 5. Reading, fixed before any run

Each run's number is the testbed's rule: the median over the 5 epochs around
its best `joint_val/accuracy` epoch. Arms are compared on test, paired by
trial seed, on the group's accuracy.

1. **Hearing.** `split-attention` − `split-self` counts if it is above zero
   on all five trial seeds and at least 2 points on average.
2. **The bar.** The `split-attention` group, averaged over trial seeds, must
   not be below one whole-image expert (52.6%).
3. **Why.** Per trial seed, the share is (`same-third-attention` −
   `same-third-self`) / (`split-attention` − `split-self`). Under a third on
   all five trial seeds: the gain comes from the experts holding different
   parts. Over two thirds on all five: from each being weak alone. Anything
   else: both. On a trial seed where the `split` difference isn't above zero
   there is no gain to explain.

`split-mean` − `split-self` and `split-attention` − `split-mean` are reported
with how many trial seeds are above zero. The check run counts as passed if
`whole-self` gives the earlier run's test curve.

*Found after the launch (2026-12-10), before any run finished:* the check
cannot be met as written. Two two-epoch runs of today's code with identical
settings already differ after the first epoch (test accuracy 10.22% and
10.18%), so training this ViT on the lab's GPUs doesn't repeat exactly, and
no code would give the earlier curve step for step. The check run starts
where the earlier run starts (1.51% before training) and follows it closely
(6.37% against 6.38% after one epoch). It is read instead as the run's number
against the earlier run's, next to the spread between trial seeds.

## 5a. Result (26 runs, read 2026-12-14; test, mean of five trial seeds)

| arm | the group | each expert | agreement |
|---|---|---|---|
| `split-self` | 53.8 | 45.7 | 42.7 |
| `split-mean` | 54.6 | 51.1 | 60.1 |
| `split-attention` | 55.1 | 51.7 | 60.2 |
| `same-third-self` | 50.5 | 45.8 | 50.6 |
| `same-third-attention` | 51.5 | 48.5 | 61.0 |

1. **Hearing: does not count by the rule.** `split-attention` − `split-self`
   = +1.35, above zero on all five trial seeds, under the 2 points asked for.
   `split-mean` − `split-self` = +0.82 (4 of 5); `split-attention` −
   `split-mean` = +0.52 (4 of 5).
2. **The bar: cleared.** The `split-attention` group is at 55.1%, above one
   whole-image expert trained alone (52.6%); it is 4.2 below the whole-image
   `self` group (59.3%).
3. **Why: both (undecided).** `same-third-attention` − `same-third-self` =
   +0.99 (4 of 5); shares per trial seed 0.43, 1.45, 1.65, 0.39, −0.04.

Also measured: the split groups are 3.24 (`self`) and 3.60 (attention) points
above the same-third groups on all five trial seeds. On joint_val, with
hearing switched off the hearing groups are at 4.3% (`split-mean`) and 11.0%
(`split-attention`); with one expert removed at 30.2% and 33.7% against 50.4%
for `split-self`. The check run ended 0.27 points below the earlier run.

**Whom the attention arm listens to** (measured 2026-12-14 on the saved,
last-epoch weights by `studies/split_image/attention_by_holder.py`; joint_val,
mean of five trial seeds, lowest to highest in brackets; listening to all
alike is 0.33 each):

| `split-attention`: position, and whose stream | after block 4 | after block 8 |
|---|---|---|
| a patch the receiver holds: its own stream | 0.23 (0.19–0.28) | 0.11 (0.09–0.14) |
| a patch the receiver holds: each other expert | 0.39 (0.36–0.40) | 0.44 (0.43–0.45) |
| a patch the receiver lacks: its own stream | 0.03 (0.01–0.04) | 0.10 (0.08–0.13) |
| a patch the receiver lacks: the expert that holds it | 0.94 (0.89–0.98) | 0.53 (0.47–0.62) |
| a patch the receiver lacks: the third expert | 0.03 (0.00–0.08) | 0.37 (0.30–0.43) |

Under `same-third-attention`, at a patch all three hold a receiver gives its
own stream 0.11 (block 4) and 0.05 (block 8); at a patch nobody holds the
weights differ widely between trial seeds (own stream 0.01 to 0.56 after
block 4). The pass reproduces each run's last-epoch joint_val accuracy and
`attention_own`. Numbers: `cache/split_image/attention_by_holder.json`.

Report: `docs/reports/split-image-overnight/claude-fable-5-2/report.pdf`.

## 6. Expectations, written before any run

Guesses of the writer, not results.

- Hearing adds a few points to the `split` group over `split-self`.
- Whether the `split-attention` group reaches 52.6% is open: no bet either way.
- One `split` expert alone lands around 35–42%, the `split-self` group around 45–52%.
- The `same_third` pair gains little from hearing: under a third of the `split` gain.
- `split-mean` falls between `split-self` and `split-attention`.

## 7. Running it

```bash
# one arm on one trial seed
.venv/bin/python -m studies.split_image.run --arm split-attention --trial-seed 0

# the whole study: one worker per slot on each GPU
.venv/bin/python -u -m studies.split_image.queue --gpu 0 --slot 0
```

26 runs: 5 arms × 5 trial seeds and the check. The queue keeps its claims,
logs, results and weights under `cache/split_image/`.

## 7a. Added on 2026-12-14: the split image with message dropout

On whole images, message dropout is what turned hearing into a gain for the
group and kept every expert able to answer alone
(docs/studies/v4-end-to-end.md §5). The split groups that hear cannot answer
alone at all (§5a: 4.3% and 11.0% with hearing switched off). Two arms repeat
`split-mean` and `split-attention` with each other expert's stream left out of
what a receiver hears with probability 0.3 per training image:
`split-mean-message-dropout` and `split-attention-message-dropout`, on trial
seeds 0 to 2 (6 runs). They are read against `split-mean`, `split-attention`
and `split-self` on the same trial seeds, which differ from them in the
dropout alone.

**Reading, fixed before the runs.** A first look, not a confirmation. Two
questions: (1) with hearing switched off, is the dropout group above 40% on
joint_val on all three trial seeds (its `split-self` twin is at 53%)?
(2) is the dropout arm ahead of its no-dropout arm on joint_val on all three
trial seeds and by at least 0.5 points on average on test? If (2) holds the
split image comes back as a setting worth a confirmation; if not it stays set
aside as a design.

**Expectations (guesses).** (1) holds for both arms. (2) does not: the group
moves by less than half a point.

**Result (6 runs, read 2026-12-20; trial seeds 0 to 2).** Report:
`docs/reports/experts-with-different-inputs/claude-fable-5-2/`.

| arm | group, test | each expert | hearing off (joint_val) | − no dropout, test | − no dropout, joint_val |
|---|---|---|---|---|---|
| `split-self` | 53.8 | 45.8 | | | |
| `split-mean` | 54.6 | 51.1 | 4.7 | | |
| `split-mean-message-dropout` | 54.9 | 51.4 | 51.8 | +0.32 (3 of 3) | +0.63 (2 of 3) |
| `split-attention` | 55.2 | 51.7 | 11.4 | | |
| `split-attention-message-dropout` | 56.3 | 52.5 | 51.5 | +1.17 (3 of 3) | +0.98 (3 of 3) |

(1) holds for both arms. (2) fails for `mean` and **holds for attention**: by
the rule, the split image with attention and message dropout is worth a
confirmation. It is still 3.0 points below the whole-image `self` group on
the same trial seeds (0 of 3). My expectation for (2) was wrong for attention.

## 8. Choices made for this study, and what is left out

Choices of the writer, to confirm:

- patches are dealt at random per image, not as fixed regions such as bands;
- a balanced deal (a third each) rather than each patch drawn independently;
- the same third is the one `split` gives expert 0;
- the ViT only, at full size;
- the attention mixer's size (32) and its place (the same two points as `mean`).

Left out: the ResNet; dropping the missing patches instead of blacking them,
which needs an exchange across positions (CrossViT's class-token attention is
the starting point); message dropout on top of the split; a confirmation on
15 trial seeds.
