# Experiments fact sheet

For whoever revises the blog text. It says which experiments exist, how each
was run, what each found, and how much each bears on the story the post tells.

Written 2026-12-21, revised 2026-12-22. It covers the Fashion-MNIST and
CIFAR-100 studies. The digits and PACS studies have their own pages and are
only cross-referenced here (section 8).

**The short version.** A small trained channel between frozen networks beats
combining their answers. A control in which each network receives only its own
message does as well, so that gain is not from the exchange. Receiving the
others' messages raises each network's own accuracy but not the group's. It
raises the group only in a few settings, and none of them is the one the post
starts from: networks trained separately, frozen, each given the whole input.
The text must not say more than that.

## 1. How to use this sheet

- **What to revise.** `blog/draft.md`, `blog/outline.md` and
  `blog/results-notes.md`. Every claim there should match a result here,
  together with its conditions. Section 9 lists where they differ today.
  The Introduction of `draft.md` is the segment "Communication as an ensembling
  paradigm": its flow notes and prose are in `blog/segments/`, and its citation
  keys (`[@key]`) are entries of `blog/refs.bib`.
- **Where a number comes from.** Every number here was read on 2026-12-21 or
  2026-12-22 from the file named under "Source". If this sheet and a report differ, the report
  is right. Where two reports cover the same runs, section 6 says which one to
  use.
- **What is and is not in git.** The reports (LaTeX, PDF, tables, figures) and
  the study pages are. The raw runs and the code are not (section 10), so a
  number can be checked against a report's table but not recomputed.
- **Results that are not reviewed.** Section 6.3's numbers have not been
  reviewed by the author who ran the study. Do not print them in the post until
  that review is done. Until then they may change what the text is allowed to
  claim (section 7), and nothing more.
- **Order.** Section 2 defines the words. Section 3 gives the story as four
  beats. Section 4 explains the labels and how numbers are made. Section 5
  lists every result on one page. Section 6 has one block per study.

## 2. Words

The reports and the blog use different words for the same things.

| in the reports | in the blog text | meaning |
|---|---|---|
| expert | member, model | one network |
| group | ensemble | three experts whose class probabilities are averaged |
| testbed | setting | a data set with its experts: Fashion-MNIST, digits, PACS, CIFAR-100 |
| trial seed | seed | one repeat. It fixes the group's experts (or their starting weights), the channel's starting weights and the order of the data. Arms are compared trial seed by trial seed |
| arm | — | one configuration that was run |
| channel | latent channel | the trained part that reads experts' activations and writes into them |
| add-on | "the small trained module the channel adds to each model" | the trained part inside one expert |
| hear | receive the others' messages | an expert hears another when what is written into it includes the other's activations |
| `self`, the twin | "the control in which each model receives only its own message" | the same channel with the same number of trained weights, trained the same way, in which each expert hears only itself |
| `mean` | the average of all messages | each expert hears the average of all three |
| `attention`, `expert_attention` | attention | each expert hears a learned weighting of the three |
| `rmsnorm_attention`, `cosine_attention` | attention with the norm on queries and keys | the same mixer under two names |
| mixer | mixer | which of these an arm uses |
| no channel, step 0 | bagging | the frozen experts' probabilities averaged |
| gate, MoE | MoE routing | a trained gate weighs the experts' answers and does not change them |
| deep ensemble | three models trained separately | the reference for experts trained together |
| oracle | oracle | the share of images on which at least one expert is right. No way of choosing among the experts' answers can do better |
| joint split, joint_val | the channel's training images, validation images | joint_val picks the epochs a run is read at; test images are only read |
| forward, backward | write after read, write before read | backward re-runs the layers in between, once |
| exchange point | — | a place in the network where experts hear each other |
| level, r | — | settings of the Fashion-MNIST channel: the level says where it has a GELU, and r is the number of learned readings it reads and writes through |
| agreement | — | on each image, the share of the three pairs of experts that give the same answer, averaged over images |
| what averaging adds | — | the group's accuracy minus the mean expert's accuracy |
| Some Right Avg Wrong | — | the share of images where an expert is right and the averaged answer is wrong |
| hearing switched off | — | a probe: the trained group is run with each expert hearing only itself. It is not the `self` arm, which is trained that way |
| message dropout | — | in training, each other expert is left out of what an expert hears, with probability 0.3 per image |
| rule | — | the decision rule written before a block of runs. Each section states its own |

Words used in one study only (translation, write, anchor, obligate, stitch,
graft, bypass, register token, keep training) are defined in that study's
block.

## 3. The story: four beats

The post tells four things in order. This sheet calls them beats and refers to
them by number and name.

1. **Beat 1, the win.** A channel trained into frozen experts beats bagging on
   every testbed: Fashion-MNIST (section 6.1) and CIFAR-100 (section 6.6) here,
   digits and PACS in their own pages (section 8). On the CIFAR-100 ResNet the
   gain is small and depends on the kind of write. On Fashion-MNIST the channel
   also beats a gate, including a gate widened to the channel's number of
   trained weights. The digits and PACS pages report the same against gates of
   comparable size; this sheet did not check those gate comparisons.
2. **Beat 2, the control.** With frozen experts of the usual kind, each given
   the whole input, the `self` control matches or beats every arm in which
   experts hear each other. So the gain of beat 1 comes from the trained part
   added to each expert. The unusual groups of beat 4 are the exceptions.
3. **Beat 3, why the group does not gain.** Hearing the others raises each
   expert's own accuracy, but the experts come to agree more often and their
   averaged answer barely moves. For experts trained together from scratch,
   plain hearing loses to `self`.
4. **Beat 4, where hearing helps.** A few settings, each with a reason it is
   not the setting of beat 1:
   - experts given different parts of the image (5 seeds): every such group is
     below the same experts given whole images;
   - experts that never saw each other's classes (not reviewed): a gate does
     far better there;
   - experts that agree on only a third to a half of images (not reviewed): the
     gain is under half a point over the best arm that does not hear;
   - three untrained experts: the group stays below trained experts;
   - ViTs trained together with message dropout (confirmed): an ordinary
     setting, ahead of a deep ensemble. But the experts are trained together,
     not combined after the fact; it is one model family and about one point;
     and its size depends on which epochs are read (a caveat not yet verified,
     section 6.9).

## 4. Labels, and how a run becomes a number

Each result carries two labels.

| relevance | meaning |
|---|---|
| Core | the story cannot be told without it |
| Supporting | worth a sentence or a table row |
| Limit | must be stated, so that the post does not claim too much |
| Background | setup only; no result for readers |
| Leave out | do not cite |

| status | meaning |
|---|---|
| Confirmed | tested on trial seeds that did not choose the design, by a rule written before the runs (section 6.9: ahead on average and on at least 8 of 10 trial seeds, on test and on validation) |
| Holds | seen on 15 trial seeds and also on validation images; or, for a pattern, seen in every study that measured it |
| 5 seeds, 3 seeds | measured once on that many trial seeds. Five settle the sign of a difference of about half a point or more, not smaller ones. Three settle little |
| Not reviewed | an agent read the runs; the author who ran them has not gone through that reading yet |
| Inconclusive | the study could not answer its question |

How numbers are made:

- **Score.** Unless a section says otherwise, a run's number is its median test
  accuracy over the 5 epochs around its best validation epoch. Test images
  never pick anything.
- **Differences** are taken trial seed by trial seed and then averaged, in
  points of accuracy. "(13/15)" means ahead on 13 of 15 trial seeds.
- **"±" means two different things. Each study's block says which it uses.**
  - In the Fashion-MNIST studies (sections 6.1 to 6.3) it is twice the standard
    error of the paired differences, roughly a 95% range.
  - In the frozen CIFAR-100 study (section 6.6) it is the standard deviation
    over 5 trial seeds.
  - The other CIFAR-100 blocks give no "±": they give the mean and the number
    of trial seeds ahead.
- **Reference points.** Chance is 10% on Fashion-MNIST and 1% on CIFAR-100. On
  Fashion-MNIST a rerun of the same arm on another machine moved scores by
  −0.08 to +0.04, so differences under about 0.1 there are unresolved.

## 5. At a glance

| # | result | beat | relevance | status | section |
|---|---|---|---|---|---|
| 1 | Fashion-MNIST: no channel 88.22, gate 89.83, channel 90.4 to 90.9 | 1, the win | Core | Holds | 6.1 |
| 2 | Fashion-MNIST: `self` 90.44, `mean` 90.44, `attention` 90.40 | 2, the control | Core | Holds | 6.1 |
| 3 | CIFAR-100, frozen: every hearing design within −0.53 to +0.20 of `self` | 2, the control | Core | 5 seeds each, 58 comparisons (24 and 34) | 6.6 |
| 4 | Three copies of one expert: 82.65 before, 89.39 after training the `self` add-on | 2, the control | Supporting | Holds | 6.2 |
| 5 | Attention locks on to one sender; stopping it changes no accuracy | 2, the control | Supporting | Holds | 6.1 |
| 6 | Hearing raises each expert far more than the group, in every study that measured both | 3, why not | Core | Holds | 6.1, 6.2, 6.8 to 6.11, 8 |
| 7 | Trained together, `mean` minus `self`: −3.0 (ResNet), −0.5 (ViT) | 3, why not | Core | 5 seeds | 6.8 |
| 8 | ViTs trained together, `mean` with message dropout: +1.13 over `self`, +1.25 over a deep ensemble | 4, where it helps | Core | Confirmed; its size depends on the epochs read | 6.9 |
| 9 | Frozen experts, own crops: attention +6.2 (ViT); same crop for all: −0.25 | 4, where it helps | Core | 5 seeds | 6.10 |
| 10 | Image split among three ViTs: +1.35, and 4.2 below whole-image experts | 4, where it helps | Supporting | 5 seeds | 6.10 |
| 11 | Experts that never saw each other's classes: hearing +8.8 over `self`; gate 26 above the channel | 4, and a limit on 1 | Core once reviewed | Not reviewed | 6.3 |
| 12 | Experts that agree on about a third to a half of images: backward `mean` +0.3 to +0.9 over `self` | 4, where it helps | Supporting once reviewed | Not reviewed | 6.3 |
| 13 | Three untrained experts: attention +0.88 over `self` after 150 epochs | 4, where it helps | Supporting | Holds, for attention only | 6.2 |
| 14 | Pre-trained apart, then trained on together: hearing adds about 0.1 | a limit on result 8 | Limit | 10 seeds; no arm passes its rule | 6.11 |
| 15 | Another expert's stream, unchanged, leaves an expert at chance; fitted maps help a little | open question | Supporting | 3 seeds | 6.7 |
| 16 | Which task and model for the CIFAR-100 experts | — | Background | — | 6.5 |
| 17 | False labels | — | Leave out | Inconclusive | 6.4 |
| 18 | Message dropout by number of experts and exchange points | — | Leave out | Running, not read | 6.12 |

## 6. Study by study

### 6.1 Channel ladder (Fashion-MNIST, 1,200 runs)

**Question.** Does a channel between frozen experts beat combining their
answers, and does it matter whom each expert hears?

**Setup.**

- **Data.** Fashion-MNIST: 28×28 grey images, 10 classes. Of the 60,000
  training images, half train the experts, 40% train the channel and 6,000 pick
  the epochs. The 10,000 test images are only read.
- **Experts.** Three small CNNs with three stages (`cnn3`), trained for 10
  epochs, then frozen. Each expert's class mix is drawn from a Dirichlet
  distribution with concentration α = 1, so each favours different classes.
- **Channel.** An encoder reads an expert's whole feature map after one stage
  through r = 8 learned readings. A mixer decides what each expert hears. A
  decoder adds a pattern to the expert's feature map at another stage.
  - Forward: read after stage 2, write after stage 3.
  - Backward: read after stage 3, write after stage 1, then run the stages
    again once.
  - Trained weights for all three experts: 55,600 forward, 93,300 backward.
  - Level 1 is linear apart from attention's softmax. Levels 2 and 3 add a GELU
    to the encoder, the decoder or both. All levels have the same number of
    weights.
- **Arms.** Mixers `self`, `mean`, `attention`. The gate reads stage 3 and has
  13,900 weights at r = 8, and 55,700 at r = 32.
- **Training.** Only the channel or the gate trains, for 30 epochs at learning
  rate 1e-3. The loss is on the group's averaged answer (the "joint loss").
- **Repeats.** 15 trial seeds, each a different group of experts.

**Results.** Test accuracy, %, level 1, r = 8.

| who each expert hears | forward | backward |
|---|---|---|
| no channel | 88.22 | 88.22 |
| gate | 89.83 | 89.83 |
| `self` | 90.44 | 90.66 |
| `mean` | 90.44 | 90.80 |
| `attention` | 90.40 | 90.60 |

- **Against the gate.** Every channel arm is ahead of the gate on 11 to 15 of
  the 15 groups, by 0.5 to 1.0 on average.
- **At the same number of weights.** The gate widened to 55,700 weights scores
  89.88; the forward channel with 55,600 scores 90.43.
- **Whom an expert hears does not matter.** `attention` minus `self` is −0.04 to
  −0.09 at all six pairs of read and write stages. The three mixers are within
  0.15 of each other in each direction. That is a tie, not an order.
- **Hearing changes the experts, not the group** (forward, level 1):

  | | mean expert | what averaging adds | group | agreement | at least one expert right |
  |---|---|---|---|---|---|
  | no channel | 84.32 | 3.90 | 88.22 | 81.77 | 95.20 |
  | gate | 84.32 | 5.52 | 89.83 | 81.77 | 95.20 |
  | `self` | 88.20 | 2.24 | 90.44 | 88.04 | 95.41 |
  | `attention` | 88.57 | 1.83 | 90.40 | 89.36 | 95.07 |
  | `mean` | 88.91 | 1.53 | 90.44 | 90.34 | 94.78 |

  Over all four levels, `mean` minus `self`: mean expert +0.65 forward and
  +0.75 backward (15/15 each); agreement +2.03 and +2.29; what averaging adds
  −0.65 and −0.63.
- **Attention.** Forward, attention locks on to one sender regardless of the
  image. A norm on the queries and keys stops that, and the score is unchanged
  (90.40). Attention does not favour the senders that are right.
- **Width.** A wider channel helped backward only. From r = 8 to r = 32,
  backward `self` goes from 90.66 to 90.86, `mean` from 90.80 to 90.88 and
  `attention` from 90.60 to 90.76. The report finds that with more width,
  hearing the others overfits.

**What it supports.** Beat 1 (result 1), beat 2 (results 2 and 5) and beat 3
(the table above).

**Do not claim.**

- That any mixer is better than another on this task.
- That the channel uses what the experts know: every arm stops 4 to 5 points
  below the 95.2% of images that at least one expert gets right.

**Source.** `docs/studies/channel-ladder-report.md`, findings 1, 8, 13 and 18.

### 6.2 Degenerate cases (Fashion-MNIST, 585 runs)

**Question.** With the channel held fixed, what happens when the group is not
a normal one?

**Setup.** The channel of section 6.1 at level 1, r = 8. Arms `self`, `mean`,
`attention`, forward and backward, 15 trial seeds each. Four kinds of group:

| group | epochs | runs |
|---|---|---|
| three copies of one expert | 30 | 90 |
| two trained experts and one untrained | 60 | 90 |
| three experts trained with a penalty of strength λ on agreeing with each other (negative correlation learning; λ = 0, 2.5, 4), plus the gate | 30 | 315 |
| three untrained experts with random weights | 150 | 90 |

**Results.** "±" is twice the standard error of the paired differences.

- **Three copies.** Before training 82.65, which is one expert's accuracy.
  After training, all six arms end between 89.37 and 89.57; forward `self` is
  89.39. At least one copy is right on 94.0 to 95.0% of images, up from 82.65%.
  Hearing the others never helps the copies. Three independently trained
  experts with no channel score 88.22.
- **One untrained expert among two trained.** Its own accuracy:

  | | `self` | `mean` | `mean` − `self` |
  |---|---|---|---|
  | forward, 60 epochs | 79.39 | 85.52 | +6.13 ± 2.53 (14/15) |
  | backward, 60 epochs | 67.00 | 85.76 | +18.76 ± 1.94 (15/15) |

  The group gains +0.41 ± 0.13 (14/15) forward and +0.20 ± 0.12 (13/15)
  backward. Forward, the gain fades on validation by epochs 51 to 60
  (+0.11 ± 0.13). Attention does no better than `mean`.
- **Experts trained to disagree.** Backward, `mean` minus `self` goes −0.02,
  +0.13, +0.26 as λ rises. Every channel arm beats the gate at every λ, by 0.33
  to 0.83.
- **Three untrained experts.** With `self` alone the group goes from 9.65 to
  86.97 forward after 150 epochs. `attention` minus `self` is +0.88 ± 0.16
  (15/15) forward and +1.44 ± 0.80 (14/15) backward at 150 epochs. `mean` is
  too uneven to compare. The trained experts of section 6.1 reach 90.44.

**What it supports.**

- Beat 2: the add-on alone turns three copies into a working group. This is a
  result about the add-on, not about the exchange. The text must say so.
- Beat 3: the untrained expert gains 6 to 19 points and the group 0.2 to 0.4.
- Beat 4: three untrained experts are the one Fashion-MNIST case with whole
  inputs where attention is clearly ahead of `self` for the group.

**Do not claim.** That the channel "creates diversity through communication".
The copies become different through each copy's own add-on.

**Source.** `docs/studies/degenerate-cases-report.md`; design in
`docs/studies/degenerate-cases.md`.

### 6.3 Oversampling diversity (Fashion-MNIST, 1,155 runs). Not reviewed

**Question.** Does hearing help more when the experts are more different, and
does it matter how they were made different?

**Setup.**

- **Channel.** Section 6.1's, at level 3 (a GELU in the encoder and in the
  decoder), r = 8. Mixers `self`, `mean`, `rmsnorm_attention`, forward and
  backward, and the gate: 7 arms per setting.
- **Training.** 60 epochs, not 30. Otherwise as in section 6.1. 15 trial seeds.
- **Settings**, 11 in all. Only how the experts were trained changes:

  | setting | what changes | values |
  |---|---|---|
  | α | each expert's class mix, from a Dirichlet(α): small α is lopsided | 0.1, 0.3, 1, 3, 10 |
  | ε | the 10 classes are split 4/3/3 among the experts; ε is the share of an expert's training images drawn from the other experts' classes | 0, 0.003, 0.01, 0.1, 0.3 |
  | shard | the control for ε = 0: the images are cut 4/3/3 within every class, so every expert sees every class | — |

  At ε = 0 no expert ever saw another's classes.

**Results.** `mean` minus `self` on test at 60 epochs. Bold marks positive
differences that also hold on validation at fixed epochs, that is, on the
validation images averaged over epochs 51 to 60, the same epochs for every
run. "±" is twice the standard error of the paired differences.

| setting | agreement before, % | bagging | forward `mean` − `self` | backward `mean` − `self` |
|---|---|---|---|---|
| ε = 0 | 0.0 | 52.6 | **+8.76** | +0.27 |
| ε = 0.003 | 34.0 | 79.8 | +0.26 | **+0.91** |
| ε = 0.01 | 52.9 | 84.3 | +0.22 | **+0.46** |
| α = 0.3 | 60.7 | 82.8 | +0.34 | **+0.33** |
| ε = 0.1 | 78.6 | 89.3 | −0.00 | +0.16 |
| α = 1 | 82.0 | 88.7 | −0.01 | +0.10 |
| ε = 0.3, shard, α = 3, α = 10 | 87.8 to 91.7 | 90.3 to 90.7 | −0.10 to −0.04 | −0.03 to +0.07 |

α = 0.1 is left out of the table: its differences are ± 2 to 3 points and
cannot be read.

- **Experts that never saw each other's classes (ε = 0).**
  - Forward `mean` minus `self` is +8.8 ± 4.4 (12/15), and
    `rmsnorm_attention` minus `self` is +8.6 ± 6.2 (11/15). Both hold on
    validation.
  - It is all or nothing by trial seed: under `mean`, 10 trial seeds gain 3 to
    29 points and 5 gain nothing.
  - **The gate wins by far.** The gate reaches 88.8%. The best channel arm,
    forward `mean`, reaches 62.7%; forward `self` and every backward arm reach
    53.4 to 54.0%. No trial seed has a channel arm ahead of the gate.
  - Some expert is right on 96% of images. The gate cuts the share of images
    where the one right expert is outvoted from 43.7% to 7.2%; forward `mean`
    only to 33.5%.
  - The shard control gains nothing (−0.04 ± 0.10), so the gain comes from the
    classes, not from seeing fewer images.
- **Experts that agree on about a third to a half of images.**
  - Backward `mean` minus `self` is +0.91 ± 0.12 (15/15) at ε = 0.003 and
    +0.46 ± 0.15 (15/15) at ε = 0.01.
  - Backward `self` is the weakest arm there. Against the best arm that does
    not hear (forward `self`), backward `mean` is +0.37 ± 0.23 (12/15) and
    +0.27 ± 0.19 (12/15).
  - Backward `mean` is 0.65 and 0.67 above the gate (15/15).
- **Experts that agree on about 80% of images or more.** Hearing adds nothing
  by the score. `mean` and `rmsnorm_attention` peak early and then fall back:
  at fixed epochs 51 to 60 they are 0.2 to 0.6 below `self`.
- **Elsewhere the channel beats the gate.** At α ≥ 1, ε ≥ 0.003 and the shard,
  the channel arms are 0.2 to 0.8 above the gate, with two exceptions, and
  `self` is ahead too, though it hears nobody. At α ≤ 0.3 the channel and the
  gate are level within the noise.
- **The gate's size.** This study's pages do not state how many weights its
  gate has. In section 6.1 the gate at r = 8 has 13,900 weights against the
  forward channel's 55,600. Check it before writing that the gate here is
  matched or smaller.

**What it supports.**

- Beat 4: two more settings where hearing beats `self`, both with frozen
  experts given whole inputs.
- A limit on beat 1: at ε = 0 the gate is 26 points ahead of the best channel
  arm. "The channel beats the gate in every setting" is false.
- The reading that such cases are routing problems, which the draft makes from
  PACS.

**Status.** An agent read these runs on 2026-11-16. The author who ran them
has not reviewed the reading. Two choices were never confirmed: the 4/3/3 size
of the shards, and grouping the classes at random. The study page has no
results section. Treat every number here as needing that review before it is
printed.

**Source.** `docs/reports/oversampling-diversity/review-guide.md`; design in
`docs/studies/oversampling-diversity.md`. The guide cites `analysis/*.txt`
files that are not in git.

### 6.4 False labels (Fashion-MNIST, 405 runs). Leave out

Experts were taught one class wrong on purpose, to tell "hearing pulls an
expert toward the majority" from "toward the right answer". All four cells came
out inconclusive: with each expert trained on its own loss, `self` alone
already fixes the wrong class; with the joint loss, nothing does.

**Source.** `docs/reports/false-labels/review-guide.md`;
`docs/studies/false-labels.md`.

### 6.5 Choosing the CIFAR-100 experts. Background

- **What was chosen.** CIFAR-100, with experts that keep one residual stream of
  the same shape after every block, so a channel can read and write at any
  block:
  - a ResNet with 12 blocks of width 64 on a 16×16 grid, no downsampling,
    896,164 weights;
  - a ViT with 12 blocks of width 96 on 4×4-pixel patches (65 tokens),
    1,363,012 weights.
- **Why it is a fair test bed.** Bagging three ResNet experts beats the best
  single model of the same cost (three times wider, or trained three times
  longer) by 2.0 points on validation and 2.1 on test.
- **A shared shape is not a shared format.** An expert's later blocks, given
  another expert's stream unchanged, are at chance. After a rotation fitted to
  each pair the ViT loses at most 5.5 points and the ResNet 6 to 22.

**Source.** `docs/reports/v4-traditional-pairs/claude-opus-5-5/report.tex`. The
earlier `v4-task-model-pairs` report chose CIFAR-10 and smaller experts and was
superseded by it.

### 6.6 Frozen experts on CIFAR-100 (460 runs)

**Question.** With frozen experts and a channel that first translates each
expert's stream into the receiver's, does hearing the others beat `self`?

**Setup.**

- **Data.** CIFAR-100: 50% of the training images train the experts, 40% train
  the channel, 10% pick the epochs. The 10,000 test images are only read.
- **Experts.** Section 6.5's, three per group, frozen. Each expert's class mix
  is drawn from a Dirichlet(α): α = 1 is mildly lopsided, α = 0.1 concentrates
  each expert on a few classes.
- **Channel.** Every expert is read after block a. An affine map per pair of
  sender and receiver (the translation) turns the sender's stream into the
  shape of the receiver's. A mixer combines what the receiver hears. A write
  adds the result to the receiver's stream after a later block d.
  - Translations start random, fitted by least squares or rotation and then
    trained, or fitted and frozen.
  - Mixers: `self`, `mean`, `expert_attention` (weighs the experts at the same
    position), `positional_attention` (any position of any expert),
    `summary_attention` (each sender pooled into 1, 4 or 16 tokens).
  - Writes, four ways of adding the result to the stream: affine, bottleneck
    with a GELU, FiLM (it scales and shifts the receiver's own stream), gated.
    They matter here only as variations that did not change the answer.
- **Training.** Only the channel trains: Adam at 1e-3, batch 128, 10 epochs, no
  augmentation. The loss is on the group's averaged answer. Every run starts
  exactly at bagging.
- **Repeats.** Trial seeds 0 to 4. Each design is compared with its twin: the
  same translation start, write and blocks, with the `self` mixer.
- **Two blocks of runs.**
  - E1, 180 runs: three starts × (`mean`, `expert_attention`, `self`) × α = 1
    and 0.1 × both families, read after block 2 and written after block 4.
  - E2 to E5, 280 runs at α = 1: other writes, other mixers, and nine more
    pairs of blocks.

**Results.** The groups before any channel, test, %:

| family | α | one expert | bagging | Some Right Avg Wrong |
|---|---|---|---|---|
| ViT | 1 | 41.5 | 47.5 | 11.5 |
| ViT | 0.1 | 21.6 | 31.2 | 14.4 |
| ResNet | 1 | 52.9 | 62.7 | 12.0 |
| ResNet | 0.1 | 23.1 | 37.0 | 14.5 |

- **E1, 24 comparisons.** Every channel ends within −0.24 to +0.18 of its twin. Attention
  against `mean`: −0.35 to +0.08.
- **E2 to E5.** Every design is within −0.53 to +0.20 of its twin, over 34
  comparisons. Design minus twin, mean ± standard deviation over 5 trial seeds:

  | design | ViT | ResNet |
  |---|---|---|
  | base: `expert_attention`, affine write | −0.02 ± 0.24 (3/5) | +0.07 ± 0.21 (2/5) |
  | bottleneck write | +0.20 ± 0.32 (4/5) | −0.07 ± 0.12 (2/5) |
  | FiLM write | +0.06 ± 0.35 (3/5) | −0.08 ± 0.12 (1/5) |
  | gated write | +0.04 ± 0.16 (3/5) | +0.05 ± 0.09 (4/5) |
  | `summary_attention`, 1 token | −0.53 ± 0.24 (0/5) | +0.08 ± 0.14 (3/5) |
  | `summary_attention`, 4 tokens | −0.39 ± 0.30 (0/5) | +0.13 ± 0.10 (5/5) |
  | `summary_attention`, 16 tokens | −0.51 ± 0.26 (0/5) | +0.10 ± 0.09 (4/5) |
  | `positional_attention` | −0.35 ± 0.29 (1/5) | +0.10 ± 0.19 (3/5) |

  At the nine other pairs of blocks the base design is within −0.02 to +0.19
  (ViT) and −0.04 to +0.09 (ResNet) of its twin.
- **One kind of design lost.** On the ViT, mixers that let a position hear
  other positions end 0.35 to 0.53 below the twin.
- **The `self` twin against bagging**, at α = 1:
  - ViT: +2.1 to +2.6 writing after block 4 or 6, and +1.0 to +1.1 writing
    after block 12.
  - ResNet: +0.06 with frozen translations and the affine write; +0.71 to
    +0.73 with trained translations; +0.80 to +0.81 with a bottleneck or gated
    write; up to +1.14 to +1.16 writing after block 12.
  - In E1, over both α: +2.3 to +4.0 (ViT) and +0.7 to +2.8 (ResNet), more
    where the experts are more specialised.
- **Translations lose accuracy.** A receiver run on another expert's
  translated stream in place of its own answers fewer images correctly than on
  its own stream through the same kind of map, at all ten pairs of blocks, in
  both families.

**What it supports.** Beat 2. This is where the CIFAR-100 rows of the first
results table come from, and they are `self` numbers.

**Do not claim.**

- A comparison with a gate or an oracle on CIFAR-100. No gate was run and the
  oracle was not logged. Bagging plus Some Right Avg Wrong (59.0 for the ViT,
  74.7 for the ResNet, at α = 1) is an upper bound on the oracle.
- Differences under about half a point. Five trial seeds do not resolve them.

**Source.** `docs/reports/v4-communicative-e0-e5/claude-opus-5-5/report.tex`
(use this one; it covers E0 to E5). `docs/reports/v4-communicative/claude-opus-5-5/`
is the earlier report on E1 alone. Design: `docs/studies/v4-communicative.md`.

### 6.7 Model grafting on CIFAR-100. Open question

**Question.** One frozen expert, the anchor, sees the image and answers. The
other frozen experts, the obligates, never see the image: a trained map (a
stitch) hands them the anchor's stream, they run some of their own blocks, and
what they produce is added back into the anchor's stream. Does running the
obligates' blocks add anything?

**Setup.** CIFAR-100, section 6.5's experts, three trial seeds per setting.
Each graft is compared with its bypass: the same channel with the obligates'
blocks left out. A pilot covered all 21 pairs of read and write points; an
overnight queue of 552 runs asked why the pilot found nothing.

**Results.**

- **Pilot, stitches that start from random weights.** No position shows a
  consistent benefit. The ResNet graft is 0.17 below its bypass on average; the
  ViT graft is level (+0.03).
- **Why.** With such stitches the obligates receive nothing usable: run from
  their stitched streams through their own heads they score about 1%, against
  18 to 61% on their own images.
- **Stitches fitted by least squares.** The graft beats its bypass on every
  trial seed in groups with mild class skew, by 0.26 to 1.34 points at most
  positions and by 3.8 in one setting.
- **Against bagging.** The best fitted graft gains 3.5 points over the anchor
  alone on the ResNet and 2.7 on the ViT, where bagging gains 9.6 and 6.1.
  Bagging lets the obligates see the image, so it measures what they know.
- **Experts trained on disjoint classes.** Even exact stitches gave nothing.

**What it supports.** The draft's closing point that translating between
experts' activation spaces is where more work is needed.

**Do not claim.** That grafting works. It beats its own control and falls far
short of bagging, on three trial seeds.

**Source.** `docs/reports/model-grafting-overnight/claude-opus-5-5/report.tex`;
pilot in `docs/reports/model-grafting-positions/claude-opus-5-5/report.tex`;
design in `docs/studies/model-grafting.md`.

### 6.8 Experts trained together, plain hearing (CIFAR-100, 140 runs)

**Question.** If the experts are not frozen but trained together from scratch
while they hear each other, does the group beat `self`?

**Setup.**

- **Data.** CIFAR-100: 45,000 training images for every arm, 5,000 validation
  images that pick the epochs, 10,000 test images only read.
- **Experts.** Three of one size, differing only by their random seed.

  | family | full | small | wide |
  |---|---|---|---|
  | ResNet, blocks × width | 12×64 (896k) | 12×37 (302k) | 12×112 (2.73M) |
  | ViT, blocks × width | 12×96 (1.36M) | 12×56 (473k) | 12×160 (3.75M) |

  A small expert has a third of a full expert's weights. The wide size is one
  expert with about three full experts' weights, used as a reference.
- **Recipes.** ResNet: SGD at 0.1, cosine schedule, 100 epochs. ViT: AdamW at
  1e-3, warm-up then cosine, 200 epochs, label smoothing 0.1, gradients clipped
  at 1. Both use random crop and flip.
- **Channel.** After block 4 and after block 8, each expert adds to its stream
  a linear map of what it hears: the average of the three streams (`mean`) or
  its own stream (`self`). The map is the same at every position and starts at
  zero, so every group starts as three independent experts. There is no
  encoder, decoder or bottleneck. The maps add 0.9% (ResNet) and 2.7% (ViT) to
  the group's weights. A `mean` group and its `self` twin have exactly the same
  weights.
- **Loss.** Each expert is trained on its own answer after hearing; the group
  answers by averaging.
- **Message dropout.** In training, each other expert's stream is left out of
  the average with probability 0.3 per image.
- **References.** `self`; a deep ensemble; one wide expert.
- **Batches.** The experts of a group see the same batches and the same crops.
  The deep ensemble's experts each have their own. So an arm against `self` is
  the cleaner comparison of the two.
- **Repeats.** Trial seeds 0 to 4.

**Results.**

- **Plain hearing loses.** `mean` minus `self` on test: −3.0 and −2.3 on the
  ResNet (full and small), on every trial seed; −0.5 and −0.6 on the ViT.
- **Each expert is better alone and the group is not.** At full size each
  expert gains 1.1 points (ResNet) and 2.8 (ViT). The experts agree far more
  often, so averaging adds +0.7 where it added +4.8 (ResNet).
- **The experts come to depend on each other.** With hearing switched off, or
  one expert removed, the full ResNet group falls to 3% and 26%.
- **Message dropout helps.** It raises `mean` by 1.0 to 1.8 points in every
  setting. On the ViT it then beats `self` by +0.6 at full size (4/5) and +1.1
  at small size (5/5), and a deep ensemble by +1.1 and +1.3. These five trial
  seeds chose the design that section 6.9 confirms.
- **On the ResNet nothing reaches `self`.** The deep ensemble is the most
  accurate ResNet group.

**What it supports.** Beat 3: it is the strongest case of "each expert gains,
the group does not", and it is the problem that message dropout answers.

**Source.** `docs/reports/v4-end-to-end/claude-opus-5-5/report.tex`; design in
`docs/studies/v4-end-to-end.md`.

### 6.9 Message dropout, confirmed (CIFAR-100)

**Question.** Does the design that section 6.8 picked hold on trial seeds that
did not choose it?

**Setup.** Section 6.8's, whole images. "The design" is three ViTs hearing
`mean` at both exchange points with message dropout 0.3.

- **Rule, written before the runs.** Read trial seeds 5 to 14 alone. Confirmed
  if the design minus `self` is above zero on average and on at least 8 of the
  10 trial seeds, on test and on validation, and its test accuracy is not below
  the deep ensemble's.
- **Two sizes.** Full (three experts, 4.09M weights) and small (three experts,
  1.42M weights, about one full expert's).

**Results.** Group test accuracy, %.

| size | trial seeds | `self` | the design | deep ensemble | design − `self`, test | lowest to highest | design − `self`, validation | design − deep ensemble |
|---|---|---|---|---|---|---|---|---|
| full | 5 to 14, new | 58.9 | 60.1 | 58.8 | +1.13 (10/10) | +0.52 to +1.62 | +0.89 (9/10) | +1.25 (10/10) |
| full | 0 to 4, chose the design | 59.3 | 59.9 | 58.8 | +0.58 (4/5) | −0.15 to +1.12 | +1.09 (4/5) | +1.11 (5/5) |
| small | 5 to 14, new | 57.9 | 59.2 | 58.0 | +1.23 (10/10) | +0.64 to +1.66 | +1.44 (10/10) | +1.19 (10/10) |
| small | 0 to 4 | 58.0 | 59.1 | 57.8 | +1.07 (5/5) | +0.47 to +1.75 | +1.32 (5/5) | +1.28 (5/5) |

Quote the rows for trial seeds 5 to 14. The others chose the design and do
not test it.

- **What the same weights buy** (trial seeds 5 to 14 unless marked):

  | | weights | test, % |
  |---|---|---|
  | one full expert trained alone | 1.36M | 52.7 |
  | one wide expert (trial seeds 0 to 4 only) | 3.75M | 55.0 |
  | three small experts, deep ensemble | 1.42M | 58.0 |
  | three small experts, the design | 1.42M | 59.2 |
  | three full experts, deep ensemble | 4.09M | 58.8 |
  | three full experts, the design | 4.09M | 60.1 |

- **The gain is in the hearing.** With hearing switched off at evaluation the
  full group falls from 59.7% to 58.1% on validation, below `self` (58.8%) on 8
  of 10 trial seeds. Small size: 57.0% against 57.6%.
- **No variation improves on the design.** Three trial seeds each: dropout
  rates 0.5 and 0.7 and attention with message dropout are within 0.12 of it;
  the others are 0.35 to 2.20 lower.
- **Five experts.** +0.46 over `self` and +1.02 over the deep ensemble, on
  three trial seeds, which do not confirm it.
- **ResNet.** No hearing group is ahead of `self` (73.5%). Five of six are 0.77
  to 3.32 below it; the sixth is within 0.06. `self` is 0.60 below the deep
  ensemble (74.1%). Three trial seeds.
- **Each expert against the group.** In every hearing arm each expert gains 0.5
  to 4.9 points over `self`, while the group moves by −1.6 to +1.2 (ViT) and
  −3.3 to −0.1 (ResNet).

**What it supports.** Beat 4. It is the only confirmed case where hearing the
others, not the add-on, raises a group of whole-image experts above both
references.

**Print these caveats with it.**

- One model family and one data set. The ResNet shows the opposite.
- About one point, with experts that reach about 53% alone.
- The experts are trained together from scratch. Section 6.11 shows that
  experts pre-trained apart gain about a tenth of it.
- A baseline in which experts trained together exchange only their answers
  (deep mutual learning) was not run.

**Not verified here, and to be checked before the result is printed.** The
author's notes, which are in no report, say the gain depends on which epochs a
run is read at: +0.33 (6/10) at each run's lowest validation loss, +1.13 by the
rule above, +1.46 at the last epoch. They also say that by the rule the
design's negative log-likelihood is worse than `self`'s. These need the raw
runs, which are not in git. Until then, say "by a rule that reads each run
around its best validation accuracy".

**Source.** `docs/reports/message-dropout-design/claude-fable-5-2/report.tex`
(use this one). The confirmation first appeared in
`docs/reports/split-image-overnight/claude-fable-5-2/report.tex`. Design:
`docs/studies/v4-end-to-end.md`.

### 6.10 Experts with different inputs (CIFAR-100)

**Question.** If each expert is given its own damaged or partial copy of the
image, so that another expert may hold what it lacks, does hearing raise the
expert, and the group?

**Setup, frozen experts.**

- Section 6.6's experts, trained on whole images and never on damaged ones,
  then frozen. Alone, an expert gets 41.5% (ViT) and 52.9% (ResNet) on a clean
  image and 8.6 to 12.2% on a crop.
- A small channel is trained for 10 epochs. Arms `self`, `mean`, attention. Five
  trial seeds, 120 runs in each of two studies.
- Each expert gets its own copy of every image. Conditions:
  - damaged with probability 1/2: blank, pure noise, or the image with noise
    added;
  - cropped with probability 1/2 to a quarter of the image (a 16×16 window,
    the rest black), or the same crop resized to full size;
  - every copy cropped, each expert with its own window;
  - every copy cropped, all three with the same window (the control);
  - each expert its own shift and flip of the whole image.

**Setup, experts trained together.** Three ViTs trained together as in section
6.8. Each expert gets a third of the image's patches, the rest black: its own
third, or the same third for all three.

**Results.**

- **One expert gains a lot.** A frozen expert that hears, by attention, an
  expert with a clean copy gains over `self`:
  - 19.1 to 22.8 points when its own copy shows nothing of the image;
  - 8.6 to 18.6 when its copy is a noisy or cropped image.
- **The control on that gain.** When what it hears is taken from another
  image, its accuracy on noisy or cropped copies falls to 4 to 8%, below `self`
  (15 to 32%).
- **The group gains little.** With half the copies damaged, attention moves the
  group by 0.0 to +2.6 points over `self`.
- **A shift and flip per expert changes nothing:** within 0.2 of `self`.
- **Every copy cropped.**

  | | ViT group | ResNet group |
  |---|---|---|
  | own window, `mean` − `self` | +3.57 | −1.5 |
  | own window, attention − `self` | +6.23 | +2.3 |
  | same window for all, attention − `self` | −0.25 | +0.25 |

  With the same window, less than a third of the ViT's gain is left on every
  trial seed. The groups with own windows are still 10.8 (ViT) and 25.8
  (ResNet) below the same experts given whole images.
- **Attention is ahead of `mean` wherever a copy is damaged or cropped,** on
  all five trial seeds, by 1.6 to 13.1 points.
- **The split image, experts trained together.**
  - Attention adds 1.35 points to the group, on 5 of 5 trial seeds. The rule
    written beforehand asked for 2 points, so by the rule it does not count.
  - The group reaches 55.1%: 2.5 above one expert trained alone on whole
    images, and 4.2 below a `self` group of three whole-image experts.
  - At a patch an expert lacks, 0.94 of the attention weight at the first
    exchange point is on the expert that holds it (0.53 at the second).
  - A group whose experts all hold the same third gains about as much from
    hearing (+0.99), so the rule that asks why hearing helps came out
    undecided.
  - With message dropout the split group reaches 56.3%, 1.17 above the same
    arm without it, on 3 of 3 trial seeds. That is a first look, not a finding.
  - The best split group is 3.0 below the whole-image group.

**What it supports.** Beat 4: hearing raises the group when experts hold
different parts of the input, and the same-window control shows that the
difference is what matters, for frozen experts. It is also the evidence for the
draft's closing claim about experts that each hold a different part of the
answer.

**Do not claim.**

- That dividing the input is a way to build a better ensemble. Every such
  group is below the same experts given whole images.
- That the split-image gain is explained. The same-third group gains about as
  much.

**Source.** `docs/reports/experts-with-different-inputs/claude-fable-5-2/report.tex`
(use this one). Three longer reports hold more detail and are superseded where
they differ: `damaged-inputs`, `different-views` and `split-image-overnight`,
each under `docs/reports/<name>/claude-fable-5-2/`. Designs:
`docs/studies/damaged-inputs.md`, `different-views.md`, `split-image.md`.

### 6.11 Experts trained apart, then trained on together (CIFAR-100)

**Question.** Closer to combining existing models: if experts are first
trained apart and then trained on together while hearing each other, does the
group gain?

**Setup.**

- Three ViT experts with four register tokens: extra rows of the stream that
  the answer is not read from.
- Stage 1: each expert is trained alone. Stage 2: all three are trained on
  together, with no weight frozen, on images none of them has seen.
- During stage 2, at two points, each expert adds to its stream a learned map
  of what it hears. Some arms exchange only the register tokens; others
  exchange every row.
- Each hearing arm is compared with its twin (each expert hears only itself)
  and with "keep training" (the same experts trained on with nothing added).
- **Rule.** An arm passes if it is above its twin on average and on at least 8
  of 10 trial seeds, on test and on validation, and not below keep training.
- Runs are read at the last epoch. Ten trial seeds for the linear forms, five
  for the MLP forms.

**Results.**

- **Over the register tokens, what is heard is not used.** In five forms the
  trained group answers the same with hearing switched off (within 0.05), and
  no form ends above keep training (0.02 to 0.14 below).
- **Over every position the experts use what they hear, and the group barely
  moves.** Switching hearing off costs 0.17 to 0.52 points. Each expert is 0.16
  to 0.58 above its twin's. The group is between 0.12 below keep training and
  0.22 above it.
- **No arm passes the rule.** The closest, a map per sender over every
  position, is 0.11 and 0.13 above its twin on test (9 and 10 of 10 trial
  seeds) and misses on validation by one trial seed.
- **An MLP in place of the linear map does not raise the group.**
- **Stage 2 itself is the large effect.** With nobody hearing, the group goes
  from 50.3% to 57.0% on test.

**What it supports.** A limit on section 6.9: the confirmed gain needed
experts trained together from scratch. In the setting nearest to combining
existing models, hearing adds about a tenth of a point.

**Source.** `docs/reports/post-training-registers/claude-fable-5-2/report.tex`;
design in `docs/studies/post-training.md`.

### 6.12 Running, not read. Leave out

A further block of runs was launched on 2026-12-21: the design of section 6.9
with 2, 3 and 5 experts and with 1, 2, 5 and 11 exchange points. It has not
been read. Nothing from it is in any file here.

## 7. What the text can say, and what it cannot

**It can say:**

- A channel trained into frozen experts beats bagging on every testbed. On
  Fashion-MNIST it also beats a gate, including one widened to the channel's
  number of trained weights. The digits and PACS pages report the same against
  gates of comparable size; that is not checked in this sheet.
- With frozen experts of the usual kind, each given the whole input, the
  control in which each expert hears only itself does as well as every arm in
  which experts hear each other, on all four testbeds. The gain comes from the
  trained part added to each expert.
- Hearing the others raises each expert's own accuracy, in every study that
  measured it, and the experts come to agree more often.
- Hearing raises the group in the reviewed settings of beat 4, each with its
  limit: different parts of the image, three untrained experts, and ViTs
  trained together with message dropout.
- Three ViTs trained together with message dropout beat both `self` and a deep
  ensemble by about a point, on ten new trial seeds, at two sizes, when each
  run is read around its best validation accuracy. Keep that condition in the
  sentence until the caveat in section 6.9 is checked.

**It cannot say:**

- **Any number from section 6.3,** until the author has reviewed that study.
  The text may say that further settings are under review. It must already
  avoid the two claims that section 6.3 contradicts: that the channel beats the
  gate everywhere, and that the list of settings where hearing helps is
  complete.

- **"Communication improves the ensemble"** without naming the setting. With
  frozen experts given whole inputs it does not, except in sections 6.2 and
  6.3.
- **"The channel beats the gate everywhere."** Section 6.3, ε = 0.
- **"Attention learns whom to listen to."** On Fashion-MNIST it does not favour
  the senders that are right. The one place it is shown to find something is
  the split image (0.94 of its weight on the expert that holds a missing
  patch).
- **"Hearing never helps."** Sections 6.2, 6.3, 6.9 and 6.10.
- **Anything about language models.** Nothing was run on them.
- **A mechanism as a finding.** "The experts agree more" and "averaging adds
  less" are measured. "What an expert learns from the others, the group already
  knew" is a hypothesis and must be labelled as one.

## 8. The digits and PACS pages say the same about `self`

These are on this branch already and are not summarised here.

- `docs/studies/digits-five.md`: "The gain does not come from communication:
  the `self` mixer, where each expert hears only itself, is as good as or
  better than every communicating mixer." On MNIST-M with the channel trained
  on MNIST-M, `self` reaches 80.63% (individual loss, backward), the highest
  cell in the table and the one that passes the 63.2% oracle. Pooled, the
  hearing mixers are 1.02 ± 0.24 below `self`.
- `docs/studies/digits-five-v2.md`: 1 of 96 cells is above `self` beyond the
  95% bound and 6 are below.
- `docs/studies/pacs.md`: "Communication did not beat `self`." `self` gains
  3.10 over bagging, the hearing mixers 2.91 and 3.38.
- The digits page also shows beat 3: with `mean`, each expert is 2.8 to 4.0
  points more accurate than under `self`, agreement rises by more than 8, and
  about 8 points of images move from "some experts right, average right" to
  "all experts right", which the group had already answered correctly.

## 9. Where the text and these results differ today

Checked against `blog/draft.md` as committed on 2026-12-22 with its new
Introduction, and `blog/results-notes.md` as committed at `8b4ed64`. The
outline was brought in line on 2026-12-22.

1. **"Two settings" where hearing raises the group** (`draft.md`, the tl;dr;
   the new Introduction says "among them" and is fine). There are more. Three untrained experts (section 6.2) can be added now.
   The two from section 6.3 cannot be added until they are reviewed, so word
   the sentence so that it does not claim the list is complete.
2. **"Outperform parameter-matched MoE routing in every setting where we
   compared them"** (`draft.md`, "What's next?"; a TODO marks it. The new
   Introduction no longer makes the claim). Section 6.3: at ε = 0 the gate is 26 points ahead of the best channel
   arm. Whether that gate has the channel's number of weights is not checked.
3. **The Method section describes only the Fashion-MNIST channel** (learned
   readings, r, queries and keys). The CIFAR-100 channels are different and
   need a paragraph each: translation, mixer and write for frozen experts
   (section 6.6); a per-position linear map of the average stream for experts
   trained together (section 6.8).
4. **Experimental detail is thin throughout** (`draft.md`, "Experiments";
   `results-notes.md`). The setup paragraphs should carry, per testbed: the
   data split, the experts' sizes and recipes, what trains and for how long,
   the number of trial seeds, how a run is read, and the rule a result was
   judged by. Section 6 has these.
5. **The epoch-dependence caveat** of section 6.9 is not in the text.
6. **"±" is not explained** anywhere in the text (section 4).

## 10. What is not in git

- **The raw runs.** Per-run results and the scripts that read them stay on one
  author's machine (277 MB). A report's tables hold the numbers; they cannot be
  recomputed from this branch.
- **The files the review guides cite** (`analysis/*.txt`).
- **The code.** The CIFAR-100 studies' code is on a branch that is not on the
  remote, and so is the code of the oversampling and false-label studies. The
  four pages under `docs/testbed/` that came with the study pages
  (`experts.md`, `end-to-end.md`, `grafting.md`, `translation.md`) describe
  that code.
- **Earlier versions and review rounds** of the reports.
