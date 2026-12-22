# Post-training

Three ViT experts are first trained apart, each with a few register tokens.
Then they are trained on together, with no weight frozen, on images none of
them has seen, and the only thing they exchange is their register tokens. The
question: **does hearing each other's registers during this second stage
raise the group's answer above what the same experts reach when they train on
without hearing?**

Proposed by the user on 2026-12-20: "pre-train experts (with some number of
register tokens) to be individually good. Then post train with exchange
points and no expert freezing. I want the communication in this post training
setting to be only over the register tokens of each other not every position
token", post-training "on a held-out share of the data as before".

It sits between the two settings studied so far. In the frozen-expert studies
the experts were trained apart and never changed again. In the
[trained-together study](v4-end-to-end.md) they heard each other from the
first step, at every position. Here they start apart, as in the first, and
then change together, as in the second, through a much narrower exchange.

Toy example: three experts each look at a truck image. Each carries 64 patch
rows, a class token and 4 register rows. After block 4, expert 1 adds to each
of its own 4 register rows a learned map of what it hears there: under `self`
its own register row, under `mean` the average of the three experts' register
rows. Its patches and its class token are not touched by the exchange; they
can only pick up what was heard by attending to the registers in the blocks
that follow.

This page covers the build, **step 0, the calibration** (the experts are
pre-trained and measured, and the second stage's recipe is looked for on two
arms that hear nobody; sections 4 to 6, results in section 9), **step 1, the
comparison** of arms that hear with their twins (section 7, results in 9.5),
and **step 2, the MLP block** (section 10, results in 10.1).

**The answer so far** (2026-12-21, sections 9.5, 10.1 and 10.2). No. Over
the registers, what is heard is not used in any of the five forms tried: the
trained group answers the same with hearing switched off, and no form ends
above the experts that train on without hearing. The three linear forms end
within 0.05 points of their twins; the two MLP forms lead their twins by
0.15 and 0.08 points at the long recipe, where the twin itself ends lower. Over every position the experts do use what
they hear, each expert gains 0.2 to 0.6 points, and the group stays within
0.22 points of the experts that train on without hearing. The second stage
itself lifts the group by 6.7 points.

## 1. Settings

| | |
|---|---|
| data | CIFAR-100, the testbed's split: 25,000 images for stage 1 (the expert split), 20,000 for stage 2 (the joint split), 5,000 joint_val, 10,000 test |
| experts | 3 ViTs of the v4 size (12×96, 4×4 patches) with 4 register tokens each: 1,363,396 weights |
| stage 1 | each expert trained apart by the seed-only scheme (its own start, batch order and crops) with the ViT's recipe: AdamW, peak rate 1e-3, 200 epochs, batch 256, crop and flip. Trained once per trial seed and cached as a pool |
| stage 2 | the three trained on together on the 20,000 new images, every weight unfrozen, with the ViT's recipe at another peak rate and length (section 5) |
| exchange points | after block 4 and after block 8, as in the trained-together study |
| loss | each expert's own cross-entropy |
| trial seeds | 0 to 2 for the calibration; the later comparison uses other trial seeds, so the recipe is not chosen on the runs it is used to compare |

Every arm of a trial seed starts stage 2 from the same three pre-trained
experts. The maps an arm adds start at zero, so before stage 2's first step
every arm's group answers exactly as the pre-trained experts do.

## 2. Register tokens

A register token (Darcet et al. 2024) is one more row of the ViT's stream: a
learned vector, the same for every image at the start of the stream, that
the blocks can write to and read from like any row. The head never reads it.

How the experts carry them, following the paper's code (the DINOv2 and timm
libraries, read at the source):

| | this build | published code |
|---|---|---|
| place | right after the class token: class token, 4 registers, 64 patches | the same |
| position entry | none: the registers are put in after the positions are added | the same |
| at the output | not read; the head reads the class token | the same |
| weight decay | none | none in timm; decayed in DINOv2 |
| start | each register its own draw, spread 0.02 (as the position entries) | all within 1e-6 of zero, so alike |

The start is the one departure, and it is Claude's choice: registers that
start alike can only be told apart by training, and in a small ViT trained
for 200 epochs they might stay copies of one register. Section 6 measures how
alike they end up.

The paper found that registers change accuracy by −0.1 to +0.5 points in
large, long-trained models. Nothing is expected from them alone here. Their
role is to be the place of the exchange.

## 3. The exchange over registers

Notation: $x_{i,p}$ is expert $i$'s stream at exchange point $p$ for one
image; $r_{i,p,k}$ is its register row $k$ there ($k = 1, \dots, R$, with
$R = 4$); $W_{i,p}$ is expert $i$'s write at $p$, one linear map
$C \to C$ with bias, the same for its $R$ registers, starting at zero.

At each exchange point every expert adds, to each of its register rows, the
map of what it hears at that register:

$$
r_{i,p,k} \;\leftarrow\; r_{i,p,k} + W_{i,p}\, h_{i,p,k} ,
\qquad
h_{i,p,k} =
\begin{cases}
r_{i,p,k} & \texttt{self} \\[4pt]
\dfrac{1}{\lvert K_i \rvert} \displaystyle\sum_{j \in K_i} r_{j,p,k} & \texttt{mean}
\end{cases}
$$

with $K_i$ the experts receiver $i$ hears on the image (itself and those
message dropout keeps). Every other row of $x_{i,p}$ is left as it is. This
is the trained-together study's exchange ([the trainer](../testbed/end-to-end.md))
restricted to the register rows (`positions="registers"`). Message dropout
drops all of a sender's registers at once.

The added weights are small: $C^2 + C = 9{,}312$ per expert and point, 55,872
for three experts and two points (about 1.4% of the experts' weights).

## 4. Arms of the calibration, and what each rules out

| arm | exchange | batches | what it is for |
|---|---|---|---|
| `keep-training` | none | each expert its own batch order and crops | the level reached by more training on new images with no interaction at all: any later gain must be above this |
| `self-registers` | `self` over the registers | one shared batch order and crop | the twin of every arm that will hear over the registers: the same added maps and the same shared batches, hearing only itself |

The two arms differ in two things, the added maps and the shared batches, so
the difference between them is not read as the effect of either. Each is a
reference for a later arm, not a comparison of its own.

## 5. The calibration (step 0)

**What is unknown.** No stored run trains these experts on after a first
stage. Published recipes for training a pre-trained ViT further keep the
augmentation and use a peak rate between 1/10 and 1/300 of the first stage's,
for 20 to 150 epochs (DeiT-III, MAE, BEiT). One paper (Ash and Adams 2020)
found that a network trained on half the data and then on all of it ends 3 to
6 points below one trained on all of it from the start, on CIFAR-10 and
CIFAR-100. So a rate that is too high may undo stage 1, and one that is too
low may learn nothing from the new images.

**The grid.** Stage 2 uses the ViT's recipe (AdamW, weight decay 0.05, cosine
schedule with 5% warm-up, label smoothing 0.1, gradient clipping at 1, batch
256, crop and flip) with two things replaced:

| | values |
|---|---|
| peak rate | 1e-3 (stage 1's), 3e-4, 1e-4, 3e-5 |
| length | 10, 30, 100 epochs |

Both arms run every cell on trial seeds 0 to 2: $2 \times 4 \times 3 \times 3
= 72$ runs, after 3 pre-training jobs and 3 jobs of register checks
(section 6), one of each per trial seed.

**How it is read (fixed before any run; Claude's choices).**

- A run is read at its last epoch, where the schedule has brought the rate to
  zero. The testbed's usual rule (the 5 epochs around the best joint_val
  epoch) is not used: a 10-epoch run has too few epochs for it, and the
  choice here is between whole recipes, not between epochs of one.
- A cell is the average over the three trial seeds of the group's accuracy on
  joint_val. Test is reported beside it and decides nothing.
- The recipe proposed for the later comparison is the best cell of
  `self-registers`, the arm every hearing arm is compared with. Cells within
  0.2 points of the best count as level with it; among level cells the
  shorter is taken, then the lower rate. `keep-training`'s best cell is
  reported beside it. If the two arms' best cells differ, both are shown and
  the choice is the user's.
- If the best cell is on an edge of the grid (the lowest or highest rate, or
  100 epochs), the grid is extended on that side before anything is chosen.

**Also reported per cell:** each expert's accuracy, the agreement between
experts, each expert's accuracy on the stage-2 training images (`train/`) and
on the stage-1 training images (`stage1_train/`, how much of stage 1 is
kept), the lowest joint_val accuracy on the way (a fall at the start of stage
2), and for `self-registers` how much its maps add
(`joint_val/injection_ratio`, over the register rows' size).

## 6. The register checks

Run once per trial seed on the pre-trained experts, as a job of its own that
no stage-2 run waits for. Nothing is trained except a linear readout. All are on images the experts have not
seen.

Notation: $f_i$ is expert $i$; $x_{i,p}(n)$ its stream at point $p$ for
image $n$; a set of rows $T$ is the registers, the class token, or four
patch rows spread over the grid (for scale). Points: after block 4, after
block 8 (the exchange points) and after block 12 (the last block, where only
the class token reaches the head, so every number for the registers there is
zero by construction: a check of the code, not a result).

| check | quantity | fixed by construction |
|---|---|---|
| interventions | accuracy and share of answers changed when rows $T$ are changed at $p$ | registers at block 12: no answer changes |
| readout | accuracy of a linear map from rows to the class | chance is 1% |
| alike | cosine between two registers of one image | 1 if the registers are copies |
| varies | spread of a row across images over its size | 0 at the embedding for a register |

**Does the expert use its registers?** At point $p$ the rows $T$ of the
stream are changed and the rest of the expert runs on:

$$
\tilde{x}_{i,p}(n)[T] =
\begin{cases}
x_{i,p}(n')[T] & \texttt{swapped}: \text{the rows of another image } n' \\[2pt]
\frac{1}{B}\sum_{m} x_{i,p}(m)[T] & \texttt{mean}: \text{the batch's mean rows} \\[2pt]
\text{taken out of the stream} & \texttt{removed}
\end{cases}
$$

Reported: the expert's accuracy after the change, minus its accuracy
untouched, and the share of images whose answer changes. *Reading:* if
swapping the registers changes about as few answers as swapping four patches,
the expert barely uses them; if it changes many, as swapping the class token
does at block 8, the answer runs through them. `swapped` against `mean` tells
"it needs registers of the usual kind" from "it needs this image's registers".

**Do the registers tell images apart?** This is what matters for another
expert hearing them. A linear map from the rows to the 100 classes is fitted
by ridge regression onto one-hot targets on the 20,000 stage-2 images and
scored on joint_val, the register paper's own test (its appendix D.2: 71% from
a register against 85% from the class token, in a large model):

$$
\hat{W} = \arg\min_W \; \tfrac{1}{N}\lVert XW - Y \rVert^2 + \lambda \lVert W \rVert^2 ,
$$

with $X$ the standardised rows, $Y$ the centred one-hot classes, and
$\lambda$ the best of $\{10^{-3}, 10^{-2}, 10^{-1}, 1\}$ on a fifth of the
fitting images held out. *Reading:* against the same readout from the class
token and from the mean over the patches at the same point. A register near
1% holds nothing another expert could use; one near the class token holds
most of what the expert knows there.

**Are they four registers, or one?** Two numbers per point:

$$
\texttt{registers\_cosine} = \operatorname{mean}_{n,\,k \neq l}\; \cos\!\big(r_{i,p,k}(n),\, r_{i,p,l}(n)\big),
\qquad
\texttt{varies} = \frac{\sqrt{\operatorname{mean}_c \operatorname{Var}_n\, r_{c}(n)}}{\sqrt{\operatorname{mean}_{n,c}\, r_{c}(n)^2}} .
$$

*Reading:* a cosine near 1 means the four registers are copies of one, so the
exchange has one slot, not four. `varies` near 0 means a row is the same for
every image, so it cannot carry anything about the image; it is given for the
class token and the mean over the patches too.

## 7. The comparison (step 1)

Approved by the user on 2026-12-20, after the calibration was read and the
comparison proposed at two recipes: "alright schedule the experiments for
overnight and run them".

**Settings.** Trial seeds 5 to 14, ten the calibration did not use. Each
trial seed's three experts are pre-trained as in stage 1, and every arm of
the trial seed starts stage 2 from those same experts. Every arm runs at two
stage-2 recipes:

| peak rate | epochs | steps | why |
|---|---|---|---|
| 3e-4 | 10 | 790 | the calibration's pick by its rule (section 9.2) |
| 3e-5 | 100 | 7,900 | ends within a point of it (55.0% against 55.7% on joint_val) after ten times the steps, so a null at 790 steps cannot be put down to the maps having had too little time |

10 arms × 2 recipes × 10 trial seeds = 200 runs, after 10 pre-training jobs.

**The arms.** Every arm that hears uses the `mean` mixer of section 3. Where
the table says message dropout, each other expert is left out of what a
receiver hears with probability 0.3 per training image, the rate confirmed
in the [trained-together study](v4-end-to-end.md).

| arm | hears | rows exchanged | maps | message dropout | read against |
|---|---|---|---|---|---|
| `keep-training` | nobody, no maps | — | — | — | — |
| `self-registers` | itself | registers | one per expert | — | — |
| `mean-registers` | the average | registers | one per expert | — | `self-registers` |
| `mean-registers-message-dropout` | the average | registers | one per expert | 0.3 | `self-registers` |
| `self-registers-sender-maps-message-dropout` | itself | registers | one per expert and sender | 0.3, on its maps | — |
| `mean-registers-sender-maps-message-dropout` | each sender through its own map | registers | one per expert and sender | 0.3 | the arm above |
| `self-all` | itself | every position | one per expert | — | — |
| `mean-all-message-dropout` | the average | every position | one per expert | 0.3 | `self-all` |
| `self-all-sender-maps-message-dropout` | itself | every position | one per expert and sender | 0.3, on its maps | — |
| `mean-all-sender-maps-message-dropout` | each sender through its own map | every position | one per expert and sender | 0.3 | the arm above |

What each is there for:

| arm | what it removes or answers |
|---|---|
| `keep-training` | the usual way to continue: each expert its own batches, no added weights. An arm that beats its twin but not this has not beaten doing nothing special |
| the four `self-…` arms | each is the twin of the arm or arms that hear with the same rows and maps: it removes "the added maps and the shared batches help, not the hearing" |
| `mean-registers` | the setting as proposed: experts hear the average of each other's registers |
| `mean-registers-message-dropout` | whether the dropout that made hearing help for experts trained together does so here |
| `mean-registers-sender-maps-message-dropout` | removes "one map of an average cannot tell three senders apart": experts trained apart need not use their registers alike |
| `mean-all-message-dropout` | the trained-together study's confirmed exchange, started from experts trained apart. If the arms over registers show nothing, this says whether it is the registers or the two stages |
| `mean-all-sender-maps-message-dropout` | the same question with a map per sender, the form papers use to join networks trained apart |

**A map per sender.** With $W_{i,j,p}$ expert $i$'s write for sender $j$ at
point $p$ (a linear map $C \to C$ with bias, starting at zero), a receiver
adds to its register row $k$ the average of each sender's register $k$ through
that sender's map; its twin puts its own register through the same maps:

$$
r_{i,p,k} \;\leftarrow\; r_{i,p,k} + \frac{1}{\lvert K_i \rvert} \sum_{j \in K_i} W_{i,j,p}\, r_{j,p,k}
\qquad\text{(twin: } W_{i,j,p}\, r_{i,p,k} \text{ in the sum)} .
$$

*Reading:* the one map of section 3 assumes direction $c$ of a register
means the same in every expert. Experts trained apart from different starts
give no reason to think so; the papers that join two networks trained apart
put a learned token-wise linear layer between them (model stitching, Bansal
et al. 2021). The twin's $K_i$ is drawn as the arm's is, so it loses maps
when the arm loses senders. Over every position the same holds for every row
of the stream, with one further map per sender shared by the class token and
the registers.

Added weights, three experts and two points together, against the experts'
4,090,188:

| | one map per expert | one per expert and sender |
|---|---|---|
| registers | 55,872 (1.4%) | 167,616 (4.1%) |
| every position | 111,744 (2.7%) | 335,232 (8.2%) |

**What is measured besides accuracy.** Every epoch, on joint_val, for each
arm that hears, the trained group is also run

- with hearing switched off (`hearing_off`): each expert hears itself alone,
  through its one map, or under a map per sender through its map for itself;
- with every receiver hearing the other experts on another image
  (`shuffled_senders`).

*Reading:* if neither moves the group's accuracy, the group does not use
what it hears, whatever its accuracy is. `injection_ratio` says how much the
maps add over the size of the rows exchanged.

**Rule, fixed before the runs** (Claude's choice: the trained-together
study's confirmation rule). Read at the last epoch, per recipe, over the ten
trial seeds. An arm that hears passes at a recipe if all three hold:

- arm − twin on test is above zero on average and on at least 8 of the 10
  trial seeds;
- the same on joint_val;
- its test accuracy, averaged, is not below `keep-training`'s.

Ten comparisons are read (five arms that hear, two recipes). For an arm no
different from its twin the chance of 8 of 10 or more is 5.5% on one split,
so one pass among ten can be chance: a pass is confirmed on new trial seeds
before it is called a result. Differences are reported in points beside it;
for scale, hearing with message dropout was +1.13 points above its twin when
the experts were trained together.

**Expectation, written before the runs** (a guess). The arms over the
registers stay within 0.3 points of their twins at both recipes, because the
pre-trained experts barely read their registers (section 9.3). If an arm
passes, it is one over every position.

**Not in this step:** the number of registers, attention over the registers,
other dropout rates, a rate of their own for the maps, a class-token-only
arm, partial images.

## 8. Claude's choices, for the user to confirm

- the study's name, "post-training", and its arm names;
- 4 registers; each starting as its own draw (section 2);
- one map shared by an expert's registers at a point, register $k$ paired
  with register $k$ of the sender;
- the class token left out of the exchange (asked for), and the patches too;
- stage 1 is the full ViT recipe on the 25,000 images, the three experts on
  the same images, differing in start, batch order and crops (the frozen
  studies gave each expert a class-skewed share);
- stage 2 keeps the augmentation, the optimiser and its weight decay, and
  starts a fresh optimiser;
- the grid, the trial seeds 0 to 2, and the reading rule of section 5;
- `keep-training` gives each expert its own batches, as the deep ensemble of
  the trained-together study has;
- the register checks of section 6, the readout among them (asked for: the
  swap check only).

For the comparison (section 7):

- ten trial seeds at once, 5 to 14, where the first proposal had a first
  look on five: a run turned out to cost minutes, not the hour estimated;
- both recipes, and which two;
- `mean-registers` without message dropout added, as the setting was first
  described; message dropout at 0.3 everywhere else;
- the map per sender, its start at zero, and its use over every position
  too (the first proposal had it over the registers alone);
- the twin of a map per sender: the same maps, dropped as senders are, each
  fed the expert's own rows;
- hearing switched off, under a map per sender, leaves the map for itself;
- the rule.

## 9. Results

78 jobs ran on the lab on 2026-12-20, 19:24 to 21:20, none failed. Read the
same evening with `python -m studies.post_training.read`; the result files
are in `cache/post_training/results/`, the reader's tables in
`cache/post_training/read.md`, the numbers per trial seed in
`cache/post_training/read_detail.txt`. Every number is a mean over trial
seeds 0 to 2 unless it says otherwise.

### 9.1 The pre-trained experts

| | group, test | one expert, test | group, joint_val | one expert, its stage-1 training images |
|---|---|---|---|---|
| after stage 1 (25,000 images) | 50.5% | 45.3% | 49.5% | 99.98% |

For scale: three ViT experts without registers trained from the start on all
45,000 images (the [trained-together study](v4-end-to-end.md), trial seeds 0
to 4) are at 52.6% each and 58.8% as a deep ensemble on test.

### 9.2 The calibration

**Group on joint_val at the last epoch** (`keep-training` / `self-registers`):

| peak rate | 10 epochs | 30 epochs | 100 epochs |
|---|---|---|---|
| 1e-3 | **55.87** / 55.35 | 53.57 / 53.49 | 52.08 / 51.74 |
| 3e-4 | 55.63 / **55.69** | 54.10 / 53.91 | 52.85 / 52.81 |
| 1e-4 | 54.45 / 54.61 | 55.12 / 55.16 | 53.43 / 53.46 |
| 3e-5 | 52.67 / 52.73 | 54.47 / 54.51 | 54.93 / 55.05 |

**Group on test at the last epoch** (the same order; decides nothing):

| peak rate | 10 epochs | 30 epochs | 100 epochs |
|---|---|---|---|
| 1e-3 | 56.51 / 56.33 | 54.21 / 54.19 | 52.41 / 52.31 |
| 3e-4 | 56.99 / 57.20 | 54.97 / 55.00 | 53.52 / 53.36 |
| 1e-4 | 55.97 / 56.10 | 56.38 / 56.52 | 53.72 / 53.80 |
| 3e-5 | 54.21 / 54.18 | 55.73 / 55.71 | 56.09 / 56.05 |

**One expert on its stage-2 training images / on its stage-1 training
images**, at the last epoch (`keep-training`; `self-registers` is within 0.4
points in every cell):

| peak rate | 10 epochs | 30 epochs | 100 epochs |
|---|---|---|---|
| 1e-3 | 88.4 / 78.7 | 99.9 / 66.7 | 99.98 / 56.8 |
| 3e-4 | 75.5 / 92.5 | 96.0 / 85.8 | 99.99 / 74.8 |
| 1e-4 | 62.7 / 96.1 | 78.6 / 94.3 | 99.1 / 86.0 |
| 3e-5 | 54.0 / 98.7 | 62.5 / 97.0 | 79.7 / 94.8 |

What the tables show:

- **Stage 2 lifts the group by about 6 points with nobody hearing anybody.**
  At 3e-4 for 10 epochs the group goes from 49.5% to 55.7% on joint_val and
  from 50.5% to 57.1% on test; one expert goes from 45.3% to 52.2% on test.
  This is the level any arm that hears has to beat.
- **The two arms are level.** `self-registers` − `keep-training`, paired by
  trial seed over all 36 pairs, is −0.05 points on joint_val (spread 0.37)
  and +0.01 on test (spread 0.26). The maps of `self-registers` do move: at
  the last epoch they add between 5% (3e-5, 10 epochs) and 100% (1e-3, 100
  epochs) of the register rows' size, 17% to 18% at 3e-4 for 10 epochs.
- **No recipe goes above 55.9% on joint_val, at any epoch.** Four cells end
  between 55.0% and 55.9%: (1e-3, 10), (3e-4, 10), (1e-4, 30), (3e-5, 100).
  Each longer run at a given rate passes through the same level on the way
  and then falls: at 3e-4 for 100 epochs the group is at 54.8% after epoch
  10 and ends at 52.8%.
- **The cells that end low are the ones where each expert is right on nearly
  all of its stage-2 training images and on fewer of its stage-1 training
  images.** At 1e-3 for 100 epochs: 99.98% and 56.8% (from 99.98% before
  stage 2), group 52.1% on joint_val. At the four best cells an expert is
  right on 75% to 88% of its stage-2 training images.
- **No fall at the start.** Read once per epoch, the group never goes below
  its starting accuracy on joint_val, except by 0.3 points in one cell
  (`self-registers` at 1e-3 for 10 epochs).
- **Against training on all 45,000 images from the start** (9.1): the best
  post-trained group is at 57.0% to 57.2% on test against 58.8%, one expert
  at 52.2% against 52.6%. A rough comparison: other trial seeds, and those
  experts have no registers.

**Reading by the rule of section 5.**

- The best cell of `self-registers` is 3e-4 for 10 epochs (55.69% on
  joint_val, 57.20% on test); no other cell of that arm is within 0.2 points.
- The best cell of `keep-training` is 1e-3 for 10 epochs (55.87%; at 3e-4 for
  10 epochs it is at 55.63%). The two arms' best cells differ, so by the rule
  **the choice is the user's**.
- Two limits of the rule, seen only now. (1) A cell's spread over the three
  trial seeds is 0.1 to 0.5 points, so the 0.2 points the rule calls level is
  less than three trial seeds can tell apart: (1e-3, 10) and (3e-4, 10)
  cannot be separated. (2) The rule named the lowest and highest rate and 100
  epochs as edges, not 10 epochs, and both arms' best cells are at 10 epochs.
  Runs shorter than 10 epochs were not run.

### 9.3 The register checks

On the pre-trained experts, joint_val, mean over the three experts of each of
the three trial seeds. An expert alone is at 44.4% on joint_val.

**Does the expert use its registers?**

| point | rows changed | accuracy change, swapped | answers changed, swapped | answers changed, removed |
|---|---|---|---|---|
| block 4 | 4 registers | −0.17 | 8.6% | 8.6% |
| block 4 | 4 patches | −1.21 | 21.4% | 9.6% |
| block 4 | class token | −32.4 | 86.2% | — |
| block 8 | 4 registers | −0.02 | 7.7% | 6.8% |
| block 8 | 4 patches | −0.26 | 10.2% | 5.1% |
| block 8 | class token | −42.8 | 98.2% | — |

Barely. Giving an expert another image's registers changes its answer on
about 8% of images and its accuracy by less than 0.2 points, less than
swapping four of its 64 patches does. At block 12 every number for the
registers is zero, as it must be.

**Do the registers tell images apart?** (linear readout of the class)

| point | all four registers | one register | class token | mean of patches |
|---|---|---|---|---|
| block 4 | 28.2% | 23.9% | 25.6% | 25.3% |
| block 8 | 34.5% | 30.7% | 35.0% | 28.1% |
| block 12 | 38.0% | 31.7% | 44.4% | 24.3% |

Yes. At both exchange points the four registers hold about as much about the
class as the class token does.

**Are they four registers, or one?** The cosine between two registers of one
image is 0.86 at block 4 and 0.85 at block 8; all four together read out 4
points better than one. Closer to one than to four. A register varies less
from image to image than the class token (`varies` 0.55 and 0.63 against
0.81 and 0.95).

**What the three checks say together, for an arm that hears.** What a sender
has in its registers is worth hearing: about what its class token holds. But
the receiver starts stage 2 barely reading its own registers, so whatever is
written there changes few answers until training makes the expert read them.
`self-registers` is in line with this: its maps grow and its accuracy stays
level with `keep-training`. Whether an arm that hears makes the experts read
their registers is not measured by anything here.

### 9.4 Open, for the user

1. **The stage-2 recipe.** By the rule: 3e-4 for 10 epochs (1.7 minutes a
   run). Its limits are in 9.2. Claude's proposal: do not spend more runs on
   the two arms that hear nobody, because the level they reach is flat
   across four recipes; run the comparison of section 7 at two recipes, the
   rule's (3e-4, 10 epochs: 790 steps) and one with ten times the steps at
   nearly the same level (3e-5, 100 epochs: 55.0% on joint_val, 17.6 minutes
   a run), so that a null result at 790 steps cannot be put down to the maps
   having had too little time. The other way is to extend the grid first to
   3 and 5 epochs at 1e-3 and 3e-4 (24 runs, about 10 minutes).
   *Answered on 2026-12-20:* the user had the comparison run overnight at
   the two recipes; the grid was not extended.
2. **The comparison itself** (section 7): approved the same evening.

### 9.5 The comparison

Ran on the lab from 2026-12-20 22:04 to 2026-12-21 04:58: 10 pre-training
jobs and 200 runs, none failed. Every arm of a trial seed started from the
same pre-trained experts (the same stored experts and the same accuracy
before the first step, checked for all 200 runs). The pre-trained groups of
trial seeds 5 to 14 are at 50.3% on test (49.8% to 50.9%) and one expert at
45.2%, as in the calibration. The reader's tables are in
`cache/post_training/read_2026-12-21.md`, the numbers with their spread in
`cache/post_training/read_detail_2026-12-21.txt`.

Everything below is at the last epoch, over the ten trial seeds. A
difference is the mean over trial seeds of the paired difference, in points;
in brackets, how many trial seeds are above zero.

**Every arm.**

| arm | 3e-4 × 10: group, test | 3e-4 × 10: group, joint_val | 3e-4 × 10: one expert, test | 3e-4 × 10: agreement, test | 3e-5 × 100: group, test | 3e-5 × 100: group, joint_val | 3e-5 × 100: one expert, test | 3e-5 × 100: agreement, test |
|---|---|---|---|---|---|---|---|---|
| `keep-training` | 57.02 | 55.98 | 52.41 | 56.50 | 56.15 | 55.14 | 50.78 | 52.91 |
| `self-registers` | 56.97 | 55.81 | 52.39 | 56.55 | 56.10 | 55.00 | 50.75 | 52.79 |
| `mean-registers` | 56.95 | 55.80 | 52.37 | 56.55 | 56.08 | 55.02 | 50.79 | 52.82 |
| `mean-registers-message-dropout` | 56.93 | 55.83 | 52.37 | 56.56 | 56.11 | 54.98 | 50.80 | 52.84 |
| `self-registers-sender-maps-message-dropout` | 56.98 | 55.80 | 52.37 | 56.53 | 56.10 | 55.01 | 50.77 | 52.82 |
| `mean-registers-sender-maps-message-dropout` | 56.96 | 55.84 | 52.37 | 56.60 | 56.13 | 55.00 | 50.78 | 52.83 |
| `self-all` | 57.10 | 55.93 | 52.50 | 56.60 | 56.01 | 55.02 | 50.69 | 52.56 |
| `mean-all-message-dropout` | 57.12 | 56.06 | 52.66 | 57.18 | 56.16 | 55.11 | 50.90 | 53.12 |
| `self-all-sender-maps-message-dropout` | 57.13 | 55.93 | 52.47 | 56.65 | 56.07 | 55.06 | 50.71 | 52.62 |
| `mean-all-sender-maps-message-dropout` | 57.25 | 56.10 | 52.87 | 57.75 | 56.20 | 55.24 | 51.01 | 53.39 |

**Each arm that hears, against its twin, at 3e-4 for 10 epochs.**

| arm that hears | arm − twin: group, test | group, joint_val | one expert, test | agreement, test | arm − `keep-training`, test | hearing off − as trained, joint_val | other image's senders − as trained | passes |
|---|---|---|---|---|---|---|---|---|
| `mean-registers` | -0.02 (3 of 10) | -0.01 (3 of 10) | -0.02 (4 of 10) | +0.00 (6 of 10) | -0.07 (4 of 10) | +0.03 (6 of 10) | +0.05 (7 of 10) | no |
| `mean-registers-message-dropout` | -0.05 (2 of 10) | +0.02 (6 of 10) | -0.02 (3 of 10) | +0.01 (6 of 10) | -0.10 (4 of 10) | +0.01 (4 of 10) | +0.01 (6 of 10) | no |
| `mean-registers-sender-maps-message-dropout` | -0.03 (3 of 10) | +0.04 (5 of 10) | -0.00 (4 of 10) | +0.07 (9 of 10) | -0.07 (4 of 10) | +0.00 (4 of 10) | -0.01 (4 of 10) | no |
| `mean-all-message-dropout` | +0.01 (4 of 10) | +0.13 (8 of 10) | +0.16 (9 of 10) | +0.59 (10 of 10) | +0.09 (6 of 10) | -0.31 (0 of 10) | -0.27 (1 of 10) | no |
| `mean-all-sender-maps-message-dropout` | +0.11 (9 of 10) | +0.17 (7 of 10) | +0.40 (10 of 10) | +1.10 (10 of 10) | +0.22 (8 of 10) | -0.37 (0 of 10) | -0.44 (1 of 10) | no |

**The same at 3e-5 for 100 epochs.**

| arm that hears | arm − twin: group, test | group, joint_val | one expert, test | agreement, test | arm − `keep-training`, test | hearing off − as trained, joint_val | other image's senders − as trained | passes |
|---|---|---|---|---|---|---|---|---|
| `mean-registers` | -0.02 (4 of 10) | +0.02 (6 of 10) | +0.05 (8 of 10) | +0.03 (5 of 10) | -0.07 (3 of 10) | +0.04 (6 of 10) | -0.01 (5 of 10) | no |
| `mean-registers-message-dropout` | +0.02 (7 of 10) | -0.02 (3 of 10) | +0.05 (9 of 10) | +0.06 (8 of 10) | -0.03 (2 of 10) | +0.04 (6 of 10) | +0.02 (6 of 10) | no |
| `mean-registers-sender-maps-message-dropout` | +0.02 (3 of 10) | -0.00 (5 of 10) | +0.01 (7 of 10) | +0.01 (6 of 10) | -0.02 (4 of 10) | +0.00 (6 of 10) | -0.01 (4 of 10) | no |
| `mean-all-message-dropout` | +0.15 (9 of 10) | +0.09 (7 of 10) | +0.21 (10 of 10) | +0.55 (10 of 10) | +0.01 (5 of 10) | -0.17 (3 of 10) | -0.12 (3 of 10) | no |
| `mean-all-sender-maps-message-dropout` | +0.13 (10 of 10) | +0.18 (7 of 10) | +0.30 (10 of 10) | +0.77 (10 of 10) | +0.05 (6 of 10) | -0.37 (0 of 10) | -0.39 (1 of 10) | no |

How much ten trial seeds tell apart: arm − twin on the group's test accuracy
spreads by 0.05 to 0.14 points from one trial seed to the next (standard
error of the mean 0.02 to 0.04), so a difference of 0.1 points shows. Arm −
`keep-training` spreads by 0.3 points at the short recipe and 0.1 at the
long one (standard error 0.1 and 0.04).

**What the tables say.**

1. **No arm passes the rule**, at either recipe.
2. **Over the registers, hearing changes nothing.** The three arms are
   within 0.05 points of their twins on test and on joint_val at both
   recipes; so is one expert's accuracy, and the agreement is within 0.07.
   Switching hearing off, or giving each receiver the other experts on
   another image, moves the trained group by 0.05 points or less. The maps
   are not idle: they add 11% to 18% of the size of the register rows.
   *Reading:* the group ends in the same place whether an expert's registers
   receive its own registers or the others'. In line with the register check
   of 9.3, where swapping an expert's registers for another image's moved
   its accuracy by under 0.2 points.
3. **Over every position, the experts use what they hear, each expert
   gains, and the group gains about 0.1 points.** Switching hearing off
   costs the trained group 0.17 to 0.37 points on joint_val. One expert is
   0.16 to 0.40 points above the twin's (9 or 10 of 10 trial seeds), and the
   experts agree on 0.55 to 1.10 points more of the test images (10 of 10).
   The group is +0.01 to +0.15 on test. With a map per sender it is +0.11
   and +0.13 (9 and 10 of 10): the test part of the rule holds at both
   recipes, and the joint_val part is one trial seed short at both (+0.17
   and +0.18, 7 of 10).
4. **A map per sender** changes nothing over the registers. Over every
   position it is the larger version of the one-map arm: at the short recipe
   one expert +0.40 against +0.16, agreement +1.10 against +0.59, the group
   +0.11 against +0.01.
5. **Against `keep-training`, no arm is clearly ahead.** The largest
   difference is +0.22 (8 of 10, standard error 0.09) for the map per sender
   over every position at the short recipe; at the long recipe the same arm
   is at +0.05. At the long recipe the twins over every position end below
   `keep-training` (`self-all` −0.14, above it on 1 of 10 trial seeds; with
   a map per sender −0.08, 2 of 10) and the arms that hear end level with it
   (+0.01 and +0.05).
6. **What moves the group is stage 2 and its recipe, not the arm.** The ten
   arms are within 0.32 points of each other at the short recipe (56.93% to
   57.25%) and within 0.19 at the long one (56.01% to 56.20%). The short
   recipe ends 0.88 points above the long one (`keep-training`, 10 of 10).
   Stage 2 itself lifts the group by 6.7 points, from 50.3% to 57.0%.

For scale: when the experts were trained together from scratch, hearing with
message dropout was 1.13 points above its twin.

**Against the expectation of section 7.** It held: the arms over the
registers are within 0.05 points of their twins (the guess was 0.3), no arm
passes, and the arm closest to passing is over every position.

### 9.6 The calibration's short side

24 runs on 2026-12-21, 07:22 to 07:30, last in the queue: the calibration's
two arms at 3 and 5 epochs on trial seeds 0 to 2 (section 10). The 10-epoch
columns are the calibration's, from 9.2. Group accuracy at the last epoch:

| peak rate | arm | joint_val, 3 epochs | joint_val, 5 epochs | joint_val, 10 epochs | test, 3 epochs | test, 5 epochs | test, 10 epochs |
|---|---|---|---|---|---|---|---|
| 0.001 | `keep-training` | 54.80 | 55.73 | 55.87 | 56.32 | 57.20 | 56.51 |
| 0.001 | `self-registers` | 54.82 | 55.44 | 55.35 | 56.43 | 56.99 | 56.33 |
| 0.0003 | `keep-training` | 53.91 | 54.91 | 55.63 | 55.51 | 56.39 | 56.99 |
| 0.0003 | `self-registers` | 54.07 | 55.02 | 55.69 | 55.49 | 56.44 | 57.20 |

*Reading:* a shorter stage 2 is not better. At 1e-3, 5 epochs is level with
10 epochs on joint_val and above it on test (57.20% and 56.99% against
56.51% and 56.33%), which is the level 3e-4 reaches in 10 epochs; 3 epochs
is lower. At 3e-4, 5 epochs is 0.7 points below 10 epochs on joint_val. So
the calibration's top, about 55.9% on joint_val and 57.2% on test, was not
the edge of the grid hiding a higher level, which was the second limit named
in 9.2. Three trial seeds: 0.3 points between two cells is not a difference.

## 10. The MLP block (step 2)

Asked for by the user on 2026-12-20, for the hours left after the comparison:
"what can you come up with in the 3 hour window that experiments with adding
MLP layers between the attentions which produce the messages ... the tokens
after attention pass through an MLP (shared? per expert? idk) during an
exchange prior ro adding"; the proposal below was approved with "alright
schedule it".

**The part.** In every arm so far, what an expert hears goes through one
linear map before it is added. Here it goes through a small network:

$$
r_{i,p,k} \;\leftarrow\; r_{i,p,k} + U_{i,p}\, \operatorname{GELU}\!\big(D_{i,p}\, \operatorname{LN}(h_{i,p,k})\big),
$$

with $h$ what the expert hears (section 3), $D$ a linear map from 96 to 384
channels and $U$ a linear map back that starts at zero, so stage 2 still
begins exactly at the pre-trained experts. *Reading:* the shape of the ViT's
own MLP (four times the width, GELU), on what is heard, before it is added.
In the trainer it is the write `pointwise_norm_gelu_mlp`
([the trainer](../testbed/end-to-end.md)).

What three papers do, read at source on 2026-12-20:

| paper | what it adds | start | size |
|---|---|---|---|
| adapters (Houlsby et al. 2019) | a small MLP on a sublayer's output, before it is added back: the placement asked for | near zero ("a near-identity initialization is required for stable training") | bottleneck of 8 to 256 |
| AdaptFormer (Chen et al. 2022), for ViTs | layer-normed tokens, down-projection, ReLU, up-projection, beside the block's MLP | up-projection at zero | bottleneck 64, output scaled by 0.1 |
| Flamingo (Alayrac et al. 2022) | new cross-attention layers "followed by dense feed-forward layers" | each gated by $\tanh(\alpha)$, $\alpha = 0$; without the gate the overall score falls from 70.7 to 66.5 | feed-forward four times the width |

From them: the zero start (as every write here), the LayerNorm in front, and
a width between a bottleneck and four times the stream.

**One per expert, or one shared.** Per expert, each expert has its own
network at each point ($U_{i,p}, D_{i,p}$), as it has its own linear map.
Shared, the three experts use one network at each point ($U_p, D_p$),
trained by all three losses.

**Arms.** Every arm that hears uses the average with message dropout 0.3, so
that the comparison's arms with the same rows, hearing and dropout are its
linear references. Each `mean-…` arm is read against the `self-…` arm with
the same network.

| arm | network | hears | rows exchanged | its linear reference (section 7) |
|---|---|---|---|---|
| `self-registers-mlp` | one per expert | itself | registers | `self-registers` |
| `mean-registers-mlp-message-dropout` | one per expert | the average | registers | `mean-registers-message-dropout` |
| `self-registers-shared-mlp` | one for all three | itself | registers | `self-registers` |
| `mean-registers-shared-mlp-message-dropout` | one for all three | the average | registers | `mean-registers-message-dropout` |
| `self-all-mlp` | one per expert | itself | every position | `self-all` |
| `mean-all-mlp-message-dropout` | one per expert | the average | every position | `mean-all-message-dropout` |
| `self-all-shared-mlp` | one for all three | itself | every position | `self-all` |
| `mean-all-shared-mlp-message-dropout` | one for all three | the average | every position | `mean-all-message-dropout` |

What each is there for: a `self-…` arm removes "the added network helps, not
the hearing", which matters more here than for a linear map because the
network adds real capacity (table below); the shared arms answer the user's
question of one network or three; the every-position arms say whether an MLP
helps where the experts do read what is written.

Added weights, three experts and two points together, against the experts'
4,090,188 (one network is 74,400 weights):

| | one per expert | one shared |
|---|---|---|
| registers | 446,400 (10.9%) | 148,800 (3.6%) |
| every position | 892,800 (21.8%) | 297,600 (7.3%) |

**Settings.** Trial seeds 5 to 9, the comparison's first five, from the same
pre-trained experts, at the same two recipes: 8 arms × 5 trial seeds × 2
recipes = 80 runs, no pre-training. An MLP arm, its twin and the linear arms
of a trial seed all see the same batches and crops.

**What is read**, per recipe, at the last epoch, paired by trial seed:

- hearing: each `mean-…-mlp` arm − its twin, on test and joint_val;
- what the network alone adds: the MLP twin − the linear twin;
- the MLP against the linear map when hearing: the MLP arm − the linear arm
  that hears;
- the arm − `keep-training`;
- whether the group uses what it hears: `hearing_off` and `shuffled_senders`
  (section 7).

**Rule, fixed before the runs** (Claude's choice; the first-look rule of the
first proposal). An MLP arm goes on to ten trial seeds if it is at least 0.5
points above its twin on test on average and above it on at least 4 of the 5
trial seeds, at either recipe. Five trial seeds tell apart differences of
about half a point or more.

**Expectation, written before the runs** (a guess). Each MLP arm within 0.3
points of its twin; the arms over the registers level with theirs, for the
reason of section 7.

**Claude's choices, for the user to confirm.**

- "attention" read as the step that produces what is heard; the mixer stays
  the average, as in the comparison, so that the write is the only change;
- the network in place of the linear map, not beside it;
- four times the width, as the ViT's own MLP and Flamingo's (a hidden layer
  of 48 would have the linear map's weight count); no output scale;
- over every position, the class token and the registers share one network
  and the patches another, as with the linear map;
- five trial seeds, message dropout 0.3, both recipes, the rule;
- left out: a network after the add, which would see the expert's own token
  together with what it heard (a transformer block's order, and Flamingo's).

**After it, the calibration's short side.** The calibration's best cells
were at its shortest length (section 9.2). Its two arms run at 3 and 5
epochs at the two highest rates on trial seeds 0 to 2: 24 runs, last in the
queue.

**How it runs.** From a copy of the code beside the lab's checkout, so the
code the comparison runs from is not touched. A launcher on the lab starts
six workers when the comparison's workers have exited. No job starts after
08:00 on 2026-12-21.

### 10.1 Results

Scheduled on the lab on 2026-12-20 at 22:32, after a three-epoch run of each
of the eight arms at real size from the copy (all finished; every arm
started from the same accuracy as the linear arm). The launcher started the
block on 2026-12-21 at 04:58, when the comparison's last worker had exited;
its 80 runs ended at 07:31, none failed, and the 24 short calibration runs
after them are in 9.6. Every MLP arm started from the same pre-trained
experts as the comparison's arms of its trial seed (checked for all 80).

Everything below is at the last epoch, over trial seeds 5 to 9. The arms
with the linear map are the comparison's runs on those five trial seeds.
Differences are paired by trial seed, in points, with how many of the five
are above zero. Arm − twin on the group's test accuracy spreads by 0.04 to
0.28 points from one trial seed to the next, so five trial seeds do not tell
apart differences under about 0.2 points.

**Every arm, at 3e-4 for 10 epochs.**

| arm | group, test | group, joint_val | one expert, test | agreement, test | one expert, stage-2 training images | one expert, stage-1 training images |
|---|---|---|---|---|---|---|
| `keep-training` | 57.05 | 55.68 | 52.31 | 56.33 | 75.68 | 92.26 |
| `self-registers` | 56.93 | 55.70 | 52.32 | 56.45 | 75.78 | 92.25 |
| `mean-registers-message-dropout` | 56.88 | 55.77 | 52.30 | 56.48 | 75.70 | 92.23 |
| `self-all` | 57.13 | 55.68 | 52.38 | 56.44 | 76.36 | 91.13 |
| `mean-all-message-dropout` | 57.13 | 55.96 | 52.52 | 56.97 | 76.29 | 91.78 |
| `self-registers-mlp` | 56.97 | 55.69 | 52.29 | 56.37 | 75.87 | 92.20 |
| `mean-registers-mlp-message-dropout` | 56.96 | 55.73 | 52.31 | 56.42 | 75.77 | 92.21 |
| `self-registers-shared-mlp` | 56.89 | 55.76 | 52.32 | 56.47 | 75.77 | 92.25 |
| `mean-registers-shared-mlp-message-dropout` | 56.91 | 55.79 | 52.36 | 56.47 | 75.73 | 92.18 |
| `self-all-mlp` | 57.15 | 55.77 | 52.23 | 56.29 | 77.15 | 90.61 |
| `mean-all-mlp-message-dropout` | 57.16 | 56.08 | 52.66 | 57.69 | 77.29 | 90.62 |
| `self-all-shared-mlp` | 57.12 | 55.75 | 52.29 | 56.42 | 76.37 | 91.17 |
| `mean-all-shared-mlp-message-dropout` | 57.06 | 55.80 | 52.57 | 57.20 | 76.50 | 91.37 |

**Each MLP arm that hears, at 3e-4 for 10 epochs.** Its twin is the `self-…`
arm with the same MLP; the linear twin and the linear arm that hears are the
comparison's arms over the same rows.

| arm that hears | arm − twin: group, test | group, joint_val | one expert, test | agreement, test | twin − the linear twin, test | arm − the linear arm that hears, test | twin − `keep-training`, test | arm − `keep-training`, test | hearing off − as trained, joint_val | goes on |
|---|---|---|---|---|---|---|---|---|---|---|
| `mean-registers-mlp-message-dropout` | -0.01 (2 of 5) | +0.04 (3 of 5) | +0.01 (2 of 5) | +0.05 (3 of 5) | +0.04 (5 of 5) | +0.08 (4 of 5) | -0.08 (2 of 5) | -0.10 (2 of 5) | +0.02 (3 of 5) | no |
| `mean-registers-shared-mlp-message-dropout` | +0.02 (4 of 5) | +0.03 (3 of 5) | +0.04 (4 of 5) | -0.00 (1 of 5) | -0.04 (0 of 5) | +0.03 (3 of 5) | -0.16 (2 of 5) | -0.14 (2 of 5) | -0.00 (2 of 5) | no |
| `mean-all-mlp-message-dropout` | +0.00 (3 of 5) | +0.31 (5 of 5) | +0.42 (5 of 5) | +1.39 (5 of 5) | +0.02 (3 of 5) | +0.03 (3 of 5) | +0.10 (3 of 5) | +0.11 (4 of 5) | -0.30 (1 of 5) | no |
| `mean-all-shared-mlp-message-dropout` | -0.06 (3 of 5) | +0.05 (2 of 5) | +0.28 (5 of 5) | +0.79 (5 of 5) | -0.02 (3 of 5) | -0.07 (2 of 5) | +0.07 (3 of 5) | +0.01 (1 of 5) | -0.25 (1 of 5) | no |

**Every arm, at 3e-5 for 100 epochs.**

| arm | group, test | group, joint_val | one expert, test | agreement, test | one expert, stage-2 training images | one expert, stage-1 training images |
|---|---|---|---|---|---|---|
| `keep-training` | 56.23 | 54.86 | 50.73 | 52.85 | 80.08 | 94.98 |
| `self-registers` | 56.12 | 54.63 | 50.69 | 52.77 | 80.30 | 94.94 |
| `mean-registers-message-dropout` | 56.16 | 54.64 | 50.73 | 52.83 | 80.19 | 94.96 |
| `self-all` | 56.00 | 54.74 | 50.59 | 52.47 | 81.15 | 94.21 |
| `mean-all-message-dropout` | 56.20 | 54.80 | 50.84 | 53.03 | 80.88 | 94.70 |
| `self-registers-mlp` | 55.95 | 54.62 | 50.67 | 52.64 | 80.51 | 94.82 |
| `mean-registers-mlp-message-dropout` | 56.10 | 54.65 | 50.69 | 52.69 | 80.29 | 94.87 |
| `self-registers-shared-mlp` | 56.08 | 54.62 | 50.69 | 52.75 | 80.29 | 94.88 |
| `mean-registers-shared-mlp-message-dropout` | 56.16 | 54.74 | 50.68 | 52.74 | 80.18 | 94.93 |
| `self-all-mlp` | 55.78 | 54.67 | 50.31 | 51.81 | 82.40 | 92.92 |
| `mean-all-mlp-message-dropout` | 56.15 | 55.14 | 50.89 | 53.26 | 82.43 | 93.28 |
| `self-all-shared-mlp` | 55.88 | 54.68 | 50.54 | 52.26 | 81.37 | 93.80 |
| `mean-all-shared-mlp-message-dropout` | 56.11 | 54.96 | 50.84 | 53.12 | 81.39 | 93.93 |

**Each MLP arm that hears, at 3e-5 for 100 epochs.**

| arm that hears | arm − twin: group, test | group, joint_val | one expert, test | agreement, test | twin − the linear twin, test | arm − the linear arm that hears, test | twin − `keep-training`, test | arm − `keep-training`, test | hearing off − as trained, joint_val | goes on |
|---|---|---|---|---|---|---|---|---|---|---|
| `mean-registers-mlp-message-dropout` | +0.15 (5 of 5) | +0.03 (4 of 5) | +0.02 (4 of 5) | +0.05 (4 of 5) | -0.18 (0 of 5) | -0.06 (1 of 5) | -0.28 (0 of 5) | -0.13 (0 of 5) | +0.01 (1 of 5) | no |
| `mean-registers-shared-mlp-message-dropout` | +0.08 (4 of 5) | +0.12 (5 of 5) | -0.00 (3 of 5) | -0.01 (3 of 5) | -0.05 (1 of 5) | -0.00 (1 of 5) | -0.15 (0 of 5) | -0.07 (1 of 5) | -0.05 (2 of 5) | no |
| `mean-all-mlp-message-dropout` | +0.37 (5 of 5) | +0.46 (5 of 5) | +0.58 (5 of 5) | +1.45 (5 of 5) | -0.22 (1 of 5) | -0.05 (1 of 5) | -0.45 (0 of 5) | -0.08 (1 of 5) | -0.52 (0 of 5) | no |
| `mean-all-shared-mlp-message-dropout` | +0.23 (5 of 5) | +0.28 (5 of 5) | +0.30 (5 of 5) | +0.86 (5 of 5) | -0.12 (0 of 5) | -0.10 (1 of 5) | -0.35 (0 of 5) | -0.12 (0 of 5) | -0.39 (0 of 5) | no |

**What the tables say.**

1. **No arm goes on to ten trial seeds.** The largest arm − twin on test is
   +0.37; the rule asked for +0.5.
2. **Over the registers, an MLP does not make the experts use what they
   hear.** Switching hearing off moves the trained group by 0.05 points or
   less at both recipes, as with the linear map, although the MLP adds more:
   in the arms that hear, 20% to 30% of the size of the register rows at the
   long recipe, against 11% for the linear map. Arm − twin on test is −0.01 and +0.02 at the
   short recipe and +0.15 and +0.08 at the long one. At the long recipe the
   twin is below the linear twin (−0.18, above it on 0 of 5 trial seeds;
   −0.05) and the arm that hears is not above the linear arm that hears
   (−0.06 and −0.00).
3. **Over every position at the long recipe, the arm that hears is ahead of
   its twin, and it is the twin that ends lower.** Arm − twin on test is
   +0.37 with one MLP per expert and +0.23 with a shared one (5 of 5 each),
   and +0.46 and +0.28 on joint_val. The twin is 0.22 and 0.12 points below
   the linear twin and 0.45 and 0.35 below `keep-training` (0 of 5). The arm
   that hears is 0.05 and 0.10 below the linear arm that hears and 0.08 and
   0.12 below `keep-training`. With the linear map, on the same five trial
   seeds, the arm that hears is 0.20 above its twin (5 of 5). At the short
   recipe arm − twin is +0.00 and −0.06.
   Beside it: with the MLP on its own stream at the long recipe, one expert
   is right on 82.4% of the stage-2 training images and 92.9% of the stage-1
   training images; under `keep-training` it is 80.1% and 95.0%.
4. **Through an MLP each expert gains more from hearing, and the group is
   not higher for it.** Over every position one expert is 0.28 to 0.58
   points above its twin's with an MLP, against 0.14 and 0.25 with the
   linear map on the same five trial seeds, and the agreement rises by 0.79
   to 1.45 points against 0.53 and 0.56. At the long recipe hearing off
   costs 0.52 points with one MLP per expert (0 of 5) against 0.13 with the
   linear map; at the short recipe it costs no more than with the linear map
   (0.30 against 0.42). The group is at 56.15% on test at the long recipe,
   the linear arm that hears at 56.20%.
5. **One MLP per expert, or one shared.** Over every position the shared
   one is the smaller version in every column (at the long recipe arm − twin
   +0.23 against +0.37, hearing off −0.39 against −0.52, twin −
   `keep-training` −0.35 against −0.45). The two arms that hear end within
   0.1 points of each other at both recipes (56.15% and 56.11%; 57.16% and
   57.06%).
6. **No MLP arm ends above `keep-training` at the long recipe** (−0.07 to
   −0.13, above it on 0 or 1 of 5 trial seeds). At the short recipe the MLP
   arms are within 0.14 points of it.

**Against the expectation.** Within 0.3 points of the twin held in seven of
the eight comparisons; the eighth is the +0.37 of item 3.

*Hypothesis, not tested.* A part added on an expert's own stream lets the
expert fit the stage-2 training images further over the long recipe, at a
cost on test, and an expert that hears the others, with message dropout,
does not pay that cost. What prompts it is item 3, and the same in small
with the linear maps over every position (9.5, item 5: twin −
`keep-training` −0.14, arm − `keep-training` +0.01).

### 10.2 The two steps together

Every form of hearing that was run, at the last epoch. The first of each
pair of numbers is at 3e-4 for 10 epochs, the second at 3e-5 for 100. All
rows but the first use message dropout 0.3.

| rows exchanged | what is heard goes through | trial seeds | hearing off − as trained, joint_val | arm − twin, test | arm − `keep-training`, test |
|---|---|---|---|---|---|
| registers | one linear map, no message dropout | 10 | +0.03 / +0.04 | −0.02 / −0.02 | −0.07 / −0.07 |
| registers | one linear map | 10 | +0.01 / +0.04 | −0.05 / +0.02 | −0.10 / −0.03 |
| registers | a linear map per sender | 10 | +0.00 / +0.00 | −0.03 / +0.02 | −0.07 / −0.02 |
| registers | an MLP per expert | 5 | +0.02 / +0.01 | −0.01 / +0.15 | −0.10 / −0.13 |
| registers | one shared MLP | 5 | −0.00 / −0.05 | +0.02 / +0.08 | −0.14 / −0.07 |
| every position | one linear map | 10 | −0.31 / −0.17 | +0.01 / +0.15 | +0.09 / +0.01 |
| every position | a linear map per sender | 10 | −0.37 / −0.37 | +0.11 / +0.13 | +0.22 / +0.05 |
| every position | an MLP per expert | 5 | −0.30 / −0.52 | +0.00 / +0.37 | +0.11 / −0.08 |
| every position | one shared MLP | 5 | −0.25 / −0.39 | −0.06 / +0.23 | +0.01 / −0.12 |

- **Registers only, between experts pre-trained apart: what is heard is not
  used in any of the five forms.** The trained group answers the same with
  hearing switched off, and no form ends above `keep-training` (0.02 to 0.14
  points below). The three linear forms end within 0.05 points of their
  twins on ten trial seeds; the two MLP forms, on five, lead their twins by
  0.15 and 0.08 points at the long recipe, where the twin ends below
  `keep-training`.
- **Every position: used, and the group barely moves.** Each expert gains
  0.16 to 0.58 points over its twin's and the experts agree on 0.55 to 1.45
  points more of the test images; the group is between 0.12 points below and
  0.22 above `keep-training`.
- **An MLP in place of the linear map** raises what each expert gains from
  hearing (and, at the long recipe only, how much the trained group loses
  with hearing switched off) and does not raise the group.
- **The 6.7 points of stage 2** come with training on, on images the experts
  had not seen, whatever the arm.

**Open, for the user.**

1. Whether the registers line goes on. The pre-trained experts barely read
   their registers (9.3), and a second stage with hearing does not change
   that in any form tried. Giving the registers something the experts must
   read is a new design, not a setting of this one.
2. Whether the map per sender over every position gets new trial seeds. It
   is above its twin on test on 9 and 10 of 10 trial seeds, by 0.11 and 0.13
   points, and did not pass the rule (joint_val: 7 of 10 at both recipes).
3. Claude's choices of sections 8 and 10.
