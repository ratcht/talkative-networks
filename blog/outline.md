# Blog outline

Audience: researchers working on LLMs who know latent communication (CIPHER,
Communicating Activations), frozen-model composition (CALM) and routing, but
know nothing about this project.

Amended 2026-12-21 to the narrative below.

- Sections 1, 3, 5, 6 and 7 are rewritten or new.
- The old "Result 2: the channel creates diversity" is now inside section 5.
- The old "Result 3: design choices" is now section 8.
- "Member" is now "expert" throughout, as in the draft's Method.
- Every number added in this pass was read on 2026-12-21 from the study page or
  report named beside it.
- `experiments-fact-sheet.md` has the experimental detail behind every
  Fashion-MNIST and CIFAR-100 result here: setup, numbers, status and what the
  text may claim. Read it before changing a claim.

## Narrative

The post is the account of a control: a win, the control that explains it, and
a search for where the exchange itself matters.

1. **The channel beats output-level ensembling** (section 4). A channel trained
   into frozen experts beats bagging on all four testbeds, beats a gate at
   matched trained weights on the three where one was run, and on MNIST-M goes
   past the oracle.
2. **A channel in which no expert hears another does as well** (section 5).
   With frozen experts, the `self` mixer matches or beats the mixers that
   communicate, on all four testbeds. The gain of beat 1 comes from the trained
   part added to each expert, not from the exchange.
3. **Why the group does not gain** (section 6). Hearing the others raises each
   expert's own accuracy, but the experts come to agree more often and their
   averaged answer barely moves. For experts trained together from scratch,
   plain hearing loses to `self`.
4. **Where hearing the others does raise the group** (section 7). Experts
   given different parts of the image, and ViTs trained together with message
   dropout. Two more wait on a review: experts that never saw each other's
   classes, and three untrained experts. None is the setting that motivated
   the work: experts trained separately, frozen, each given the whole input,
   in a group that no simpler method serves better.

Beat 3 was added to the first proposal, which went from beat 2 straight to
beat 4. The proposal's wording for beat 4 was "not in a practical setting".
That fits the divided image and does not fit message dropout, which uses whole
images and beats a deep ensemble, so the wording here is "not the setting that
motivated the work".

## Terms

| term | meaning |
|---|---|
| latent channel | the trained part: reads each frozen expert's activations at one layer, mixes across experts, and adds the result into each expert's residual stream at another layer |
| read / write layer | where the channel reads, and where it adds into the residual stream |
| mixer | what each expert's decoder receives: its own message (`self`), the average of all messages (`mean`), or an attention-weighted mix (`attention`) |
| the `self` control | the channel with the `self` mixer. Nothing passes between experts, and every encoder and decoder is still there and trained, so a gain it shows cannot come from the exchange |
| hear | an expert hears the others when its decoder receives a mix that includes their messages |
| output-level ensembling | combining experts' answers: probability averaging (bagging), MoE / soft gating, stacking |
| latent-level ensembling | frozen experts with a latent channel, answers averaged at the end |
| oracle | share of inputs on which at least one expert is right; output-level methods can't go meaningfully above it |
| pooled model | one network trained on all the experts' data, then on the channel's data |
| trained together | the experts start from random weights and are trained with the channel, each on its own loss (CIFAR-100 only) |
| message dropout | in training, each other expert's message is left out of what an expert hears, with probability 0.3 per image |
| deep ensemble | three experts trained separately from random weights, answers averaged; the reference for experts trained together |

## 1. Title and summary

Four or five sentences, one per beat:

- A small channel trained into frozen models beats combining their outputs, at
  matched trained parameters, and on one testbed goes past the oracle that
  limits output-level methods.
- A control in which each model receives only its own message does as well, on
  all four testbeds. With frozen models the gain comes from the trained part
  added to each model, not from the exchange.
- Hearing the others raises each model's own accuracy far more than the
  group's.
- Hearing the others raised the group in two settings: models given different
  parts of the input, and ViTs trained together with message dropout (60.1%
  against 58.9% for the control and 58.8% for a deep ensemble, 10 of 10 seeds).
- Close with the open questions.

Title. The current one, "Latent channels: ensembling frozen models through
their activations", promises no exchange, so it stays true under this
narrative. Options that carry the finding, for the authors to choose from:

- "Latent channels between frozen models: the gain is not the communication"
- "Do the models in an ensemble gain from hearing each other?"

## 2. Motivation

This section is being rebuilt as the segment
`segments/communication-as-an-ensembling-paradigm.md`, which replaces the text
below once its flow is settled.

There are thousands of pretrained models, and the usual ways to combine them
act on outputs: routing, MoE gating, averaging, Mixture-of-Agents and debate.
These can only choose among answers the experts already give, so they are
bounded by the oracle. Latent communication between LLMs (CIPHER,
Communicating Activations) and frozen-model composition (CALM, Dead Weights
Live Signals) suggest experts can use each other's activations. MARL
communication (DIAL, CommNet, TarMAC) supplies the attention-over-agents
mechanism.

Why vision: a cheap, controlled testbed where thousands of paired runs are
possible and we know exactly what each expert was trained on. The CIFAR-100
experts were built with a uniform residual stream so the channel reads and
writes the way it would in a transformer.

For the narrative, the motivation should end on the question that the control
answers: when such a channel helps, is it the exchange, or the trained weights
added to each expert?

## 3. Method

One diagram: read layer → encoder → mixer → decoder → write layer, for three
experts, answers averaged.

- Experts are frozen. Only the channel trains, on data no expert saw.
- The decoder's last layer starts at zero, so training starts exactly at
  bagging.
- Forward (write after read) or backward (write before read, the layers in
  between run again).
- Three mixers: `self`, `mean`, `attention`. Introduce `self` here as the
  control for the exchange, since sections 5 to 7 are all read against it. It
  keeps the whole channel: each expert still has an encoder and a decoder, and
  both are trained. Only the exchange between experts is removed.
- Two variants used only on CIFAR-100, each needing a sentence:
  - **Trained together.** The experts are not frozen: they start from random
    weights and are trained with the channel, each on its own loss. The
    reference is a deep ensemble. Message dropout is defined here.
  - **Different inputs.** Each expert is given its own part of the image.

## 4. Result 1: latent-level vs output-level ensembling

Test accuracy, %. Experts frozen, 3 per group. Ranges are over mixers and
directions.

| testbed | seeds | bagging | best single expert | MoE / gate | latent channel | oracle | pooled model |
|---|---|---|---|---|---|---|---|
| Fashion-MNIST, class-skewed CNNs | 15 | 88.2 | 84.3 (mean) | 89.8 | 90.4–90.8 | 95.2 | not run |
| Digits → MNIST-M, channel trains on MNIST-M (8,700) | 5 | 40.1 | 43.3 | 53.7 | 75.8–80.6 | 63.2 | TODO from v2: 89.6 (ensemble-sized) |
| Digits → MNIST-M, channel trains on source digits only (8,700) | 5 | 40.1 | 43.3 | 48.8 | 52.1–55.0 | 63.2 | TODO from v2: 55.5 |
| PACS, held-out domain, size 64 | 5 | 25.4 | TODO | 26.6–27.3 | 28.3–28.8 | TODO | not different from channel |
| CIFAR-100 ResNet, class-skewed, frozen | 5 | 62.7 | 52.9 (mean) | not run | bagging +0.06 to +1.16 (`self`) | at most 74.7 | not run |
| CIFAR-100 ViT, class-skewed, frozen | 5 | 47.5 | 41.5 (mean) | not run | bagging +1.0 to +2.6 (`self`) | at most 59.0 | not run |

Notes for the text:

- Digits numbers are from the first digit study (`docs/studies/digits-five.md`);
  the pooled column is from the second (`digits-five-v2.md`) with different
  experts, so either rerun the table from v2 alone or mark the mix.
- PACS gate and channel values are bagging plus the gains reported in
  `docs/studies/pacs.md` (gate +1.2 to +2.0, channel +2.9 to +3.4); recompute
  the absolute values from the analysis script.
- CIFAR-100 frozen rows are from
  `docs/reports/v4-communicative-e0-e5/claude-opus-5-5/report.tex`.
  - The channel column is the `self` channel. Its range is over read and write
    layers and over kinds of write.
  - Every design that communicates is within −0.53 to +0.20 of `self`
    (section 5).
  - The oracle was not logged. "At most" is bagging plus the share of images
    where an expert is right and the average is wrong (12.0 and 11.5).
  - In this setting the channel first maps each expert's stream into the
    receiver's with a fitted linear map.

Matched trained parameters:

| testbed | gate | channel | difference |
|---|---|---|---|
| Fashion-MNIST | 55.7k weights: 89.88 | 55.6k weights (forward): 90.43 | +0.55 |
| Digits v2 | 6 gates, 25k–394k weights; the largest is never the best | 38k–152k weights | best channel above best gate by 5.1 to 28.7, 5/5 seeds |
| PACS | width 8 | taper 4, within 1% of the gate's weights | +2.3 to +3.1 |

Points to make:

- On MNIST-M the channel reaches 80% against an oracle of 63%. Inputs no
  expert got right fell from 36.8% to about 12%. No output-level method can
  do this.
- Trained only on MNIST, SVHN and USPS images, the channel still gains 12 to
  15 points over bagging on MNIST-M, and 3.4 to 5.9 over the gate trained on
  the same images.
- Do not write "beats the gate in every setting" yet. One Fashion-MNIST
  setting has the gate ahead by 26 points (section 9), and it has not been
  reviewed.

## 5. Result 2: a channel in which no expert hears another does as well

The turn of the post. Test accuracy, %, or the gain over bagging where marked
with a sign. Experts frozen.

| testbed | seeds | bagging | `self` | `mean` | attention | source |
|---|---|---|---|---|---|---|
| Fashion-MNIST, forward | 15 | 88.22 | 90.44 | 90.44 | 90.40 | channel-ladder report |
| Fashion-MNIST, backward | 15 | 88.22 | 90.66 | 90.80 | 90.60 | channel-ladder report |
| MNIST-M, channel trains on MNIST-M, individual loss, backward | 5 | 40.08 | 80.63 | 79.97 | 79.40 | `docs/studies/digits-five.md` |
| MNIST-M, channel trains on source digits, individual loss, backward | 5 | 40.08 | 54.61 | 54.96 | 54.71 | `docs/studies/digits-five.md` |
| PACS, size 64, four targets, all images | 5 | 25.4 | +3.10 | +3.38 | +2.91 | `docs/studies/pacs.md` |
| CIFAR-100 ViT | 5 | 47.5 | +1.0 to +2.6 | within −0.53 to +0.20 of `self` | within −0.53 to +0.20 of `self` | E0–E5 report |
| CIFAR-100 ResNet | 5 | 62.7 | +0.06 to +1.16 | within −0.53 to +0.20 of `self` | within −0.53 to +0.20 of `self` | E0–E5 report |

Notes for the text:

- Attention on digits and PACS is the QK-normed one (`rmsnorm_attention`).
- The digits rows are one cell of eight. Pooled over direction, loss and the
  three mixers that communicate, hearing minus `self` is −1.02 ± 0.24 when the
  channel trains on MNIST-M and −0.13 ± 0.18 when it trains on source digits.
  Of 24 cells, 9 are below `self` beyond the 95% bound and none is above.
- Digits v2: 1 of 96 cells is above `self` beyond the 95% bound and 6 are
  below.
- PACS: `rmsnorm_attention` minus `self` is −0.13 ± 0.18 at size 64 and
  +0.05 ± 0.17 at size 128; `mean` minus `self` is +0.13 ± 0.28 and
  +0.16 ± 0.07. The page reads the counts as what equality predicts.
- CIFAR-100: −0.53 to +0.20 is over 34 comparisons in both families. ViT
  mixers that let a position hear other positions end 0.35 to 0.53 below
  `self`.
- The channel-ladder report is `docs/studies/channel-ladder-report.md`.

Points to make:

- The 80.6% on MNIST-M, past the 63% oracle, is the `self` channel. Nothing
  passed between experts to reach it.
- So the gain of section 4 is an effect of training an encoder and decoder
  into each expert on data no expert saw. The PACS page says this in its own
  words: "not of one expert hearing another".
- Attention is not what makes the channel work. It locks on to one sender, the
  QK norm stops that, and accuracy does not change (section 8).

What the trained part does without any exchange. Fashion-MNIST, 15 seeds,
`self` channel, forward. This table was the old "Result 2: the channel creates
diversity"; it is the `self` channel throughout, so it belongs here.

| starting group | ensemble before | ensemble after | at least one expert right, before → after |
|---|---|---|---|
| three copies of one model | 82.7 | 89.4 | 82.7 → 95.0 |
| three untrained random networks (150 epochs) | 9.7 | 87.0 | 25.8 → 95.1 |
| three experts trained to disagree (negative correlation, λ = 4) | 89.5 | 90.3 | experts alone 38.7% → 88.3% |
| three independently trained experts | 88.2 | 90.4 | 95.2 → 95.4 |

- Copies plus a `self` channel (89.4) beat bagging three independently trained
  experts (88.2). Output-level methods leave experts unchanged, so copies
  stay useless to them.
- Every starting group ends within about 3 points of the others: the final
  ensemble depends little on how the group was built.
- Hearing the others never helped the copies.

## 6. Result 3: why the group does not gain

Hearing does carry something: it raises each expert's own accuracy. The
group's averaged answer does not follow.

| setting | seeds | each expert, hearing minus `self` | group, hearing minus `self` | source |
|---|---|---|---|---|
| Fashion-MNIST, frozen, `mean`, forward | 15 | +0.71 (88.20 → 88.91) | 0.00 (90.44 → 90.44) | channel-ladder report |
| MNIST-M, channel trains on MNIST-M, `mean` | 5 | +2.8 to +4.0 | +0.08 ± 0.38 (joint loss), −0.98 ± 0.25 (individual loss) | `docs/studies/digits-five.md` |
| Fashion-MNIST, one untrained expert among two trained | 15 | +6 (forward), +19 (backward), the untrained expert | +0.2 to +0.4 | degenerate-cases report |
| CIFAR-100, frozen, one expert's copy of the image shows nothing | 5 | +19.1 to +22.8, that expert | 0.0 to +2.6 | experts-with-different-inputs report |
| CIFAR-100, trained together, every hearing arm | 3 to 10 | +0.5 to +4.9 | −1.6 to +1.2 (ViT), −3.3 to −0.1 (ResNet) | message-dropout-design report |

What moves instead, in the same runs:

- **The experts agree more often.** Fashion-MNIST, forward: agreement between
  experts 88.0% with `self`, 90.3% with `mean`. What averaging adds to the mean
  expert falls from 2.24 points to 1.53.
- **The images an expert gains are ones the group already had.** MNIST-M,
  `mean`: about 8 points of images move from "some experts right, average
  right" to "all experts right". The group answered those correctly before.
- **Trained together from scratch, plain hearing loses to `self`** (CIFAR-100,
  5 seeds):
  - `mean` minus `self` is −3.0 and −2.3 on the ResNet (full and small size,
    every seed) and −0.5 and −0.6 on the ViT.
  - Each expert is more accurate alone: +1.1 (ResNet), +2.8 (ViT).
  - Averaging the three adds +0.7 where it added +4.8 (ResNet).
  - With hearing switched off, or one expert removed, the ResNet group falls
    to 3% and 26%.

Hypothesis, to be labelled as one in the text: what an expert learns from the
others is mostly what the others already answer correctly, so the average
already had it. The numbers above stand without it.

Sources: the degenerate-cases report is `docs/studies/degenerate-cases-report.md`;
the others are
`docs/reports/{experts-with-different-inputs,message-dropout-design}/claude-fable-5-2/report.tex`
and `docs/reports/v4-end-to-end/claude-opus-5-5/report.tex`.

## 7. Result 4: where hearing the others does raise the group

CIFAR-100 in 7.1 and 7.2, Fashion-MNIST in 7.3. Differences are in points,
against `self` unless named.

### 7.1 Experts given different parts of the image

- **Frozen experts, each with its own crop** (5 seeds): attention adds 6.2 to
  the ViT group and 2.3 to the ResNet group.
- **The control: the same crop for all three.** Attention adds −0.25 and +0.25.
  The gain needs the experts to hold different parts.
- **The image's patches dealt among three ViTs trained together** (5 seeds):
  attention adds 1.35, on 5 of 5 seeds. The rule written before the runs asked
  for 2 points.
  - At a patch an expert lacks, 0.94 of the attention weight at the first
    exchange is on the expert that holds it.
  - With message dropout the split group reaches 56.3%, 1.17 above the same
    arm without it, on 3 of 3 seeds: a first look, not a finding.
- **Every such group is below the same experts given whole images:** the best
  split group by 3.0, the frozen attention groups by 3.2 to 26.5.
- **Caveat.** A split group whose experts all hold the same third gains about
  as much from hearing (+0.99), so why hearing helps there is undecided.

Sources: `docs/reports/{experts-with-different-inputs,split-image-overnight}/claude-fable-5-2/report.tex`.

### 7.2 ViTs trained together with message dropout

Whole images. Three ViTs hear `mean` at two points, with message dropout 0.3.
Test accuracy, %, on 10 seeds that did not choose the design.

| size | weights, group | `self` | hearing `mean` with message dropout | deep ensemble | minus `self` | minus deep ensemble |
|---|---|---|---|---|---|---|
| full | 4.09M | 58.9 | 60.1 | 58.8 | +1.13 (10/10) | +1.25 (10/10) |
| small | 1.42M | 57.9 | 59.2 | 58.0 | +1.23 (10/10) | +1.19 (10/10) |

- **What the same weights buy.** One full-size expert alone (1.36M weights)
  reaches 52.7%. One wide expert with 3.75M weights reaches 55.0% (5 seeds).
- **The gain is in the hearing.** With hearing switched off at evaluation the
  full-size group falls from 59.7% to 58.1% on validation, below `self` (58.8%)
  on 8 of 10 seeds.
- **Caveats to print with it.**
  - One family. On the ResNet no hearing arm is ahead of `self`: five of six
    are 0.77 to 3.32 below it and the sixth is within 0.06.
  - About a point, with experts that reach about 53% alone.
  - The experts are trained together from scratch. Experts pre-trained apart
    and then trained on together gain about a tenth of a point from hearing
    (section 9).
  - The gain depends on which epochs are read (+0.33, +1.13, +1.46). These
    three numbers are in one author's notes only and must be re-derived from
    the runs before they are printed.

Source: `docs/reports/message-dropout-design/claude-fable-5-2/report.tex`.

### 7.3 Frozen experts given whole inputs: two cases, one not reviewed

Fashion-MNIST, 15 seeds.

- **Experts that never saw each other's classes** (the 10 classes split 4/3/3,
  no overlap). Not reviewed yet.
  - Forward `mean` is 8.8 ± 4.4 above `self` (12 of 15 seeds). It is all or
    nothing by seed: 10 seeds gain 3 to 29 points and 5 gain nothing.
  - A gate does far better: 88.8%, against 62.7% for the best channel arm and
    52.6% for bagging.
- **Experts that agree on a third to a half of images.** Not reviewed yet.
  Backward `mean` is 0.91 ± 0.12 and 0.46 ± 0.15 above `self` (15 of 15 seeds
  each), and 0.37 and 0.27 above the best arm that does not hear.
- **Three untrained experts.** After 150 epochs attention is 0.88 ± 0.16 above
  `self` forward (15 of 15 seeds). The group reaches 87.9%, below the 90.4% of
  trained experts.

Sources: `docs/reports/oversampling-diversity/review-guide.md`;
`docs/studies/degenerate-cases-report.md`.

### 7.4 What these settings share, and what they do not

- In each, hearing beats the control that removes only the exchange.
- None is the setting of sections 4 and 5.
  - In 7.1 the inputs are divided by hand and the group ends below whole-image
    experts.
  - In 7.2 the experts are trained together, not combined after the fact.
  - In 7.3 a gate, or simply using trained experts, does better.

## 8. Design choices

- **Mixer.** Sections 5 to 7.
- **Attention over experts collapses** to one fixed sender within a few
  steps. QK-norm prevents the collapse, without changing accuracy. Forward,
  attention is about 0.1 below `self` on Fashion-MNIST, and attention is never
  clearly above `mean`.
- **Width.** Narrowing the channel costs accuracy for every mixer (digits:
  7 to 10 points at a quarter of the weights).
- **Loss.** Training on each expert's own loss beats training on the
  averaged answer (+0.7 to +2.7 on digits). Under the averaged loss an expert
  that is wrong while the others are right gets almost no gradient.
- **Direction.** Forward vs backward changes little.

## 9. Limitations

- Most studies have 5 seeds.
- On digits, a pooled model trained on all the data beats the channel, even
  at one expert's size. It trains all its weights on all the data at once.
- Small models and datasets; no pretrained models.
- The message dropout result is confirmed on 10 new seeds at two sizes, but on
  one family and one data set, and it is about a point.
- **A gate wins when the experts never saw each other's classes.**
  Fashion-MNIST: the gate reaches 88.8% against 62.7% for the best channel arm
  (bagging 52.6). Not reviewed yet, and whether the gate there has the
  channel's number of trained weights is not checked
  (`cache/oversampling_diversity/review-guide.md`).
- **Experts pre-trained apart and then trained on together gain about a tenth
  of a point from hearing.** Exchanging only register tokens, the group answers
  the same with hearing switched off (within 0.05). Exchanging every position,
  each expert gains 0.16 to 0.58 and the group is within −0.12 to +0.22 of the
  same experts trained on with nothing added. Training on together is itself
  the large effect: 50.3% to 57.0% with nobody hearing
  (`docs/reports/post-training-registers/claude-fable-5-2/report.tex`).
- The `self` channel is a small trained part inside each frozen expert. It has
  not been compared with a standard adapter of the same size (?).

## 10. Open questions

- **Which tasks need communication?** Experts specialized by domain (digits,
  PACS) gave a routing problem: per input, one expert knows it. Dividing the
  input by hand (section 7.1) made hearing matter, at a cost in accuracy.
  Experts specialized by sub-task on the same input (for example a two-digit
  sum, one expert per digit) would divide it without that cost. Not run.
- **Does the message dropout gain carry over** to stronger experts, to the
  ResNet, and to experts that were pre-trained apart?
- **Is there a setting with frozen, separately trained experts, each given the
  whole input, where hearing raises the group and nothing simpler does
  better?** Section 7.3 has the candidates. Where hearing gains most, a gate
  gains far more; where the gate does not, the gain is under half a point over
  the best arm that does not hear.
- **How do you translate between experts whose activation spaces differ?**
  - One expert's stream given to another unchanged leaves it at chance.
  - Least-squares fitted stitches helped in grafting: the graft beats its
    bypass by 0.26 to 1.34 at most positions and by 3.8 in one setting (3
    seeds).
  - They did not help in the frozen CIFAR ensembles.
- **How does this scale to combining many pretrained models?**

## Missing before drafting

1. The reports behind the Fashion-MNIST and CIFAR-100 numbers are now under
   `docs/reports/` and `docs/studies/`, and `experiments-fact-sheet.md` maps
   them to this outline. The raw runs are not in git, so numbers can be checked
   against the reports' tables but not recomputed.
2. Oracle and best-single-expert numbers for PACS.
3. One consistent digits table (all columns from the second study).
4. Figure scripts:
   - results-1 bar chart across testbeds;
   - `self` against the mixers that communicate, across testbeds (section 5);
   - each expert against the group (section 6);
   - the message dropout confirmation, seed by seed (the report has one:
     `figures/confirm.pdf`);
   - the diversity table as a plot.
5. Agreement on the narrative. The earlier open item was how much space the
   mixer comparison gets; in this narrative it is the spine. Both authors and
   the professor need to agree to that before prose is written.
6. Venue and authorship.
7. A review of the Fashion-MNIST study in which the gate wins (section 9),
   before either the claim or the limitation is printed.
8. The message dropout gain re-derived at each choice of epochs (section 7.2).
9. A decision on whether experts with different inputs are in scope. This
   narrative assumes they are.
10. The title (section 1).
