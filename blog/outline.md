# Blog outline

Audience: researchers working on LLMs who know latent communication (CIPHER,
Communicating Activations), frozen-model composition (CALM) and routing, but
know nothing about this project.

## Terms

| term | meaning |
|---|---|
| latent channel | the trained part: reads each frozen member's activations at one layer, mixes across members, and adds the result into each member's residual stream at another layer |
| read / write layer | where the channel reads, and where it adds into the residual stream |
| mixer | what each member's decoder receives: its own message, the average of all messages, or an attention-weighted mix |
| output-level ensembling | combining members' answers: probability averaging (bagging), MoE / soft gating, stacking |
| latent-level ensembling | frozen members with a latent channel, answers averaged at the end |
| oracle | share of inputs on which at least one member is right; output-level methods can't go meaningfully above it |
| pooled model | one network trained on all the members' data, then on the channel's data |

## 1. Title and summary

Three or four sentences. Letting frozen models exchange information through
their residual streams beats combining their outputs, at matched trained
parameters, on four testbeds, and on one testbed goes past the oracle that
limits output-level methods. Close with the open questions.

## 2. Motivation

There are thousands of pretrained models, and the usual ways to combine them
act on outputs: routing, MoE gating, averaging, Mixture-of-Agents and debate.
These can only choose among answers the members already give, so they are
bounded by the oracle. Latent communication between LLMs (CIPHER,
Communicating Activations) and frozen-model composition (CALM, Dead Weights
Live Signals) suggest members can use each other's activations. MARL
communication (DIAL, CommNet, TarMAC) supplies the attention-over-agents
mechanism.

Why vision: a cheap, controlled testbed where thousands of paired runs are
possible and we know exactly what each member was trained on. The CIFAR-100
members were built with a uniform residual stream so the channel reads and
writes the way it would in a transformer.

## 3. Method

One diagram: read layer → encoder → mixer → decoder → write layer, for three
members, answers averaged.

- Members are frozen. Only the channel trains, on data no member saw.
- The decoder's last layer starts at zero, so training starts exactly at
  bagging.
- Forward (write after read) or backward (write before read, the layers in
  between run again).
- The mixer is a design choice. State plainly that the latent channel
  includes the case where each member receives only its own message.

## 4. Result 1: latent-level vs output-level ensembling

Test accuracy, %. Members frozen, 3 per group. Ranges are over mixers and
directions.

| testbed | seeds | bagging | best single member | MoE / gate | latent channel | oracle | pooled model |
|---|---|---|---|---|---|---|---|
| Fashion-MNIST, class-skewed CNNs | 15 | 88.2 | 84.3 (mean) | 89.8 | 90.4–90.8 | 95.2 | not run |
| Digits → MNIST-M, channel trains on MNIST-M (8,700) | 5 | 40.1 | 43.3 | 53.7 | 75.8–80.6 | 63.2 | TODO from v2: 89.6 (ensemble-sized) |
| Digits → MNIST-M, channel trains on source digits only (8,700) | 5 | 40.1 | 43.3 | 48.8 | 52.1–55.0 | 63.2 | TODO from v2: 55.5 |
| PACS, held-out domain, size 64 | 5 | 25.4 | TODO | 26.6–27.3 | 28.3–28.8 | TODO | not different from channel |
| CIFAR-100 ResNet, frozen | 5 | TODO | TODO | TODO | TODO | TODO | TODO |
| CIFAR-100 ViT, frozen | 5 | TODO | TODO | TODO | TODO | TODO | TODO |

Notes for the text:

- Digits numbers are from the first digit study (`docs/studies/digits-five.md`);
  the pooled column is from the second (`digits-five-v2.md`) with different
  members, so either rerun the table from v2 alone or mark the mix.
- PACS gate and channel values are bagging plus the gains reported in
  `docs/studies/pacs.md` (gate +1.2 to +2.0, channel +2.9 to +3.4); recompute
  the absolute values from the analysis script.
- CIFAR frozen, from the 11-30 notes only: the channel beat bagging by 1.0 to
  2.6 points on the ViT and up to 1.2 on the ResNet. Full numbers needed.

Matched trained parameters:

| testbed | gate | channel | difference |
|---|---|---|---|
| Fashion-MNIST | 55.7k weights: 89.88 | 55.6k weights (forward): 90.43 | +0.55 |
| Digits v2 | 6 gates, 25k–394k weights; the largest is never the best | 38k–152k weights | best channel above best gate by 5.1 to 28.7, 5/5 seeds |
| PACS | width 8 | taper 4, within 1% of the gate's weights | +2.3 to +3.1 |

Points to make:

- On MNIST-M the channel reaches 80% against an oracle of 63%. Inputs no
  member got right fell from 36.8% to about 12%. No output-level method can
  do this.
- Trained only on MNIST, SVHN and USPS images, the channel still gains 12 to
  15 points over bagging on MNIST-M, and 3.4 to 5.9 over the gate trained on
  the same images.

## 5. Result 2: the channel creates diversity

Fashion-MNIST, 15 seeds, channel where each member receives its own message,
forward.

| starting group | ensemble before | ensemble after | at least one member right, before → after |
|---|---|---|---|
| three copies of one model | 82.7 | 89.4 | 82.7 → 95.0 |
| three untrained random networks (150 epochs) | 9.7 | 87.0 | 25.8 → 95.1 |
| three members trained to disagree (negative correlation, λ = 4) | 89.5 | 90.3 | members alone 38.7% → 88.3% |
| three independently trained members | 88.2 | 90.4 | 95.2 → 95.4 |

Points to make:

- Copies plus a channel (89.4) beat bagging three independently trained
  members (88.2). Output-level methods leave members unchanged, so copies
  stay useless to them.
- Every starting group ends within about 3 points of the others: the final
  ensemble depends little on how the group was built.

## 6. Result 3: design choices

- **Mixer.** Hearing only itself matches hearing the others in most settings
  (Fashion-MNIST: all mixers within 90.1–90.4). Hearing others helps when
  members are unequal:
  - an untrained member among two trained ones gains 6 (forward) and 19
    (backward) points of its own accuracy; ensemble +0.41 (14/15 seeds);
  - on MNIST-M the weakest member (USPS) is 10 points more accurate hearing
    the others;
  - CIFAR-100 ViT trained from scratch with message or expert dropout:
    +0.6 to +1.1 over hearing only itself, and about +1.2 over a deep
    ensemble. Unconfirmed, 5 seeds.
- **Attention over members collapses** to one fixed sender within a few
  steps. QK-norm prevents the collapse, without changing accuracy.
- **Width.** Narrowing the channel costs accuracy for every mixer (digits:
  7 to 10 points at a quarter of the weights).
- **Loss.** Training on each member's own loss beats training on the
  averaged answer (+0.7 to +2.7 on digits). Under the averaged loss a member
  that is wrong while the others are right gets almost no gradient.
- **Direction.** Forward vs backward changes little.

## 7. Limitations

- Most studies have 5 seeds.
- On digits, a pooled model trained on all the data beats the channel, even
  at one member's size. It trains all its weights on all the data at once.
- Small models and datasets; no pretrained models.
- The ViT dropout result is preliminary.

## 8. Open questions

- **Which tasks need communication?** Members specialized by domain (digits,
  PACS) gave a routing problem: per input, one member knows it. Members
  specialized by sub-task on the same input (for example a two-digit sum,
  one member per digit) would need communication. Not run.
- **How do you translate between members whose activation spaces differ?**
  Least-squares fitted stitches helped in grafting (up to +3.8 over the
  bypass), but not in the frozen CIFAR ensembles.
- **How does this scale to combining many pretrained models?**

## Missing before drafting

1. The teammate's CIFAR-100 reports: frozen ResNet/ViT (and whether bagging,
   MoE and oracle were logged), trained from scratch with dropout, grafting.
2. Oracle and best-single-member numbers for PACS.
3. One consistent digits table (all columns from the second study).
4. Figure scripts: results-1 bar chart across testbeds, the diversity table
   as a plot, the ViT dropout comparison.
5. The professor's answer on how much space the mixer comparison gets.
6. Venue and authorship.
