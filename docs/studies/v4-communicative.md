# v4 communicative ensemble, forward only

The study asks whether frozen v4 experts gain from hearing each other's
residual streams, and which encoder, mixer and decoder let them. It uses the
[translating ensemble](../testbed/translation.md) and runs on the lab PC, in
the MLflow experiment `v4-communicative`, tagged `study=v4-communicative`.
Study code is in `studies/v4_communicative/`.

It is separate from [model grafting](model-grafting.md), whose gains were too
small to pursue. It starts over from the old encoder and decoder (the linear
taper parts), following what the literature does. The full proposal, with
sources, is in `cache/v4_comm_ensemble/proposal.md`.

## 1. Settings

The user's choices (2026-11-28): forward exchanges only; the ViT
$12\times96$ and the ResNet $12\times64$ as a baseline; the encoder and decoder
first. The user approved the proposal ("Run them on the lab pc") without
choosing among its open decisions, so the study runs on the proposal's
recommendations:
- points for E1 to E4 chosen from E0 by the rule in §2;
- no exchange that reads and writes at one point until the user decides on
  it, since v3 decided a forward exchange reads strictly before it writes;
- groups: class skew $\alpha = 1$, the testbed default, and in E1 also
  $\alpha = 0.1$, where the experts differ more;
- joint training at the testbed's defaults: 10 epochs, Adam $10^{-3}$,
  batch 128, no augmentation;
- trial seeds 0 to 4 for screens, 15 to confirm;
- the fits on the joint split, the channel's own training images.

Each run is boiled down by the testbed's rule: the median test accuracy over
the 5 epochs around its best joint_val epoch. Every choice of a point, fit or
design for a later experiment is made on joint_val only.

## 2. E0: how well does one expert's stream translate into another's?

Measurement only; nothing trains (`translation_map.py`; read with
`read_e0.py`). For every ordered pair of experts $(j, i)$, $j = i$ included,
and every pair of points $a \le d$ among embed, block2, 4, 6, 8, 10 and 12,
fit $T_{j\to i}$ on the joint split, by least squares and by rotation. Then
on joint_val, measure how much of $i$'s stream at $d$ it explains ($R^2$), and
the **hand-over accuracy**: $i$'s accuracy with its stream at $d$ replaced by
the translation. For $j = i$ at $a < d$, one affine map stands in for $i$'s own
blocks from $a$ to $d$. So a pair's distance from that baseline at the same
$(a, d)$ is the cost of translating. The gap is that difference with its
sign, others minus own, so it is negative when translating costs accuracy. Groups: $\alpha = 1$ and
seed only, trial seeds 0 to 2, both families.

**Rule for E1's points and fit**, fixed before E0's results were read. Over the
$\alpha = 1$ groups:
1. The candidates are $(a, \text{the next point after } a)$ for $a$ in block2,
   4, 6 and 8. Embed is left out because there a sender's stream is a linear
   function of the image patch, which every receiver already has, so `mean`
   would equal `self` by construction. Write points stop at block10, so the
   receiver keeps blocks to use what it hears.
2. Each candidate takes the fit with the higher mean hand-over accuracy over
   pairs $j \ne i$.
3. The pick is the latest $a$ whose gap is at least $-2$ points. If no
   candidate is, the pick is the candidate that costs least, the gap nearest 0.
   (Written "smallest gap" when the rule was fixed, meaning the smallest cost.)

## 3. E1: does the channel need a translation, and can training find one?

Nine arms, both families, $\alpha = 1$ and $\alpha = 0.1$, trial seeds 0
to 4: 180 runs. The decoder is `pointwise_linear`.

| arm | translations | mixer |
|---|---|---|
| random-mean, random-attention, random-self | random, trained | `mean`, `expert_attention`, `self` |
| fitted-mean, fitted-attention, fitted-self | E0's fit, trained | as above |
| frozen-mean, frozen-attention, frozen-self | E0's fit, frozen | as above |

Each comparison removes one alternative, trial seed by trial seed:
- **design − its `self` twin** (same start): whether hearing others beats any
  add-on trained on 20k new images;
- **fitted − random**: whether the task loss alone can learn the translation;
- **frozen − fitted**: whether training pulls the fit off the receiver's basis
  (`translation_r2` shows the drift);
- **`expert_attention` − `mean`**: whether choosing whom to hear adds anything.

## 4. Later experiments

**Rule for the base design**, fixed while E1 ran, before its results were read
(one trial seed's run had been printed). For each family, over the
$\alpha = 1$ runs, take each arm's joint_val number: the median joint_val
accuracy over the 5 epochs around its best joint_val epoch. For each non-`self`
arm, average over trial seeds its number minus its `self` twin's. The arm with
the largest average is the base design: its start and mixer.

- **E2, decoders**: the base design with `pointwise_bottleneck_gelu`
  ($r = 16$), `pointwise_film` and `tanh_gated_pointwise_linear`, each with
  its `self` twin; $\alpha = 1$, trial seeds 0 to 4: 60 runs. E1 already has
  `pointwise_linear`.
- **E4, mixers**: the base design's start with `positional_attention`, built
  for E4; $\alpha = 1$: 10 runs. Its `self` twin, `mean` and `expert_attention`
  are E1's.
- **E5, points**: the base design and its `self` twin at nine more pairs of
  points, all with $d > a$: block2 → block6, block2 → block8, block4 → block6,
  block4 → block8, block6 → block8, block6 → block10, block8 → block10,
  block8 → block12, block10 → block12. A fitted start takes, at each pair, the
  fit with the higher mean hand-over accuracy over pairs $j \ne i$ in E0
  ($\alpha = 1$). $\alpha = 1$, trial seeds 0 to 4: 180 runs.
- **E3, encoders**: the base design's start with `summary_attention`, built
  for E3, at $T = 1$, 4 and 16 tokens per sender; $\alpha = 1$: 30 runs. Its
  `self` twin is E1's. Class-token fusion (CrossViT) and several exchanges
  down the network are not built: the translating ensemble has one read and
  one write point.
- **E6, kinds of group**, then confirmation on 15 trial seeds.
