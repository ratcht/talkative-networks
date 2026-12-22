# Experts trained together from scratch

This page defines a group of experts that train together from random weights
and hear each other while they train, with no pre-training stage. The code is
in `testbed/end_to_end.py`. The study that uses it is
[v4 end-to-end](../studies/v4-end-to-end.md).

Every other channel in the testbed joins experts that were trained apart and
then frozen. Here nothing is frozen. The experts' streams grow up together, so
no translation is needed between them: what one expert writes is in a basis
the others learned to read.

## 1. Notation

| symbol | meaning |
|---|---|
| $M$ | experts in the group, indexed by $i$ (receiver) and $j$ (sender) |
| $x_{i,p}$ | expert $i$'s residual stream at point $p$, for one image, before anything is added there |
| $P$ | the exchange points, read and written at the same point (default after block 4 and block 8) |
| $W_{i,p}$ | expert $i$'s write at $p$: one linear map $C \to C$, the same at every position (the ViT's class token has one of its own) |
| $S$ | the experts present on an image (all of them, unless expert dropout drops some) |
| $K_i$ | the senders receiver $i$ hears on an image: itself and those message dropout keeps |
| $z_i$ | expert $i$'s logits; $p_i$ its probabilities; $y$ the true class |

## 2. What each expert hears

At each exchange point every present expert adds to its stream a linear map of
what it hears, and runs on:

$$
x_{i,p} \;\leftarrow\; x_{i,p} + W_{i,p}\, h_{i,p} .
$$

What it hears depends on the mixer:

| mixer | $h_{i,p}$ | meaning |
|---|---|---|
| `self` | $x_{i,p}$ | only its own stream: an add-on with no communication |
| `mean` | $\dfrac{1}{\lvert K_i \cap S\rvert} \displaystyle\sum_{j \in K_i \cap S} x_{j,p}$ | the average of the streams it hears, its own included |
| `expert_attention` | $\displaystyle\sum_{j \in K_i \cap S} a_{i,j,p}\, x_{j,p}$ | a weighted average of the same streams, weighed at each position |
| `none` | — | no exchange at all |

Under `expert_attention` the weights at position $p$ are a softmax over the
experts the receiver hears:

$$
a_{i,j,p} \;=\; \operatorname{softmax}_{j \in K_i \cap S}\!\left( \frac{(Q_i\, x_{i,p}) \cdot (K_i\, x_{j,p})}{\sqrt{d}} \right),
$$

with $Q_i$ and $K_i$ the receiver's own linear maps (with bias) to $d = 32$
dimensions, one pair per exchange point, shared by a ViT's class token and
its patches. They start from a draw of the trial seed. With equal keys the
weights are equal and `expert_attention` is `mean`.

**Positions.** By default an exchange reads and writes every position of
the stream (`positions="all"`). With `positions="registers"` it reads and
writes only the register rows of experts that have them
([experts](experts.md)): register $k$ of the receiver gets
$W_{i,p}$ of register $k$ of what it hears, through one map for all its
registers, and every other row is left as it is. Message dropout then drops
all of a sender's registers at once, and `injection_ratio` is measured over
the register rows. The [post-training study](../studies/post-training.md)
uses it.

**A map per sender.** With `sender_maps=True` a receiver has one write per
sender, $W_{i,j,p}$, each applied to that sender's stream before the average
(`mean` only):

$$
x_{i,p} \;\leftarrow\; x_{i,p} + \frac{1}{\lvert K_i \cap S\rvert} \sum_{j \in K_i \cap S} W_{i,j,p}\, x_{j,p} .
$$

*Reading:* one map of an average treats direction $c$ of every sender's
stream alike. That holds for experts trained together from one start, not
for experts trained apart; the papers that join two networks trained apart
put a learned token-wise linear layer between them for this reason (model
stitching, Bansal et al. 2021; see [grafting](grafting.md)). With every
$W_{i,j,p}$ equal it is the one map of the average. Its `self` twin has the
same $M$ maps per receiver, every one applied to the receiver's own stream,
$\frac{1}{\lvert K_i \cap S\rvert} \sum_{j} W_{i,j,p}\, x_{i,p}$; message
dropout then drops those maps as it drops senders in the arm that hears.
Hearing switched off leaves a receiver its map for itself on its own stream,
$W_{i,i,p}\, x_{i,p}$: what message dropout leaves when it drops every other
sender. The [post-training study](../studies/post-training.md) uses it.

**The write.** By default what is heard goes through the one linear map
$W_{i,p}$ (`write="pointwise_linear"`). With
`write="pointwise_norm_gelu_mlp"` it goes through a small network instead, at
every position exchanged:

$$
x_{i,p} \;\leftarrow\; x_{i,p} + U_{i,p}\, \operatorname{GELU}\!\big(D_{i,p}\, \operatorname{LN}(h_{i,p})\big),
$$

with $D$ a linear map from $C$ to `mlp_ratio` $\times\, C$ channels (4 by
default) and $U$ a linear map back that starts at zero, weights and bias, so
the first step is unchanged. *Reading:* the shape of a ViT block's own MLP,
placed where adapters are placed, on a sublayer's output before it is added
back (Houlsby et al. 2019), with the zero-start output layer and the
layer-normed input of AdaptFormer (Chen et al. 2022). With
`shared_write=True` there is one write per point for all the experts in
place of one each; it is trained by every expert's loss and its gradient is
clipped as a group of its own. Neither option combines with a map per
sender. The [post-training study](../studies/post-training.md) uses both.

**Copies.** A study can give each expert its own copy of every image
(`testbed/copies.py`). Expert $i$ then runs on its copy, in training and in
every measurement, and nothing else changes: an exchange still pairs position
$p$ of one stream with position $p$ of another.

$W_{i,p}$ starts at zero, weights and bias. So before training (the first
point of every MLflow curve) the experts are $M$ independent untrained
networks, and a `mean` group and its `self` twin have exactly the same
weights: they differ only in what each expert hears. An `expert_attention`
group answers as its `self` twin there too.

## 3. Dropout

Drawn afresh for every training image. Nothing is dropped at evaluation: every
expert is present and hears all.

| option | what is drawn | meaning |
|---|---|---|
| `message_dropout` $= q$ | for each receiver $i$ and other sender $j$: $j \in K_i$ with probability $1 - q$ | the receiver loses some messages, under `mean` from the average and under `expert_attention` from the softmax; its own stream is always kept, and every expert still answers and trains on the image |
| `presence` $= \pi$ | each expert in $S$ with probability $\pi$, independently, redrawn until $S$ is not empty | an absent expert doesn't run on the image: it sends nothing, answers nothing and gets no gradient from it; the others hear only each other |

`sender_gradient = False` (default true) cuts the gradient a receiver's loss
sends into the *other* experts through what it hears from them: in
$h_{i,p}$ every $x_{j,p}$ with $j \ne i$ is a constant. Each expert's weights
are then trained by its own loss alone; its own stream, its write maps and its
attention maps keep their gradient. The forward pass is unchanged.

With $M = 3$ and $\pi = 2/3$, an image is seen by 1, 2 or 3 experts with
probabilities $6/26$, $12/26$ and $8/26$, about two experts on average. With
$q = 0.3$ a receiver hears both others on 49% of images, one on 42% and only
itself on 9%.

## 4. The loss and its scale

The group's answer is the log of the mean probability over the experts
present:

$$
\log \bar p = \log \frac{1}{\lvert S\rvert} \sum_{i \in S} p_i .
$$

| loss | $L$ for one batch |
|---|---|
| `individual` | $\displaystyle\sum_i \operatorname{mean}_{\text{images with } i \in S} \operatorname{CE}(z_i, y)$ |
| `half` | $\tfrac12 \cdot$ individual $+ \tfrac12 \operatorname{mean}_{\text{images}} \lvert S\rvert \, \operatorname{CE}(\log \bar p, y)$ |

Cross-entropy uses the recipe's label smoothing. Three choices keep every
expert at its recipe's own learning rate, whatever the loss:

- **The individual losses are summed over the experts, not averaged.** So
  each expert's gradient is exactly its own cross-entropy's.
- **The group's term is weighted by $\lvert S\rvert$.** Its gradient reaches
  expert $i$ scaled by $r_i = p_i[y] / \sum_{j \in S} p_j[y]$, which averages
  $1/\lvert S\rvert$.
- **Each expert's gradient is clipped on its own**, with its write maps,
  where the recipe clips.

Under the individual loss, a `self` group is three experts that never
interact: each is trained on its own answer and hears only itself. That is an
independent ensemble whose members share batches and crops.

## 5. Batches

| batches | meaning |
|---|---|
| `shared` | one batch order and one crop per image for the whole group, from the pool seed's `"batches"` and `"augment"` streams, as negative correlation draws them; any exchange needs it, since experts exchange streams of the same image |
| `own` | each expert its own batch order and crops, from its expert seed's streams, exactly as the seed-only scheme trains it (`mixer` `none` only): an ordinary deep ensemble |

Expert $i$ of trial seed $s$ starts from the weights the seed-only scheme
gives expert $i$ of that trial seed's pool, so every arm of a trial seed
starts from the same experts. A test checks that an `own` expert ends with
the same weights as the seed-only scheme's.

**Other starts and other images.** The group need not start from scratch: it
can be built from any experts, e.g. a pool trained apart, and the trainer
takes the images to train on (`train`, the expert split unless given) and
further splits to measure at every step under their own names (`also`). The
`train` metrics are then a fixed draw of the images trained on.

## 6. Metrics

Every metric is logged before training and after every epoch. The run's
number is the testbed's rule: the median over the 5 epochs around its best
`joint_val/accuracy` epoch.

| metric | split | meaning |
|---|---|---|
| `accuracy`, `loss` | joint_val, test, train | the group's averaged answer: accuracy and NLL |
| `expert_accuracy`, `expert_accuracy/expert{i}` | joint_val, test, train | each expert's own answer, hearing on |
| `agreement` | joint_val, test, train | share of expert pairs giving the same answer |
| `some_right_avg_wrong` | joint_val, test, train | share of images some expert answers correctly but the group doesn't |
| `hearing_off/...` | joint_val | the same metrics with every expert hearing only itself, same weights (groups that hear: `mean`, `expert_attention`) |
| `hearing_shift/...` | joint_val | the testbed's `joint_answer_shift` with the hearing-off answers as *pre* and the hearing-on answers as *post*: images hearing fixes (`corrected`), breaks (`corrupted`), and `net` (groups that hear) |
| `shuffled_senders/accuracy` | joint_val | each expert hears the other experts' streams for another image of the batch, its own unchanged (groups that hear) |
| `one_removed/accuracy` | joint_val | the group's accuracy without expert $k$, which doesn't run; mean over $k$ |
| `injection_ratio/{point}` | joint_val | RMS of what is added at the point over RMS of the stream there, averaged over experts and images |
| `attention_own/{point}` | joint_val | the weight a receiver's attention gives its own stream at the point, averaged over experts, images and positions; 1/3 if it weighs three experts alike (`expert_attention` groups) |
| `whole_images/...` | joint_val, test | `accuracy`, `expert_accuracy` and the rest with every expert given the whole image (groups trained on copies) |
| `objective` | train | the loss optimised, averaged over the epoch's batches |
| `seconds_per_epoch` | — | training time of the epoch, without evaluation |

The train split here is a fixed draw of 5,000 training images, without
augmentation or dropout, the same in every run. In a group trained on copies
every row but `whole_images/...` is measured on each split's fixed copies.

**How to read them:**
- `accuracy` against `expert_accuracy`, epoch by epoch, shows one expert
  dominating: one expert fits and the others stall (Webb et al. 2020).
- `hearing_off/accuracy` far below `accuracy` means the group relies on
  hearing.
- `shuffled_senders/accuracy` near `accuracy` means it relies on hearing
  something rather than on what is said about this image.
- `one_removed/accuracy` far below `accuracy` means each expert leans on the
  others' answers (Jeffares et al. 2023).
- `agreement` rising above the `self` twin's means hearing makes the experts
  alike.
