# Different views

The study repeats [damaged inputs](damaged-inputs.md) with augmentation in
place of damage. There, an expert whose copy of an image was blank, noise or
a noisy image gained 7 to 23 points from hearing the others, and nothing when
no copy was damaged. Here each expert gets its own view of the image, made
with an augmentation, and the question is the same: can hearing other experts
be told apart from hearing only oneself?

Everything but what a copy is stays as in damaged inputs: the experts, the
[translating ensemble](../testbed/translation.md), the write, the arms, the
loss, the reading rule. It runs on the lab PC, in the MLflow experiment
`v4-different-views`, tagged `study=different-views`. Study code is in
`studies/different_views/`.

| term | meaning |
|---|---|
| copy | one expert's own version of an image; every expert gets one of each image |
| whole copy | a copy that holds the whole image |
| cropped copy | a copy that holds a 16×16 window of the 32×32 image, a quarter of it |
| whole-copy sender | for an expert with a cropped copy, another expert whose copy of the same image is whole |
| condition | what a copy is (§2) |
| arm | the mixer: `self`, `mean` or `expert_attention` |

## 1. Settings

The user's choices (2026-12-10): "draft a variant which uses different
augmentation to create input asymmetry as opposed to corruption", then "run
the proposed experiment with default recommendations". The proposal listed
five decisions; the recommended option of each is what runs:

- all four conditions of §2;
- crops of 16×16;
- no strong augmentation (RandAugment with Cutout) as a condition: the experts
  never saw those transforms, so such a copy would be a damaged copy under
  another name;
- the same frozen experts as damaged inputs: the cached class-skew
  $\alpha = 1$ groups of three, trial seeds 0 to 4;
- the mixers as they are, also where the experts' views don't line up.

From damaged inputs, unchanged: read after block 2, write after block 4;
translations fitted on the joint split's own images (least squares for the
ViT, rotation for the ResNet) and kept as fitted; the write
`highway_pointwise_linear`; the individual loss; 10 epochs, Adam $10^{-3}$,
batch 128.

## 2. Copies and conditions

The experts were trained with one augmentation: a shift of up to 4 pixels,
the uncovered band filled with the padding colour, and a horizontal flip.
That leaves two kinds of view a frozen expert can read: its training
augmentation, and a crop, which takes part of the image away and distorts
nothing.

| condition | each expert's copy | what it tests |
|---|---|---|
| `shift_flip` | its own draw of the training augmentation | different inputs with nothing missing |
| `crop_some` | with probability 1/2 a cropped copy: the window where it was, the rest the padding colour. Otherwise the whole image | a part against a whole |
| `crop_resized_some` | the same crops, each resized to 32×32 (bilinear), as RandomResizedCrop does | the usual form of the augmentation: the experts' views no longer line up, and the scale is new to the experts |
| `crop_all` | every copy cropped in place, each its own window | nobody has the whole image |

A window starts on a grid of 4 pixels: the ViT's patches, and two positions
of the ResNet's stream. Each expert's window is drawn independently.

Toy example, one test image of a truck, in `crop_some`:

| | expert 1 | expert 2 | expert 3 |
|---|---|---|---|
| its copy | the cab | the whole truck | the rear wheels |
| `self` | answers from the cab | answers from the truck | answers from the wheels |
| `mean` | hears a third of each | hears itself diluted by two parts | hears a third of each |
| attention | can pick expert 2 | can keep to itself | can pick expert 2 |

What is shared with damaged inputs, by construction:

- Which copies are cropped is drawn from the seed stream damaged inputs draws
  its damaged copies from. On one trial seed the copies cropped here are the
  copies damaged there.
- A copy's window is the same in the three crop conditions.
- Training copies are drawn afresh for every batch; joint_val and test copies
  are drawn once per trial seed. Every arm of a trial seed gets the same
  copies.

The testbed's metric names say `damaged` for a marked copy and `clean` for an
unmarked one. Here a marked copy is a cropped one. In `shift_flip` no copy is
marked, and in `crop_all` every copy is.

## 3. What the papers report

| paper | finding | what it means here |
|---|---|---|
| Lyzhov et al. 2020 | averaging a frozen CIFAR-100 network's answers over 5 shift-and-flip views adds 1.1 to 2.4 points (three architectures) | the most that views with nothing missing are worth |
| When2com (Liu et al. 2020), partly overlapping views | undamaged agents: 46.7 alone, 49.1 with CommNet's mean, 51.4 with TarMAC's attention; all trained end to end | views instead of a clean copy: 2 to 5 points |
| MVCNN (Su et al. 2015), 12 views of an object | one view 85.1, answers combined 88.6, views pooled inside the network 89.9. Pooling before the fourth convolution "decreases classification accuracies significantly" | mixing inside the network beats combining answers by about a point; mixing early hurts when views don't line up |
| DINO (Caron et al. 2021) | global views cover more than half the image, local views less; one network gets both, the other only the global ones | the part-against-whole pairing of `crop_some` |
| Naseer et al. 2021 | with half the patches zeroed, a pretrained DeiT-S keeps 70% on ImageNet and a ResNet50 0.1% | the two families may lose very differently on a cropped copy |
| FixMatch (Sohn et al. 2020) | its "weak" augmentation is a flip and a shift of up to 12.5% | that is the experts' training augmentation, to the number |

## 4. Arms, and what each rules out

Per condition and family: `self`, `mean`, `expert_attention`.

| | rules out |
|---|---|
| `self` | that the trained write alone copes with a cropped copy |
| `mean` | that any hearing is enough and choosing adds nothing; attention − `mean` is what choosing adds |
| the `shift_flip` condition | that giving the experts different inputs separates the arms when nothing is missing from any of them |
| shuffled senders, at evaluation | that an expert with a cropped copy gains from hearing any whole-looking stream, whatever the image |
| bagging over the whole copies only | that a gain in the group's answer is only the experts with cropped copies going quiet |

## 5. What is measured, and how it is read

The metrics are damaged inputs' ([Metrics](../testbed/metrics.md)), and so is
the reading, fixed before any run: each run boiled down to every metric's
median over the 5 epochs around its best joint_val accuracy; arms compared
trial seed by trial seed, on test; an arm counts as separated from `self` if
it is ahead on all 5 trial seeds and by at least 5 points on average.

| condition | scored first |
|---|---|
| `shift_flip` | each expert's own accuracy, all copies (`test/expert_accuracy`) |
| `crop_some`, `crop_resized_some` | each expert's own accuracy on its cropped copies that have a whole-copy sender (`test/expert_accuracy_by_copy/damaged_some_clean`) |
| `crop_all` | each expert's own accuracy, all copies; then the group's averaged answer (`test/accuracy`) |

Second, in every condition: attention − `mean` on the same quantity, the cost
to whole copies, the group's answer against `self` and against bagging over
the whole copies only, and the shuffled-senders pass.
`studies/different_views/read.py` applies this.

## 6. Expectations, written before any run

- **`shift_flip`:** arms within about ±0.5 points of `self`, as in damaged
  inputs' clean condition (+0.1 to +0.3). Not separated.
- **`crop_some`:** `self` on a cropped copy is unknown; every run's first
  point, before training, measures it. Hearing gains between damaged inputs'
  noisy-image figures (+7 to +12) and its blank figures (+8 to +23).
  Separated, with attention ahead of `mean`.
- **`crop_resized_some`:** unknown, smaller than `crop_some`: `mean` and
  attention mix position by position, and the positions of a resized crop are
  not the positions of the whole image.
- **`crop_all`:** a few points per expert, possibly under the 5-point bar;
  about +1 on the group's answer.
- **Whole copies in `crop_some`:** hearing costs them about a point under
  `mean` and less under attention, as with blank copies.

The margin is expected where one expert has the whole image and another a
part of it. A crop in place is the same picture as blanking three quarters of
the image, so that condition is the nearest to damage. The two conditions that
are most clearly augmentation, `shift_flip` and `crop_all`, are where little
or no margin is expected.

## 7. Running it

4 conditions × 3 arms × 2 families × 5 trial seeds = 120 runs.

```bash
# one arm of one condition
.venv/bin/python -m studies.different_views.run --view crop_some --mixer mean \
    --arch vit --trial-seeds 0 1 2 3 4

# the whole study: one worker per slot on each GPU
.venv/bin/python -u -m studies.different_views.queue --gpu 0 --slot 0

# read it
.venv/bin/python -m studies.different_views.read
```

The queue is damaged inputs' with this study's jobs; it keeps its claims,
logs and each run's logged metrics under `cache/different_views/`.

## 8. Added on 2026-12-10: the same crop for every expert

The first 120 runs left two readings of the ViT's gain when every copy is
cropped (+3.6 `mean`, +6.2 attention over `self` on the group's answer): the
experts hold *different parts* of the image, or each is *weak alone* on a
crop and any second opinion helps.

A fifth condition, `crop_all_same`, tells them apart. Every copy is a crop in
place, and all three experts get the same window: the one `crop_all` gives
expert 0. Each expert is exactly as weak alone as under `crop_all`, and
nobody holds a part the others lack. Both families, the three arms, trial
seeds 0 to 4: 30 runs.

**Rule, fixed before the runs.** On the ViT, per trial seed and in each
hearing arm (`mean`, attention), the share is the group's gain over `self`
under `crop_all_same` divided by that trial seed's gain under `crop_all`
(test, the testbed's rule).

- Under a third on all five trial seeds, in both arms: the gain came from different parts.
- Over two thirds on all five, in both arms: it came from the experts being weak alone.
- Anything else: both.

The ResNet is reported alongside without a rule: its `mean` group lost to
`self` under `crop_all`, so there is no gain to take a share of.

**Expectation, written before the runs** (a guess): under a third. Resized
crops did not help when nobody held the whole image, and whole images give
hearing nothing to add.

**Result (30 runs, 2026-12-10; test, mean of five trial seeds).** By the
rule: **different parts**.

| ViT, the group's answer | `self` | `mean` | attention | `mean` − `self` | attention − `self` |
|---|---|---|---|---|---|
| every copy its own crop (`crop_all`) | 32.3 | 35.9 | 38.6 | +3.57 (5 of 5 above zero) | +6.23 (5 of 5) |
| every copy the same crop (`crop_all_same`) | 28.6 | 28.4 | 28.4 | −0.25 (1 of 5) | −0.25 (1 of 5) |

The share per trial seed is between −0.17 and +0.02 in both arms, under a
third on all five. Each expert's own accuracy with the same crop is 24.2
(`self`), 23.9 (`mean`) and 24.0 (attention), against 24.4, 29.8 and 32.5
with own crops. On the ResNet, attention − `self` is +0.25 with the same crop
(3 of 5 above zero) against +2.35 with own crops, and `mean` − `self` is
−0.01 against −1.51.

## 9. Not in this study

- other crop sizes (24×24, or 8, 16 and 24 as levels);
- strong augmentation as a condition;
- experts trained with crops, so that a crop is something they have seen;
- `positional_attention`, or undoing a known shift and flip before mixing,
  for views that don't line up;
- other read and write points; MVCNN's result suggests later ones for views
  that don't line up;
- confirmation on 15 trial seeds.
