# Damaged inputs

The study asks whether hearing other experts can be told apart from hearing
only oneself, by a wide margin, once an expert's own input is sometimes
damaged. Every earlier v4 comparison left `self` level with `mean` and with
attention ([v4 communicative ensemble](v4-communicative.md),
[v4 end-to-end](v4-end-to-end.md)).

It uses the [translating ensemble](../testbed/translation.md) with one new
part, a write that can drop the receiver's own stream. It runs on the lab PC,
in the MLflow experiment `v4-damaged-inputs`, tagged `study=damaged-inputs`.
Study code is in `studies/damaged_inputs/`. The proposal, with the papers it
draws on, is in `cache/damaged_inputs/proposal.md`.

| term | meaning |
|---|---|
| copy | one expert's own version of an image; every expert gets one of each image |
| damaged copy | a copy the study replaced or added noise to (§2) |
| clean copy | a copy left as the image |
| clean sender | for an expert with a damaged copy, another expert whose copy of the same image is clean |
| condition | what a damaged copy is: clean (none), blank, noise, noisy image |
| arm | the mixer: `self`, `mean` or `expert_attention` |

## 1. Settings

The user's choices (2026-12-10): the damaged-inputs experiment out of four
proposals; both families, the ResNet $12\times64$ and the ViT $12\times96$;
"Build it", then run on both GPUs of the lab PC. The user did not pick among
the proposal's eight decisions, so the study runs on its recommendations:

- scored first: each expert's own accuracy on its damaged copies; the group's
  averaged answer second (§6);
- the new write, `highway_pointwise_linear`, in all three arms (§4);
- read after block 2, write after block 4, E0's pick for both families;
- damage: blank, noise and noisy image, each copy damaged with probability
  1/2, independently;
- experts: the cached class-skew $\alpha = 1$ groups of three, trial seeds
  0 to 4. These are E1's groups;
- translations fitted on the clean joint images (least squares for the ViT,
  rotation for the ResNet, E0's picks) and kept as fitted;
- the individual loss (`--loss per_expert`);
- joint training at the testbed's defaults: 10 epochs, Adam $10^{-3}$,
  batch 128, no augmentation.

The experts are the usual whole-image experts, frozen. Only the copies they
are handed while the channel trains, and at evaluation, are damaged.

## 2. Copies and conditions

Every expert gets its own copy of each image. Each copy is damaged with
probability 1/2, independently of the others. With three experts, 0, 1, 2 or
3 copies of an image are damaged on 12.5%, 37.5%, 37.5% and 12.5% of images.

| condition | a damaged copy is | what it tests |
|---|---|---|
| `clean` | never damaged | the reference: E1 with this study's write and loss |
| `blank` | one flat colour, the images' mean | hearing against not hearing; a blank sender adds only a constant to an average |
| `noise` | Gaussian noise with the images' mean and spread, no image in it | choosing whom to hear; a noise sender puts noise into an average |
| `noisy_image` | the image plus Gaussian noise of standard deviation 0.10 on the 0–1 pixel scale | the case where `self` still has something to work with |

`noise` and `noisy_image` are clipped to the pixel range. The noisy-image
strength is CIFAR-C's strongest `gaussian_noise` setting, taken as it is.

When the damage is drawn:

| split | copies |
|---|---|
| joint (training) | drawn afresh for every batch, so every epoch damages different copies |
| joint_val, test | drawn once per trial seed and kept |

Every arm of a trial seed gets exactly the same copies, in training too: the
damage has seed streams of its own under the trial seed. Which copies are
damaged does not depend on the condition, so on one trial seed the `blank`,
`noise` and `noisy_image` runs damage the same copies.

Toy example, one test image of a truck:

| | expert 1 | expert 2 | expert 3 |
|---|---|---|---|
| its copy | clean | damaged | damaged |
| `self` | answers from the truck | has nothing | has nothing |
| `mean` | hears itself diluted by two damaged streams | hears a third of expert 1 | hears a third of expert 1 |
| attention | can keep to itself | can pick expert 1 | can pick expert 1 |

## 3. The channel

E1's translating channel, unchanged except for the write:

- read after block 2, write after block 4;
- translations $T_{j\to i}$ fitted on the joint split's own images, never on
  copies, and kept as fitted. The fit uses no labels;
- mixers `self`, `mean` and `expert_attention` as they are in the testbed.

## 4. The write

E1's decoders add to the receiver's stream. A receiver with a damaged copy
has to drop its own stream and a receiver with a clean copy has to keep it,
and what each receives looks the same when the mixer has done its job. So
the study writes with `highway_pointwise_linear`
([Translating ensemble](../testbed/translation.md) §4): at each position a
gate between 0 and 1 blends the receiver's own stream with a linear map of
what it received,

$$
x'_{i,p} = (1 - g_{i,p})\, x_{i,p} + g_{i,p}\, \mathrm{PL}_i(m_i)_p .
$$

The gate is "whether to listen"; the mixer is "whom to listen to". All three
arms have the gate, so `mean` and attention differ only in whom. The gate
starts exactly closed, so before training (the first point of every MLflow
curve) every run is bagging on its copies.

Trained weights for the group of three, and their share of the three
experts' own weights:

| | ResNet | ViT |
|---|---:|---:|
| `self`, `mean` | 12,867 (0.5%) | 57,030 (1.4%) |
| `expert_attention` | 25,347 (0.9%) | 75,654 (1.9%) |

## 5. Arms, and what each rules out

Per condition and family: `self`, `mean`, `expert_attention`.

| | rules out |
|---|---|
| `self` | that the trained write alone copes with a damaged copy, for example by cleaning a noisy stream or by answering flatly |
| `mean` | that any hearing is enough and choosing adds nothing; attention − `mean` is what choosing adds |
| the `clean` condition | that the new write or the individual loss separates the arms by itself; it is E1 with those two changes, and E1 was null |
| shuffled senders, at evaluation | that an expert with a damaged copy gains from hearing any clean-looking stream, whatever the image |
| bagging over the clean copies only | that a gain in the group's answer is only the experts with damaged copies going quiet |

The last two need no training. Shuffled senders is one more pass after every
epoch in which each expert hears the others' streams for another image.
Bagging over the clean copies is computed from the frozen experts' answers.

## 6. What is measured, and how it is read

Measured after every epoch (all defined in [Metrics](../testbed/metrics.md)):

| metric | what it shows here |
|---|---|
| `expert_accuracy_by_copy` | each expert's own accuracy on clean and on damaged copies, and on damaged copies by how many of the other two copies are clean |
| `accuracy`, `accuracy_by_copy` | the group's averaged answer, overall and by how many copies are clean |
| `clean_copy_bagging` | the reference above |
| `shuffled_senders` | the check above |
| `gate_open` | how far the gate opens, for receivers with damaged and with clean copies |
| `attn_by_copy` | the weight a receiver gives one sender, by whose copies are damaged |

The reading was fixed before any run. Each run is boiled down by the
testbed's rule: every metric's median over the 5 epochs around the run's best
joint_val accuracy. Per family and condition, trial seed by trial seed, on
test:

1. **Hearing.** `mean` − `self` and attention − `self`, on the accuracy of
   damaged copies that have at least one clean sender
   (`test/expert_accuracy_by_copy/damaged_some_clean`).
2. **Choosing.** attention − `mean`, same quantity.
3. **Cost to clean copies.** Each arm − `self`, on clean copies.
4. **The group's answer.** Each arm − `self`, and each arm against bagging
   over the clean copies only.

An arm counts as separated from `self` if it is ahead on all 5 trial seeds
and by at least 5 points on average. E1's paired differences spread by 0.1 to
0.4 points. For attention against `mean`: ahead on all 5 trial seeds, size
reported. `studies/damaged_inputs/read.py` applies this.

## 7. Expectations, written before any run

- **Blank and noise copies, `self`:** about 1% on damaged copies, since the
  copy holds nothing.
- **Blank and noise copies, hearing, at least one clean sender:** near E0's
  hand-over accuracy, about 34% for the ViT and 22% for the ResNet, so about
  +33 and +21 points over `self`.
- **Attention against `mean`:** close on blank copies, attention ahead on
  noise copies.
- **Noisy images:** `self` above chance; the size of the gaps is unknown.
- **Clean copies in a damaged condition:** hearing costs a clean expert
  little.
- **The `clean` condition:** arms within about ±0.3 points, as in E1.
- **The group's answer:** hearing ahead of `self` by much less than per
  expert, possibly not at all.

What would make the first two fail: frozen experts not taking up a handed
stream once it is mixed and gated, as E1's experts did not.

## 8. Running it

4 conditions × 3 arms × 2 families × 5 trial seeds = 120 runs.

```bash
# one arm of one condition
.venv/bin/python -m studies.damaged_inputs.run --damage blank --mixer mean \
    --arch vit --trial-seeds 0 1 2 3 4

# the whole study: one worker per slot on each GPU
.venv/bin/python -u -m studies.damaged_inputs.queue --gpu 0 --slot 0

# read it
.venv/bin/python -m studies.damaged_inputs.read
```

The queue runs the ViT first, then the ResNet, each trial seed by trial seed,
so a stopped queue leaves whole trial seeds. It keeps its claims, logs and
each run's logged metrics under `cache/damaged_inputs/`.

## 9. Not in this study

- the damage strength as a dial (CIFAR-C's five strengths), and how often a
  copy is damaged;
- every copy damaged in a different region, which targets the group's answer;
- translations that train, and other read and write points;
- `positional_attention`;
- seed-only and $\alpha = 0.1$ groups;
- experts trained together from scratch on damaged copies;
- confirmation on 15 trial seeds.
