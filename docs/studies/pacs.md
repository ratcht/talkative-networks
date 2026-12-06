# Study: experts from PACS domains

**Question.** When each expert is trained on one PACS domain, does a channel
between them, trained on images of those same domains, classify the fourth
domain better than the same experts without communication?

This page reports three jobs. The first two come before any channel: the
experts alone, and a classifier that reads the experts' streams. Their
purpose is to find out whether, on this task, one expert holds anything that
another lacks, which is the condition for a channel to help. The third
trains the channel, a gate and a pooled model, and its answer is no: no
mixer in which the experts hear each other is more accurate than `self`.

## Background

In the two digit experiments ([first](digits-five.md),
[second](digits-five-v2.md)) no mixer in which the experts hear each other
was more accurate than the `self` mixer. This study changes three things. The
task is object recognition across four visual styles, which differ more than
the digit datasets did. The channel is trained on the experts' domains only,
so nothing is trained on the domain the ensemble is tested on. The expert is
a network with a residual stream of one width, which is the quantity the
study varies: a narrow stream limits what an expert can keep, and what one
expert has dropped only another can supply.

### The dataset

PACS has 9,991 images of 7 classes (dog, elephant, giraffe, guitar, horse,
house, person), each 3×227×227, in four domains.

| domain | dog | elephant | giraffe | guitar | horse | house | person | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| art painting | 379 | 255 | 285 | 184 | 201 | 295 | 449 | 2,048 |
| cartoon | 389 | 457 | 346 | 135 | 324 | 288 | 405 | 2,344 |
| photo | 189 | 202 | 182 | 186 | 199 | 280 | 432 | 1,670 |
| sketch | 772 | 740 | 753 | 608 | 816 | 80 | 160 | 3,929 |

Every image is resized to 3×64×64. PACS has no test set, so a fifth of each
domain, drawn per class, is set aside as one. The rest is split per class
into the three parts every study uses.

| domain | expert | joint | joint_val | test |
|---|---:|---:|---:|---:|
| art painting | 820 | 655 | 163 | 410 |
| cartoon | 938 | 750 | 187 | 469 |
| photo | 668 | 534 | 134 | 334 |
| sketch | 1,571 | 1,257 | 315 | 786 |

The test sets are small and their classes are not balanced, so every
accuracy is given next to the share of the test set's largest class, the
majority-class rate. Chance for 7 classes is 14.29.

| domain | dog | elephant | giraffe | guitar | horse | house | person | total | majority class | majority-class rate | chance |
|---|---|---|---|---|---|---|---|---|---|---|---|
| art painting | 76 | 51 | 57 | 37 | 40 | 59 | 90 | 410 | person | 21.95 | 14.29 |
| cartoon | 78 | 91 | 69 | 27 | 65 | 58 | 81 | 469 | elephant | 19.40 | 14.29 |
| photo | 38 | 41 | 36 | 37 | 40 | 56 | 86 | 334 | person | 25.75 | 14.29 |
| sketch | 154 | 148 | 151 | 122 | 163 | 16 | 32 | 786 | horse | 20.74 | 14.29 |

Each domain is the target in turn, with the other three as the experts'
domains. No model is pretrained: every weight is trained on PACS images
only.

| target | expert 0 | expert 1 | expert 2 |
|---|---|---|---|
| art painting | cartoon | photo | sketch |
| cartoon | art painting | photo | sketch |
| photo | art painting | cartoon | sketch |
| sketch | art painting | cartoon | photo |

### The expert

An expert is a convolutional network whose blocks all read from and add to
one stream of constant width `d`.

| stage | layers | output |
|---|---|---|
| `embed` | convolution, kernel 4, stride 4 | d×16×16 |
| `stage1` | 2 blocks | d×16×16 |
| `stage2` | 2 blocks | d×16×16 |
| `stage3` | 2 blocks | d×16×16 |
| `head` | group norm, mean over positions, linear | 7 |

A block computes an update (group norm, 3×3 convolution, GELU, 1×1
convolution) and adds it to the stream; nothing is applied after the sum.

| architecture | `d` | weights |
|---|---:|---:|
| `stream16` | 16 | 16,679 |
| `stream32` | 32 | 64,071 |
| `stream64` | 64 | 251,015 |
| `stream128` | 128 | 993,543 |

Experts are trained with a random crop (4 pixels of padding, cropped back to
64×64) and a random horizontal flip on every batch, with a learning rate of
0.001 and a batch size of 128. Joint training is not augmented.

### How a run is read

The runs of the first job train nothing after the experts and have only step
0, so they are read there and no epoch is chosen. A run of the second job is
read at its best epochs on the `joint_val` images of the domain it is tested
on: the median of test accuracy over the 5 trained epochs around the epoch
with the highest joint_val accuracy (`testbed/results.py`). When the test
set is the held-out target's, the target's labels therefore choose which
epochs are reported, and train nothing. When the test set is a source
domain's, that source domain's joint_val images choose them; these images
are not among the ones the classifier trains on.

## First job: the experts alone

Before any channel is trained, this job measures whether experts trained on
PACS alone learn their own domain, how well they do on the others, and how
both depend on the stream width and the length of training.

| item | value |
|---|---|
| scheme | `per_dataset` |
| experts | 3 |
| trial seeds | 0, 1, 2, 3, 4 |
| study tag | `pacs` |
| pass tag | 1 |

| axis | values |
|---|---|
| target | art painting, cartoon, photo, sketch |
| architecture | `stream16`, `stream32`, `stream64`, `stream128` |
| expert epochs | 30, 100 |
| test set | art painting, cartoon, photo, sketch |

That is 128 arms and 640 runs.

    uv run python -m studies.pacs.run experts

## Second job: a classifier on the experts' streams

A channel can only help if, on a given image, the other experts hold
something that one expert lacks. This job measures that without a channel. A
classifier is trained on the final stream of one expert, and another on the
final streams of all three; if the second is more accurate, the information
is there for a channel to carry.

The experts are frozen and come from the first job's cache. Each expert is
run to the output of `stage3`, its stream is averaged over positions, and the
vectors of the experts being read are concatenated.

| step | shape at `d` = 64 |
|---|---|
| output of `stage3` | 64×16×16 |
| mean over positions | 64 |
| concatenated, one expert | 64 |
| concatenated, three experts | 192 |
| classifier | 7 |

The classifier is trained for 30 epochs on the `joint` images of the three
experts' domains, the images a channel would be trained on, with a learning
rate of 0.001 and a batch size of 128, and is read like any other run. A
classifier that reads one expert is trained on the images of all three
domains too, so two thirds of its training images are from domains its
expert was not trained on.

| axis | values |
|---|---|
| target | art painting, cartoon, photo, sketch |
| architecture | `stream16`, `stream64` |
| expert epochs | 100 |
| test set | art painting, cartoon, photo, sketch |
| classifier | linear; MLP with one hidden layer of 256 and a GELU |
| experts read | expert 0, expert 1, expert 2, all three |

That is 32 arms; each trial of an arm makes 8 runs, one per classifier and
set of experts read, so 1,280 runs. The runs are tagged `head` and `reads`.

    uv run python -m studies.pacs.run readout

Trained weights of the classifier:

| architecture | classifier | one expert | all three |
|---|---|---|---|
| `stream16` | linear | 119 | 343 |
| `stream16` | mlp | 6,151 | 14,343 |
| `stream64` | linear | 455 | 1,351 |
| `stream64` | mlp | 18,439 | 51,207 |

The classifier reads the end of each expert and discards position, while a
channel exchanges earlier and the experts can still act on what they receive.
The comparison therefore shows what three experts hold together at the end,
and is not a bound on what a channel can reach.

## Results of the first two jobs

Values are test accuracy in points (×100), mean ± SE over the 5 trial seeds.
Every difference is paired by seed, and the bracket after it gives the number
of seeds on which it is above zero. Where a value is averaged over targets or
domains, the average is taken within each seed first, so n stays 5. With 5
seeds a difference under 2.78 SE is treated as not established.

Three terms are used throughout. On a source domain's test set the
**in-domain expert** is the one trained on that domain. On the held-out
target no expert is in domain, so the single expert compared with all three
is the one **picked by joint_val**: per seed, the expert whose accuracy on
the target's joint_val images is highest. It is never chosen by test
accuracy. **Bagging** is the plain average of the three experts' answers.

### Checks made before reading the results

Both console logs name no failed arm and hold no traceback. The server holds
640 runs of the first job over its 128 arms and 1,280 runs of the second over
its 32 arms, all finished. Every arm of the first job has exactly 5 runs, one
per seed, and every combination of arm, `head` and `reads` of the second has
exactly 5; nothing is missing and nothing is logged twice. For each target,
architecture, number of expert epochs and seed, the experts' weights
(`pool.digest`) are the same on all four test sets and in both jobs, so the
classifier reads the experts that the first job measured.

### The experts on their own domain

Each expert on the test set of the domain it was trained on. An expert of a
given domain exists in three targets, and the value is their average:

| expert and test domain | expert epochs | majority-class rate | `stream16` | `stream32` | `stream64` | `stream128` |
|---|---|---|---|---|---|---|
| art painting | 30 | 21.95 | 34.13 ± 0.57 | 35.87 ± 0.51 | 36.28 ± 0.48 | 34.28 ± 0.70 |
| art painting | 100 | 21.95 | 37.17 ± 0.38 | 37.27 ± 0.40 | 37.82 ± 0.31 | 36.50 ± 0.31 |
| cartoon | 30 | 19.40 | 52.61 ± 0.60 | 58.17 ± 0.44 | 61.68 ± 0.41 | 59.13 ± 0.53 |
| cartoon | 100 | 19.40 | 62.60 ± 0.61 | 67.49 ± 0.19 | 68.40 ± 0.56 | 67.41 ± 1.00 |
| photo | 30 | 25.75 | 54.63 ± 0.34 | 55.77 ± 0.73 | 56.05 ± 0.88 | 52.71 ± 0.41 |
| photo | 100 | 25.75 | 59.54 ± 0.66 | 61.60 ± 0.96 | 62.08 ± 0.71 | 60.68 ± 0.70 |
| sketch | 30 | 20.74 | 47.98 ± 1.96 | 54.02 ± 1.35 | 55.23 ± 1.52 | 44.30 ± 1.15 |
| sketch | 100 | 20.74 | 67.99 ± 1.03 | 76.11 ± 0.51 | 77.32 ± 0.53 | 76.90 ± 0.61 |

The same, minus the majority-class rate of the test set:

| expert and test domain | expert epochs | `stream16` | `stream32` | `stream64` | `stream128` |
|---|---|---|---|---|---|
| art painting | 30 | +12.18 ± 0.57 [5/5] | +13.92 ± 0.51 [5/5] | +14.33 ± 0.48 [5/5] | +12.33 ± 0.70 [5/5] |
| art painting | 100 | +15.22 ± 0.38 [5/5] | +15.32 ± 0.40 [5/5] | +15.87 ± 0.31 [5/5] | +14.55 ± 0.31 [5/5] |
| cartoon | 30 | +33.21 ± 0.60 [5/5] | +38.76 ± 0.44 [5/5] | +42.27 ± 0.41 [5/5] | +39.73 ± 0.53 [5/5] |
| cartoon | 100 | +43.20 ± 0.61 [5/5] | +48.09 ± 0.19 [5/5] | +49.00 ± 0.56 [5/5] | +48.00 ± 1.00 [5/5] |
| photo | 30 | +28.88 ± 0.34 [5/5] | +30.02 ± 0.73 [5/5] | +30.30 ± 0.88 [5/5] | +26.97 ± 0.41 [5/5] |
| photo | 100 | +33.79 ± 0.66 [5/5] | +35.85 ± 0.96 [5/5] | +36.33 ± 0.71 [5/5] | +34.93 ± 0.70 [5/5] |
| sketch | 30 | +27.24 ± 1.96 [5/5] | +33.28 ± 1.35 [5/5] | +34.50 ± 1.52 [5/5] | +23.56 ± 1.15 [5/5] |
| sketch | 100 | +47.25 ± 1.03 [5/5] | +55.37 ± 0.51 [5/5] | +56.58 ± 0.53 [5/5] | +56.16 ± 0.61 [5/5] |

Experts trained on PACS alone learn their own domain. After 100 epochs every
expert is above the majority-class rate of its test set on 5 of 5 seeds, by
43.20 to 49.00 points for cartoon, 33.79 to 36.33 for photo and 47.25 to
56.58 for sketch. The art painting expert is the weak one: it reaches 36.50
to 37.82, which is 14.55 to 15.87 above the majority-class rate of 21.95,
and it does not improve with width. The majority-class rate is above chance
in every test set, so these margins are lower bounds on the margin over
chance.

### The experts on other domains

Each expert on every domain's test set, after 100 expert epochs:

| architecture | expert's domain | on art painting | on cartoon | on photo | on sketch |
|---|---|---|---|---|---|
| `stream16` | art painting | 37.17 ± 0.38 | 25.90 ± 0.63 | 35.77 ± 0.95 | 18.80 ± 0.35 |
| `stream16` | cartoon | 21.30 ± 0.72 | 62.60 ± 0.61 | 26.79 ± 2.26 | 24.48 ± 1.56 |
| `stream16` | photo | 19.41 ± 0.32 | 16.46 ± 0.84 | 59.54 ± 0.66 | 17.16 ± 0.73 |
| `stream16` | sketch | 11.74 ± 0.64 | 14.84 ± 0.94 | 11.54 ± 0.24 | 67.99 ± 1.03 |
| `stream32` | art painting | 37.27 ± 0.40 | 28.53 ± 0.55 | 36.35 ± 0.68 | 18.67 ± 0.64 |
| `stream32` | cartoon | 21.74 ± 0.72 | 67.49 ± 0.19 | 27.31 ± 0.76 | 26.56 ± 1.15 |
| `stream32` | photo | 18.76 ± 0.21 | 19.89 ± 0.50 | 61.60 ± 0.96 | 17.11 ± 0.87 |
| `stream32` | sketch | 19.85 ± 0.79 | 19.25 ± 0.74 | 15.39 ± 1.23 | 76.11 ± 0.51 |
| `stream64` | art painting | 37.82 ± 0.31 | 29.45 ± 0.79 | 38.96 ± 1.08 | 20.94 ± 0.55 |
| `stream64` | cartoon | 21.98 ± 0.38 | 68.40 ± 0.56 | 27.50 ± 1.38 | 26.27 ± 1.59 |
| `stream64` | photo | 18.78 ± 0.40 | 19.63 ± 0.90 | 62.08 ± 0.71 | 16.79 ± 0.65 |
| `stream64` | sketch | 15.43 ± 0.78 | 17.84 ± 0.46 | 13.49 ± 0.65 | 77.32 ± 0.53 |
| `stream128` | art painting | 36.50 ± 0.31 | 28.84 ± 0.64 | 37.56 ± 0.82 | 20.34 ± 0.69 |
| `stream128` | cartoon | 22.54 ± 0.33 | 67.41 ± 1.00 | 28.30 ± 0.67 | 26.91 ± 1.06 |
| `stream128` | photo | 19.53 ± 1.05 | 21.04 ± 1.73 | 60.68 ± 0.70 | 19.35 ± 1.09 |
| `stream128` | sketch | 13.79 ± 0.44 | 18.11 ± 0.56 | 11.82 ± 0.29 | 76.90 ± 0.61 |
|  | majority-class rate | 21.95 | 19.40 | 25.75 | 20.74 |

After 30 expert epochs:

| architecture | expert's domain | on art painting | on cartoon | on photo | on sketch |
|---|---|---|---|---|---|
| `stream16` | art painting | 34.13 ± 0.57 | 20.87 ± 1.60 | 31.64 ± 1.12 | 18.48 ± 0.73 |
| `stream16` | cartoon | 22.89 ± 0.83 | 52.61 ± 0.60 | 25.11 ± 0.35 | 16.08 ± 2.77 |
| `stream16` | photo | 16.72 ± 0.36 | 11.78 ± 0.76 | 54.63 ± 0.34 | 15.52 ± 0.00 |
| `stream16` | sketch | 11.41 ± 0.47 | 12.92 ± 1.12 | 11.50 ± 0.39 | 47.98 ± 1.96 |
| `stream32` | art painting | 35.87 ± 0.51 | 29.18 ± 1.39 | 34.37 ± 0.81 | 16.98 ± 1.14 |
| `stream32` | cartoon | 22.59 ± 1.26 | 58.17 ± 0.44 | 28.08 ± 1.22 | 16.68 ± 1.64 |
| `stream32` | photo | 18.02 ± 0.43 | 13.60 ± 0.95 | 55.77 ± 0.73 | 15.53 ± 0.02 |
| `stream32` | sketch | 12.86 ± 0.52 | 16.55 ± 1.09 | 12.18 ± 0.29 | 54.02 ± 1.35 |
| `stream64` | art painting | 36.28 ± 0.48 | 29.30 ± 0.86 | 34.31 ± 0.55 | 18.63 ± 0.24 |
| `stream64` | cartoon | 21.72 ± 0.95 | 61.68 ± 0.41 | 28.72 ± 1.30 | 20.57 ± 0.51 |
| `stream64` | photo | 18.80 ± 0.16 | 13.86 ± 0.66 | 56.05 ± 0.88 | 15.52 ± 0.00 |
| `stream64` | sketch | 13.38 ± 0.71 | 14.24 ± 0.40 | 12.22 ± 0.40 | 55.23 ± 1.52 |
| `stream128` | art painting | 34.28 ± 0.70 | 26.14 ± 1.02 | 30.46 ± 0.91 | 18.58 ± 0.55 |
| `stream128` | cartoon | 21.12 ± 0.46 | 59.13 ± 0.53 | 27.66 ± 0.71 | 20.39 ± 0.54 |
| `stream128` | photo | 18.00 ± 0.64 | 14.30 ± 1.14 | 52.71 ± 0.41 | 15.52 ± 0.00 |
| `stream128` | sketch | 10.93 ± 0.70 | 15.04 ± 0.59 | 11.44 ± 0.27 | 44.30 ± 1.15 |
|  | majority-class rate | 21.95 | 19.40 | 25.75 | 20.74 |

Out of domain at 100 epochs, minus the majority-class rate of the test set:

| architecture | expert's domain | on art painting | on cartoon | on photo | on sketch |
|---|---|---|---|---|---|
| `stream16` | art painting |  | +6.50 ± 0.63 [5/5] | +10.02 ± 0.95 [5/5] | −1.93 ± 0.35 [0/5] |
| `stream16` | cartoon | −0.65 ± 0.72 [1/5] |  | +1.04 ± 2.26 [3/5] | +3.74 ± 1.56 [4/5] |
| `stream16` | photo | −2.54 ± 0.32 [0/5] | −2.94 ± 0.84 [0/5] |  | −3.58 ± 0.73 [0/5] |
| `stream16` | sketch | −10.21 ± 0.64 [0/5] | −4.56 ± 0.94 [0/5] | −14.21 ± 0.24 [0/5] |  |
| `stream32` | art painting |  | +9.13 ± 0.55 [5/5] | +10.60 ± 0.68 [5/5] | −2.07 ± 0.64 [0/5] |
| `stream32` | cartoon | −0.21 ± 0.72 [2/5] |  | +1.56 ± 0.76 [4/5] | +5.82 ± 1.15 [5/5] |
| `stream32` | photo | −3.19 ± 0.21 [0/5] | +0.48 ± 0.50 [4/5] |  | −3.63 ± 0.87 [0/5] |
| `stream32` | sketch | −2.10 ± 0.79 [1/5] | −0.16 ± 0.74 [3/5] | −10.36 ± 1.23 [0/5] |  |
| `stream64` | art painting |  | +10.05 ± 0.79 [5/5] | +13.21 ± 1.08 [5/5] | +0.20 ± 0.55 [2/5] |
| `stream64` | cartoon | +0.03 ± 0.38 [3/5] |  | +1.76 ± 1.38 [4/5] | +5.53 ± 1.59 [4/5] |
| `stream64` | photo | −3.17 ± 0.40 [0/5] | +0.23 ± 0.90 [4/5] |  | −3.94 ± 0.65 [0/5] |
| `stream64` | sketch | −6.52 ± 0.78 [0/5] | −1.56 ± 0.46 [0/5] | −12.26 ± 0.65 [0/5] |  |
| `stream128` | art painting |  | +9.44 ± 0.64 [5/5] | +11.82 ± 0.82 [5/5] | −0.40 ± 0.69 [2/5] |
| `stream128` | cartoon | +0.59 ± 0.33 [4/5] |  | +2.55 ± 0.67 [5/5] | +6.17 ± 1.06 [5/5] |
| `stream128` | photo | −2.42 ± 1.05 [0/5] | +1.63 ± 1.73 [3/5] |  | −1.39 ± 1.09 [2/5] |
| `stream128` | sketch | −8.16 ± 0.44 [0/5] | −1.29 ± 0.56 [1/5] | −13.93 ± 0.29 [0/5] |  |

In domain and out of domain, averaged over the expert domains:

| expert epochs | architecture | in domain | out of domain | in domain − out of domain |
|---|---|---|---|---|
| 30 | `stream16` | 47.34 ± 0.44 | 17.91 ± 0.29 | +29.43 ± 0.32 [5/5] |
| 30 | `stream32` | 50.96 ± 0.46 | 19.72 ± 0.22 | +31.24 ± 0.59 [5/5] |
| 30 | `stream64` | 52.31 ± 0.26 | 20.11 ± 0.28 | +32.20 ± 0.41 [5/5] |
| 30 | `stream128` | 47.61 ± 0.46 | 19.13 ± 0.21 | +28.47 ± 0.63 [5/5] |
| 100 | `stream16` | 56.83 ± 0.28 | 20.35 ± 0.29 | +36.48 ± 0.05 [5/5] |
| 100 | `stream32` | 60.62 ± 0.33 | 22.45 ± 0.15 | +38.17 ± 0.34 [5/5] |
| 100 | `stream64` | 61.40 ± 0.19 | 22.26 ± 0.19 | +39.15 ± 0.12 [5/5] |
| 100 | `stream128` | 60.37 ± 0.36 | 22.34 ± 0.19 | +38.03 ± 0.35 [5/5] |

Out of its domain an expert is 36.48 to 39.15 points less accurate than in
it, and close to what answering the largest class would give. Of the 48
combinations of architecture, expert domain and other test domain at 100
epochs, 22 are above the majority-class rate of the test set, 12 of them
beyond 2.78 SE, and 18 are below it beyond 2.78 SE. What transfers is
specific to pairs of domains. The art painting expert is above the
majority-class rate on cartoon by 6.50 to 10.05 points and on photo by 10.02
to 13.21, on 5 of 5 seeds at every width, and the cartoon expert is above it
on sketch by 3.74 to 6.17. In the other direction little transfers: the
photo expert is below the majority-class rate on art painting and on sketch,
and the sketch expert scores 11.54 to 15.39 on photo, which is close to or
below chance.

At 30 epochs the photo expert scores 15.52 ± 0.00 on sketch at three of the
four widths. That is the share of one class in the sketch test set, 122 of
786 images, with no spread over seeds, which indicates that it gives the same
class to every sketch image. The predictions themselves were not read.

On the held-out target's test set, at 100 expert epochs:

| target | architecture | majority-class rate | expert 0 | expert 1 | expert 2 | expert picked by joint_val | bagging | bagging − picked expert | bagging − majority-class rate |
|---|---|---|---|---|---|---|---|---|---|
| art painting | `stream16` | 21.95 | 21.12 ± 1.03 | 18.68 ± 0.64 | 11.61 ± 0.54 | 20.29 ± 0.86 | 15.37 ± 1.05 | −4.93 ± 1.66 [0/5] | −6.59 ± 1.05 [0/5] |
| art painting | `stream32` | 21.95 | 22.24 ± 1.10 | 18.34 ± 0.93 | 18.29 ± 1.75 | 20.73 ± 1.17 | 22.44 ± 1.23 | +1.71 ± 2.04 [3/5] | +0.49 ± 1.23 [4/5] |
| art painting | `stream64` | 21.95 | 21.56 ± 1.26 | 18.44 ± 0.49 | 16.54 ± 1.56 | 18.98 ± 1.26 | 21.27 ± 1.77 | +2.29 ± 1.11 [4/5] | −0.68 ± 1.77 [2/5] |
| art painting | `stream128` | 21.95 | 19.85 ± 0.88 | 18.20 ± 2.18 | 13.37 ± 0.43 | 21.66 ± 0.70 | 15.56 ± 0.67 | −6.10 ± 1.26 [0/5] | −6.39 ± 0.67 [0/5] |
| cartoon | `stream16` | 19.40 | 24.01 ± 1.74 | 16.08 ± 1.53 | 16.12 ± 1.32 | 24.01 ± 1.74 | 19.06 ± 1.10 | −4.95 ± 1.64 [0/5] | −0.34 ± 1.10 [1/5] |
| cartoon | `stream32` | 19.40 | 28.53 ± 0.93 | 21.28 ± 1.81 | 18.34 ± 1.16 | 28.53 ± 0.93 | 25.50 ± 2.24 | −3.03 ± 1.93 [1/5] | +6.10 ± 2.24 [4/5] |
| cartoon | `stream64` | 19.40 | 28.66 ± 1.17 | 19.57 ± 1.58 | 17.91 ± 1.02 | 27.46 ± 2.21 | 24.73 ± 1.48 | −2.73 ± 2.62 [1/5] | +5.33 ± 1.48 [5/5] |
| cartoon | `stream128` | 19.40 | 26.99 ± 0.74 | 21.32 ± 2.42 | 19.28 ± 1.00 | 27.33 ± 0.75 | 26.52 ± 1.00 | −0.81 ± 0.73 [2/5] | +7.12 ± 1.00 [5/5] |
| photo | `stream16` | 25.75 | 36.71 ± 0.77 | 28.44 ± 1.51 | 11.38 ± 0.64 | 36.71 ± 0.77 | 31.62 ± 2.35 | −5.09 ± 1.81 [0/5] | +5.87 ± 2.35 [4/5] |
| photo | `stream32` | 25.75 | 37.25 ± 1.99 | 29.34 ± 0.73 | 15.03 ± 1.06 | 37.25 ± 1.99 | 34.31 ± 1.41 | −2.93 ± 2.96 [1/5] | +8.56 ± 1.41 [5/5] |
| photo | `stream64` | 25.75 | 35.21 ± 1.89 | 30.24 ± 1.29 | 15.15 ± 1.77 | 35.21 ± 1.89 | 34.97 ± 0.83 | −0.24 ± 1.15 [2/5] | +9.22 ± 0.83 [5/5] |
| photo | `stream128` | 25.75 | 35.87 ± 1.64 | 29.76 ± 1.88 | 12.16 ± 0.72 | 35.87 ± 1.64 | 32.69 ± 1.79 | −3.17 ± 2.36 [2/5] | +6.95 ± 1.79 [5/5] |
| sketch | `stream16` | 20.74 | 19.01 ± 0.37 | 21.93 ± 2.34 | 19.52 ± 2.55 | 23.74 ± 1.65 | 23.36 ± 2.75 | −0.38 ± 2.01 [2/5] | +2.62 ± 2.75 [3/5] |
| sketch | `stream32` | 20.74 | 19.06 ± 0.87 | 24.17 ± 3.04 | 18.04 ± 1.54 | 25.70 ± 1.83 | 23.49 ± 2.43 | −2.21 ± 0.64 [0/5] | +2.75 ± 2.43 [3/5] |
| sketch | `stream64` | 20.74 | 19.01 ± 0.40 | 29.47 ± 0.96 | 18.37 ± 2.08 | 29.47 ± 0.96 | 27.40 ± 1.30 | −2.06 ± 1.19 [0/5] | +6.67 ± 1.30 [5/5] |
| sketch | `stream128` | 20.74 | 18.78 ± 1.08 | 26.95 ± 0.70 | 22.72 ± 2.94 | 27.18 ± 0.57 | 28.04 ± 1.19 | +0.87 ± 1.26 [3/5] | +7.30 ± 1.19 [5/5] |

At 30 expert epochs:

| target | architecture | majority-class rate | expert 0 | expert 1 | expert 2 | expert picked by joint_val | bagging | bagging − picked expert | bagging − majority-class rate |
|---|---|---|---|---|---|---|---|---|---|
| art painting | `stream16` | 21.95 | 21.17 ± 1.59 | 15.95 ± 0.63 | 11.61 ± 0.55 | 21.17 ± 1.59 | 15.66 ± 0.64 | −5.51 ± 1.11 [0/5] | −6.29 ± 0.64 [0/5] |
| art painting | `stream32` | 21.95 | 23.41 ± 1.94 | 17.80 ± 0.53 | 13.12 ± 0.64 | 22.63 ± 1.96 | 17.71 ± 1.70 | −4.93 ± 2.50 [1/5] | −4.24 ± 1.70 [0/5] |
| art painting | `stream64` | 21.95 | 21.76 ± 1.43 | 19.46 ± 0.38 | 12.98 ± 0.51 | 20.34 ± 0.97 | 18.20 ± 1.67 | −2.15 ± 2.26 [1/5] | −3.76 ± 1.67 [1/5] |
| art painting | `stream128` | 21.95 | 19.66 ± 0.89 | 17.41 ± 1.15 | 10.78 ± 0.90 | 18.54 ± 1.20 | 16.24 ± 0.20 | −2.29 ± 1.31 [1/5] | −5.71 ± 0.20 [0/5] |
| cartoon | `stream16` | 19.40 | 21.71 ± 1.94 | 12.24 ± 0.98 | 14.12 ± 1.12 | 21.71 ± 1.94 | 17.14 ± 1.08 | −4.56 ± 1.90 [1/5] | −2.26 ± 1.08 [1/5] |
| cartoon | `stream32` | 19.40 | 29.55 ± 1.72 | 14.58 ± 2.38 | 15.14 ± 2.14 | 29.55 ± 1.72 | 19.28 ± 0.86 | −10.28 ± 1.69 [0/5] | −0.13 ± 0.86 [2/5] |
| cartoon | `stream64` | 19.40 | 30.41 ± 1.94 | 14.24 ± 1.70 | 14.84 ± 1.26 | 30.41 ± 1.94 | 18.25 ± 1.32 | −12.15 ± 2.30 [0/5] | −1.15 ± 1.32 [1/5] |
| cartoon | `stream128` | 19.40 | 27.80 ± 2.04 | 15.18 ± 1.21 | 16.12 ± 0.88 | 27.80 ± 2.04 | 20.90 ± 1.25 | −6.91 ± 2.76 [1/5] | +1.49 ± 1.25 [3/5] |
| photo | `stream16` | 25.75 | 31.44 ± 1.32 | 25.45 ± 1.15 | 11.92 ± 0.65 | 31.44 ± 1.32 | 24.85 ± 1.69 | −6.59 ± 1.37 [0/5] | −0.90 ± 1.69 [3/5] |
| photo | `stream32` | 25.75 | 34.25 ± 0.76 | 28.74 ± 1.60 | 12.40 ± 0.41 | 34.73 ± 0.53 | 28.08 ± 2.18 | −6.65 ± 2.54 [1/5] | +2.34 ± 2.18 [4/5] |
| photo | `stream64` | 25.75 | 33.89 ± 0.84 | 30.54 ± 1.48 | 12.57 ± 0.91 | 33.83 ± 0.87 | 30.78 ± 2.12 | −3.05 ± 1.79 [1/5] | +5.03 ± 2.12 [4/5] |
| photo | `stream128` | 25.75 | 29.64 ± 0.63 | 31.32 ± 1.43 | 10.78 ± 0.41 | 31.74 ± 1.33 | 30.30 ± 1.98 | −1.44 ± 1.05 [1/5] | +4.55 ± 1.98 [4/5] |
| sketch | `stream16` | 20.74 | 19.13 ± 0.08 | 15.95 ± 3.30 | 15.52 ± 0.00 | 21.04 ± 1.27 | 16.44 ± 0.75 | −4.61 ± 0.54 [0/5] | −4.30 ± 0.75 [0/5] |
| sketch | `stream32` | 20.74 | 17.94 ± 1.08 | 13.69 ± 1.91 | 15.52 ± 0.00 | 19.19 ± 0.19 | 19.57 ± 1.92 | +0.38 ± 1.97 [3/5] | −1.17 ± 1.92 [2/5] |
| sketch | `stream64` | 20.74 | 19.03 ± 0.06 | 21.32 ± 1.85 | 15.52 ± 0.00 | 22.06 ± 1.43 | 23.28 ± 2.39 | +1.22 ± 1.10 [4/5] | +2.54 ± 2.39 [3/5] |
| sketch | `stream128` | 20.74 | 18.80 ± 0.31 | 16.46 ± 2.20 | 15.52 ± 0.00 | 19.80 ± 1.11 | 21.65 ± 2.21 | +1.86 ± 1.69 [3/5] | +0.92 ± 2.21 [3/5] |

Which expert has the highest joint_val accuracy on the target, per seed, at
100 expert epochs:

| target | `stream16` | `stream32` | `stream64` | `stream128` |
|---|---|---|---|---|
| art painting | 1 1 0 0 1 | 1 0 0 1 0 | 1 1 1 0 0 | 1 1 0 1 0 |
| cartoon | 0 0 0 0 0 | 0 0 0 0 0 | 2 0 0 0 0 | 1 0 0 0 0 |
| photo | 0 0 0 0 0 | 0 0 0 0 0 | 0 0 0 0 0 | 0 0 0 0 0 |
| sketch | 1 2 0 1 1 | 1 1 2 1 1 | 1 1 1 1 1 | 1 1 2 2 1 |

On the held-out target the experts are weak. At 100 epochs bagging is above
the target's majority-class rate beyond 2.78 SE in 7 of the 16 combinations
of target and architecture and below it beyond 2.78 SE in 2, both on art
painting. On art painting the three experts score between 11.61 and 22.24, against a
majority-class rate of 21.95. On the other three targets one expert carries the result: the art
painting expert on cartoon and on photo, and the cartoon expert on sketch.
Bagging is not above the expert picked by joint_val beyond 2.78 SE in any of
the 16 combinations, and it is below it beyond 2.78 SE in 5.

### Stream width and expert epochs

100 expert epochs minus 30:

| architecture | in domain | out of domain | bagging on the held-out target |
|---|---|---|---|
| `stream16` | +9.49 ± 0.34 [5/5] | +2.44 ± 0.20 [5/5] | +3.83 ± 1.24 [5/5] |
| `stream32` | +9.66 ± 0.47 [5/5] | +2.73 ± 0.27 [5/5] | +5.28 ± 0.96 [5/5] |
| `stream64` | +9.10 ± 0.33 [5/5] | +2.15 ± 0.10 [5/5] | +4.47 ± 0.92 [5/5] |
| `stream128` | +12.77 ± 0.70 [5/5] | +3.21 ± 0.39 [5/5] | +3.43 ± 0.70 [5/5] |

| expert and test domain | `stream16` | `stream32` | `stream64` | `stream128` |
|---|---|---|---|---|
| art painting | +3.04 ± 0.39 [5/5] | +1.40 ± 0.71 [4/5] | +1.54 ± 0.75 [4/5] | +2.23 ± 0.93 [5/5] |
| cartoon | +9.99 ± 0.61 [5/5] | +9.32 ± 0.55 [5/5] | +6.72 ± 0.79 [5/5] | +8.27 ± 1.36 [5/5] |
| photo | +4.91 ± 0.91 [5/5] | +5.83 ± 0.63 [5/5] | +6.03 ± 1.18 [5/5] | +7.96 ± 0.81 [5/5] |
| sketch | +20.01 ± 1.28 [5/5] | +22.09 ± 1.47 [5/5] | +22.09 ± 1.46 [5/5] | +32.60 ± 1.18 [5/5] |

Each width minus `stream16`:

| expert epochs | architecture | in domain | out of domain | bagging on the held-out target |
|---|---|---|---|---|
| 30 | `stream32` | +3.62 ± 0.33 [5/5] | +1.81 ± 0.37 [5/5] | +2.64 ± 1.52 [5/5] |
| 30 | `stream64` | +4.97 ± 0.25 [5/5] | +2.20 ± 0.48 [5/5] | +4.10 ± 1.44 [5/5] |
| 30 | `stream128` | +0.27 ± 0.19 [4/5] | +1.22 ± 0.42 [5/5] | +3.75 ± 1.32 [5/5] |
| 100 | `stream32` | +3.79 ± 0.29 [5/5] | +2.10 ± 0.22 [5/5] | +4.08 ± 1.07 [5/5] |
| 100 | `stream64` | +4.58 ± 0.22 [5/5] | +1.91 ± 0.36 [5/5] | +4.74 ± 0.99 [5/5] |
| 100 | `stream128` | +3.55 ± 0.45 [5/5] | +1.99 ± 0.28 [5/5] | +3.35 ± 1.30 [5/5] |

Each width minus the next narrower one:

| expert epochs | architectures | in domain | out of domain | bagging on the held-out target |
|---|---|---|---|---|
| 30 | `stream32` − `stream16` | +3.62 ± 0.33 [5/5] | +1.81 ± 0.37 [5/5] | +2.64 ± 1.52 [5/5] |
| 30 | `stream64` − `stream32` | +1.35 ± 0.35 [5/5] | +0.39 ± 0.42 [3/5] | +1.47 ± 1.29 [3/5] |
| 30 | `stream128` − `stream64` | −4.70 ± 0.24 [0/5] | −0.97 ± 0.25 [0/5] | −0.35 ± 0.70 [3/5] |
| 100 | `stream32` − `stream16` | +3.79 ± 0.29 [5/5] | +2.10 ± 0.22 [5/5] | +4.08 ± 1.07 [5/5] |
| 100 | `stream64` − `stream32` | +0.79 ± 0.18 [5/5] | −0.19 ± 0.25 [2/5] | +0.66 ± 0.49 [3/5] |
| 100 | `stream128` − `stream64` | −1.03 ± 0.50 [1/5] | +0.09 ± 0.36 [4/5] | −1.39 ± 0.78 [1/5] |

`stream128` minus `stream16`, each expert on its own domain:

| expert and test domain | 30 expert epochs | 100 expert epochs |
|---|---|---|
| art painting | +0.15 ± 0.86 [3/5] | −0.67 ± 0.58 [1/5] |
| cartoon | +6.52 ± 0.93 [5/5] | +4.80 ± 0.92 [5/5] |
| photo | −1.92 ± 0.62 [1/5] | +1.14 ± 1.29 [2/5] |
| sketch | −3.68 ± 1.05 [0/5] | +8.91 ± 1.28 [5/5] |

Bagging on the held-out target, averaged over the four targets:

| expert epochs | `stream16` | `stream32` | `stream64` | `stream128` |
|---|---|---|---|---|
| 30 | 18.52 ± 0.68 | 21.16 ± 1.04 | 22.63 ± 0.89 | 22.27 ± 0.69 |
| 100 | 22.35 ± 1.11 | 26.43 ± 0.27 | 27.09 ± 0.35 | 25.71 ± 0.71 |

Longer training helps at every width. From 30 to 100 epochs accuracy in
domain rises by 9.10 to 12.77 points, out of domain by 2.15 to 3.21, and
bagging on the held-out target by 3.43 to 5.28, each on 5 of 5 seeds and
beyond 2.78 SE. The gain in domain is uneven: 20.01 to 32.60 points for the
sketch expert and 1.40 to 3.04 for the art painting expert, where it is
established only at `stream16`.

Width helps from `stream16` to `stream32` and little after that. At 100
epochs `stream32` is 3.79 ± 0.29 above `stream16` in domain and 2.10 ± 0.22
out of domain, `stream64` adds 0.79 ± 0.18 in domain and nothing established
out of domain, and `stream128` is not above `stream64` on any of the three
measures. At 30 epochs `stream128` is 4.70 ± 0.24 below `stream64` in domain,
on 5 of 5 seeds, so the widest expert is the one that most needs the longer
training. The effect of width also depends on the domain: from `stream16` to
`stream128` at 100 epochs the sketch expert gains 8.91 ± 1.28 and the cartoon
expert 4.80 ± 0.92, while the art painting and photo experts do not change
beyond 2.78 SE. Bagging on the held-out target rises from 22.35 ± 1.11 at
`stream16` to 26.43 ± 0.27 at `stream32` and 27.09 ± 0.35 at `stream64`.

### Bagging against the in-domain expert on a source test set

On a source domain's test set one expert is in its own domain and two are
not. Bagging, and bagging minus the in-domain expert, averaged over the three
targets that have the domain as a source:

| test domain | expert epochs | `stream16` bagging | `stream16` bagging − in-domain expert | `stream32` bagging | `stream32` bagging − in-domain expert | `stream64` bagging | `stream64` bagging − in-domain expert | `stream128` bagging | `stream128` bagging − in-domain expert |
|---|---|---|---|---|---|---|---|---|---|
| art painting | 30 | 23.32 ± 1.00 | −10.81 ± 0.83 [0/5] | 24.52 ± 1.17 | −11.35 ± 1.21 [0/5] | 25.07 ± 0.69 | −11.20 ± 1.09 [0/5] | 24.75 ± 0.61 | −9.53 ± 1.23 [0/5] |
| art painting | 100 | 24.65 ± 1.04 | −12.52 ± 0.84 [0/5] | 31.89 ± 0.20 | −5.38 ± 0.49 [0/5] | 30.78 ± 0.55 | −7.04 ± 0.84 [0/5] | 29.32 ± 0.29 | −7.19 ± 0.34 [0/5] |
| cartoon | 30 | 38.89 ± 1.18 | −13.72 ± 0.65 [0/5] | 44.92 ± 0.83 | −13.25 ± 0.73 [0/5] | 47.36 ± 1.01 | −14.31 ± 1.19 [0/5] | 46.27 ± 1.19 | −12.86 ± 1.31 [0/5] |
| cartoon | 100 | 46.70 ± 0.96 | −15.91 ± 1.02 [0/5] | 50.58 ± 1.82 | −16.92 ± 1.91 [0/5] | 49.68 ± 1.39 | −18.72 ± 1.01 [0/5] | 48.53 ± 1.16 | −18.88 ± 1.70 [0/5] |
| photo | 30 | 43.91 ± 0.50 | −10.72 ± 0.29 [0/5] | 46.65 ± 0.33 | −9.12 ± 0.74 [0/5] | 46.75 ± 1.01 | −9.30 ± 0.66 [0/5] | 44.77 ± 0.46 | −7.94 ± 0.61 [0/5] |
| photo | 100 | 47.35 ± 1.74 | −12.20 ± 1.32 [0/5] | 49.66 ± 1.19 | −11.94 ± 0.98 [0/5] | 49.00 ± 0.96 | −13.07 ± 1.06 [0/5] | 48.18 ± 0.32 | −12.50 ± 0.93 [0/5] |
| sketch | 30 | 31.43 ± 2.01 | −16.55 ± 0.43 [0/5] | 40.61 ± 2.86 | −13.41 ± 2.28 [0/5] | 38.03 ± 2.10 | −17.20 ± 1.91 [0/5] | 28.70 ± 2.14 | −15.60 ± 1.99 [0/5] |
| sketch | 100 | 47.88 ± 1.05 | −20.11 ± 1.18 [0/5] | 49.43 ± 3.78 | −26.68 ± 4.14 [0/5] | 50.38 ± 1.36 | −26.94 ± 1.51 [0/5] | 50.53 ± 1.33 | −26.37 ± 1.40 [0/5] |

Bagging is worse than the in-domain expert alone, everywhere. Over the 48
combinations of target, source test set and architecture, the difference is
below zero in all 48 at both numbers of expert epochs, beyond 2.78 SE in all
48 at 30 epochs and in 45 at 100. At 100 epochs the averaged loss is between
5.38 and 26.94 points, and it is largest on sketch, where the in-domain
expert is strongest. The two experts that do not know the domain outvote the
one that does.

### The classifier on the held-out target

Each row is one target, architecture and classifier. The single expert's
columns are classifiers that read one expert:

| target | architecture | classifier | majority-class rate | expert 0 | expert 1 | expert 2 | single picked by joint_val | all three | all three − picked single | all three − majority-class rate |
|---|---|---|---|---|---|---|---|---|---|---|
| art painting | `stream16` | linear | 21.95 | 23.71 ± 0.94 | 19.61 ± 1.11 | 22.78 ± 1.33 | 22.39 ± 1.42 | 22.93 ± 1.16 | +0.54 ± 2.15 [2/5] | +0.98 ± 1.16 [3/5] |
| art painting | `stream16` | mlp | 21.95 | 24.68 ± 1.00 | 19.90 ± 0.67 | 24.24 ± 1.08 | 25.07 ± 0.93 | 22.68 ± 0.90 | −2.39 ± 0.33 [0/5] | +0.73 ± 0.90 [3/5] |
| art painting | `stream64` | linear | 21.95 | 20.05 ± 1.34 | 20.24 ± 0.88 | 24.54 ± 1.64 | 23.85 ± 1.52 | 21.56 ± 1.15 | −2.29 ± 1.19 [1/5] | −0.39 ± 1.15 [3/5] |
| art painting | `stream64` | mlp | 21.95 | 20.29 ± 0.73 | 21.37 ± 0.61 | 22.54 ± 1.06 | 21.61 ± 0.57 | 20.68 ± 0.43 | −0.93 ± 0.87 [2/5] | −1.27 ± 0.43 [0/5] |
| cartoon | `stream16` | linear | 19.40 | 21.32 ± 2.10 | 21.41 ± 2.16 | 14.58 ± 0.72 | 24.22 ± 1.99 | 21.54 ± 1.37 | −2.69 ± 1.63 [2/5] | +2.13 ± 1.37 [3/5] |
| cartoon | `stream16` | mlp | 19.40 | 23.71 ± 1.16 | 23.20 ± 2.13 | 17.91 ± 1.00 | 25.63 ± 1.39 | 24.86 ± 1.28 | −0.77 ± 2.60 [2/5] | +5.46 ± 1.28 [5/5] |
| cartoon | `stream64` | linear | 19.40 | 26.44 ± 1.18 | 25.80 ± 2.01 | 19.91 ± 0.82 | 27.55 ± 1.39 | 26.18 ± 0.88 | −1.36 ± 2.14 [2/5] | +6.78 ± 0.88 [5/5] |
| cartoon | `stream64` | mlp | 19.40 | 29.42 ± 0.60 | 27.55 ± 1.61 | 23.16 ± 0.48 | 30.02 ± 0.68 | 30.83 ± 1.07 | +0.81 ± 0.46 [3/5] | +11.43 ± 1.07 [5/5] |
| photo | `stream16` | linear | 25.75 | 34.91 ± 1.94 | 27.54 ± 1.55 | 19.88 ± 1.88 | 34.91 ± 1.94 | 35.81 ± 0.86 | +0.90 ± 1.97 [3/5] | +10.06 ± 0.86 [5/5] |
| photo | `stream16` | mlp | 25.75 | 37.31 ± 0.95 | 32.04 ± 0.84 | 27.31 ± 1.67 | 37.31 ± 0.95 | 38.62 ± 1.05 | +1.32 ± 1.27 [4/5] | +12.87 ± 1.05 [5/5] |
| photo | `stream64` | linear | 25.75 | 37.13 ± 1.35 | 31.02 ± 1.96 | 25.15 ± 2.74 | 37.13 ± 1.35 | 38.02 ± 0.75 | +0.90 ± 0.63 [4/5] | +12.28 ± 0.75 [5/5] |
| photo | `stream64` | mlp | 25.75 | 35.99 ± 0.67 | 32.99 ± 0.83 | 30.06 ± 1.36 | 35.51 ± 0.64 | 38.98 ± 1.00 | +3.47 ± 0.49 [5/5] | +13.23 ± 1.00 [5/5] |
| sketch | `stream16` | linear | 20.74 | 19.34 ± 1.85 | 22.29 ± 1.86 | 21.40 ± 0.68 | 23.79 ± 1.29 | 23.41 ± 2.26 | −0.38 ± 3.09 [2/5] | +2.67 ± 2.26 [3/5] |
| sketch | `stream16` | mlp | 20.74 | 19.59 ± 1.12 | 23.36 ± 2.78 | 22.26 ± 1.58 | 26.56 ± 1.15 | 20.36 ± 2.90 | −6.21 ± 2.29 [1/5] | −0.38 ± 2.90 [2/5] |
| sketch | `stream64` | linear | 20.74 | 19.08 ± 2.40 | 30.92 ± 0.86 | 17.84 ± 2.62 | 30.92 ± 0.86 | 28.45 ± 1.37 | −2.47 ± 0.96 [1/5] | +7.71 ± 1.37 [5/5] |
| sketch | `stream64` | mlp | 20.74 | 22.44 ± 1.91 | 29.82 ± 0.65 | 16.06 ± 2.99 | 29.72 ± 0.65 | 29.19 ± 1.78 | −0.53 ± 1.49 [3/5] | +8.45 ± 1.78 [5/5] |

All three minus each single expert:

| target | architecture | classifier | − expert 0 | − expert 1 | − expert 2 | − mean of the three singles |
|---|---|---|---|---|---|---|
| art painting | `stream16` | linear | −0.78 ± 1.36 [2/5] | +3.32 ± 1.73 [4/5] | +0.15 ± 0.66 [2/5] | +0.89 ± 0.92 [3/5] |
| art painting | `stream16` | mlp | −2.00 ± 0.96 [1/5] | +2.78 ± 1.24 [4/5] | −1.56 ± 0.97 [1/5] | −0.26 ± 0.78 [3/5] |
| art painting | `stream64` | linear | +1.51 ± 1.55 [2/5] | +1.32 ± 1.74 [3/5] | −2.98 ± 1.82 [1/5] | −0.05 ± 1.17 [3/5] |
| art painting | `stream64` | mlp | +0.39 ± 0.73 [3/5] | −0.68 ± 0.81 [2/5] | −1.85 ± 1.17 [1/5] | −0.72 ± 0.55 [2/5] |
| cartoon | `stream16` | linear | +0.21 ± 2.26 [3/5] | +0.13 ± 1.77 [3/5] | +6.95 ± 0.80 [5/5] | +2.43 ± 0.65 [5/5] |
| cartoon | `stream16` | mlp | +1.15 ± 1.95 [3/5] | +1.66 ± 2.52 [4/5] | +6.95 ± 1.69 [5/5] | +3.26 ± 1.45 [5/5] |
| cartoon | `stream64` | linear | −0.26 ± 1.48 [2/5] | +0.38 ± 2.30 [3/5] | +6.27 ± 0.68 [5/5] | +2.13 ± 0.93 [4/5] |
| cartoon | `stream64` | mlp | +1.41 ± 0.91 [3/5] | +3.28 ± 1.03 [5/5] | +7.68 ± 1.13 [5/5] | +4.12 ± 0.66 [5/5] |
| photo | `stream16` | linear | +0.90 ± 1.97 [3/5] | +8.26 ± 1.20 [5/5] | +15.93 ± 2.39 [5/5] | +8.36 ± 1.19 [5/5] |
| photo | `stream16` | mlp | +1.32 ± 1.27 [4/5] | +6.59 ± 1.12 [5/5] | +11.32 ± 0.93 [5/5] | +6.41 ± 0.72 [5/5] |
| photo | `stream64` | linear | +0.90 ± 0.63 [4/5] | +7.01 ± 1.88 [5/5] | +12.87 ± 2.87 [5/5] | +6.93 ± 0.72 [5/5] |
| photo | `stream64` | mlp | +2.99 ± 0.76 [5/5] | +5.99 ± 1.50 [5/5] | +8.92 ± 1.86 [5/5] | +5.97 ± 1.29 [5/5] |
| sketch | `stream16` | linear | +4.07 ± 2.46 [4/5] | +1.12 ± 3.20 [3/5] | +2.01 ± 2.06 [3/5] | +2.40 ± 2.30 [3/5] |
| sketch | `stream16` | mlp | +0.76 ± 3.52 [3/5] | −3.00 ± 2.65 [2/5] | −1.91 ± 2.41 [2/5] | −1.38 ± 2.28 [2/5] |
| sketch | `stream64` | linear | +9.36 ± 2.48 [5/5] | −2.47 ± 0.96 [1/5] | +10.61 ± 2.36 [5/5] | +5.84 ± 1.27 [5/5] |
| sketch | `stream64` | mlp | +6.74 ± 2.74 [5/5] | −0.64 ± 1.48 [3/5] | +13.13 ± 2.11 [5/5] | +6.41 ± 1.50 [5/5] |

Which single expert is picked by joint_val, per seed:

| target | `stream16`, linear | `stream16`, mlp | `stream64`, linear | `stream64`, mlp |
|---|---|---|---|---|
| art painting | 0 1 1 2 1 | 2 0 1 0 2 | 2 1 0 1 2 | 1 1 1 1 2 |
| cartoon | 1 0 0 1 0 | 0 0 0 1 0 | 1 2 0 1 0 | 1 1 0 0 0 |
| photo | 0 0 0 0 0 | 0 0 0 0 0 | 0 0 0 0 0 | 0 0 0 1 0 |
| sketch | 1 0 2 1 2 | 1 2 0 1 2 | 1 1 1 1 1 | 1 0 1 1 1 |

Averaged over the four targets:

| architecture | classifier | single picked by joint_val | all three | all three − picked single |
|---|---|---|---|---|
| `stream16` | linear | 26.33 ± 0.97 | 25.92 ± 0.64 | −0.41 ± 1.15 [2/5] |
| `stream16` | mlp | 28.64 ± 0.71 | 26.63 ± 0.95 | −2.01 ± 0.77 [0/5] |
| `stream64` | linear | 29.86 ± 0.87 | 28.55 ± 0.45 | −1.31 ± 0.62 [1/5] |
| `stream64` | mlp | 29.22 ± 0.30 | 29.92 ± 0.58 | +0.71 ± 0.39 [4/5] |

On the held-out target a classifier that reads all three experts is not more
accurate than one that reads the single expert picked by joint_val. Averaged
over the four targets the difference is −0.41 ± 1.15 (linear) and −2.01 ±
0.77 (MLP) at `stream16`, and −1.31 ± 0.62 (linear) and +0.71 ± 0.39 (MLP) at
`stream64`. None of the four is beyond 2.78 SE. Of the 16 combinations of
target, architecture and classifier, 6 are above zero and 10 are not; one is
above zero beyond 2.78 SE (photo, `stream64`, MLP, +3.47 ± 0.49 on 5 of 5
seeds) and one below (art painting, `stream16`, MLP, −2.39 ± 0.33 on 0 of 5
seeds).

Reading all three is, however, better than reading an arbitrary single
expert. Of the 48 differences between all three and one single expert, 37
are above zero, 17 beyond 2.78 SE, and none is below zero beyond 2.78 SE.
Against the mean of the three singles, all three is ahead on 5 of 5 seeds on
photo at both widths and with both classifiers, by 5.97 to 8.36 points. The
classifier on all three therefore reaches the level of the best single
expert without being told which expert that is, whereas the picked single
uses the target's joint_val labels to choose it. It does not go above that
level.

The level itself is low. On art painting the classifier on all three is
within 2.78 SE of the majority-class rate in three of four cases and below
it in the fourth (−1.27 ± 0.43). It is clearly above the majority-class rate
on photo, by 10.06 to 13.23 points, and on cartoon and sketch at `stream64`,
by 6.78 to 11.43.

### The classifier on the source domains

Averaged over the three targets that have the test domain as a source. The
out-of-domain column is the mean of the two classifiers that read an expert
trained on another domain:

| test domain | architecture | classifier | majority-class rate | an out-of-domain expert | the in-domain expert | all three | all three − in-domain expert | all three − an out-of-domain expert |
|---|---|---|---|---|---|---|---|---|
| art painting | `stream16` | linear | 21.95 | 23.32 ± 0.52 | 32.62 ± 0.83 | 29.28 ± 0.70 | −3.33 ± 0.51 [0/5] | +5.97 ± 0.69 [5/5] |
| art painting | `stream16` | mlp | 21.95 | 25.87 ± 0.31 | 34.21 ± 0.41 | 32.60 ± 0.46 | −1.61 ± 0.39 [0/5] | +6.73 ± 0.75 [5/5] |
| art painting | `stream64` | linear | 21.95 | 25.47 ± 0.11 | 35.53 ± 0.67 | 31.98 ± 0.56 | −3.54 ± 0.59 [0/5] | +6.51 ± 0.48 [5/5] |
| art painting | `stream64` | mlp | 21.95 | 28.74 ± 0.38 | 35.40 ± 0.34 | 34.42 ± 0.66 | −0.98 ± 0.48 [1/5] | +5.68 ± 0.71 [5/5] |
| cartoon | `stream16` | linear | 19.40 | 29.48 ± 0.74 | 59.05 ± 0.88 | 55.37 ± 0.52 | −3.68 ± 0.85 [0/5] | +25.88 ± 1.05 [5/5] |
| cartoon | `stream16` | mlp | 19.40 | 40.57 ± 0.28 | 60.71 ± 1.25 | 61.24 ± 0.67 | +0.53 ± 0.62 [2/5] | +20.67 ± 0.56 [5/5] |
| cartoon | `stream64` | linear | 19.40 | 38.09 ± 0.29 | 65.37 ± 0.57 | 62.54 ± 0.28 | −2.83 ± 0.52 [0/5] | +24.46 ± 0.34 [5/5] |
| cartoon | `stream64` | mlp | 19.40 | 46.70 ± 0.31 | 66.85 ± 0.17 | 66.14 ± 0.33 | −0.71 ± 0.33 [1/5] | +19.45 ± 0.58 [5/5] |
| photo | `stream16` | linear | 25.75 | 31.17 ± 0.65 | 53.63 ± 1.02 | 52.12 ± 0.39 | −1.52 ± 0.81 [1/5] | +20.95 ± 0.80 [5/5] |
| photo | `stream16` | mlp | 25.75 | 39.16 ± 0.44 | 55.75 ± 0.52 | 56.39 ± 0.61 | +0.64 ± 0.64 [3/5] | +17.23 ± 0.22 [5/5] |
| photo | `stream64` | linear | 25.75 | 36.98 ± 0.47 | 60.26 ± 0.49 | 59.84 ± 0.62 | −0.42 ± 0.36 [2/5] | +22.86 ± 0.90 [5/5] |
| photo | `stream64` | mlp | 25.75 | 44.52 ± 0.55 | 61.58 ± 0.43 | 61.82 ± 0.51 | +0.24 ± 0.49 [2/5] | +17.30 ± 0.88 [5/5] |
| sketch | `stream16` | linear | 20.74 | 28.48 ± 0.92 | 64.22 ± 1.18 | 65.06 ± 1.09 | +0.84 ± 0.61 [4/5] | +36.58 ± 1.65 [5/5] |
| sketch | `stream16` | mlp | 20.74 | 37.94 ± 0.67 | 69.70 ± 0.97 | 70.08 ± 1.02 | +0.37 ± 0.32 [3/5] | +32.14 ± 1.52 [5/5] |
| sketch | `stream64` | linear | 20.74 | 35.77 ± 0.57 | 78.17 ± 0.26 | 78.08 ± 0.32 | −0.08 ± 0.52 [2/5] | +42.32 ± 0.53 [5/5] |
| sketch | `stream64` | mlp | 20.74 | 43.49 ± 0.46 | 79.60 ± 0.21 | 79.02 ± 0.24 | −0.58 ± 0.19 [1/5] | +35.53 ± 0.61 [5/5] |

All three minus the in-domain expert for each target and source test set:

| target | test domain | `stream16`, linear | `stream16`, mlp | `stream64`, linear | `stream64`, mlp |
|---|---|---|---|---|---|
| art painting | cartoon | −5.76 ± 1.40 [0/5] | +0.98 ± 0.66 [3/5] | −3.45 ± 1.18 [1/5] | −0.55 ± 1.00 [3/5] |
| art painting | photo | −0.84 ± 1.94 [2/5] | +0.12 ± 0.94 [2/5] | −0.48 ± 0.56 [2/5] | +0.60 ± 1.15 [3/5] |
| art painting | sketch | +1.04 ± 0.88 [4/5] | +1.20 ± 0.76 [4/5] | +0.08 ± 1.04 [3/5] | −0.76 ± 0.25 [0/5] |
| cartoon | art painting | −1.85 ± 1.80 [2/5] | −0.10 ± 1.40 [2/5] | −2.49 ± 1.38 [1/5] | −1.41 ± 0.46 [0/5] |
| cartoon | photo | −1.20 ± 1.31 [2/5] | +0.90 ± 1.22 [4/5] | −0.42 ± 0.57 [1/5] | +0.72 ± 0.47 [3/5] |
| cartoon | sketch | +1.04 ± 1.24 [3/5] | +0.05 ± 0.30 [3/5] | +0.38 ± 0.36 [3/5] | −0.53 ± 0.53 [2/5] |
| photo | art painting | −2.10 ± 0.81 [0/5] | −0.59 ± 0.74 [2/5] | −3.61 ± 1.54 [1/5] | +1.32 ± 1.38 [3/5] |
| photo | cartoon | −3.88 ± 1.55 [1/5] | +1.36 ± 1.49 [3/5] | −4.43 ± 0.86 [0/5] | −0.77 ± 0.59 [1/5] |
| photo | sketch | +0.43 ± 1.04 [4/5] | −0.13 ± 0.57 [2/5] | −0.71 ± 0.82 [2/5] | −0.43 ± 0.58 [2/5] |
| sketch | art painting | −6.05 ± 1.29 [0/5] | −4.15 ± 1.24 [0/5] | −4.54 ± 0.54 [0/5] | −2.83 ± 1.06 [1/5] |
| sketch | cartoon | −1.41 ± 0.46 [0/5] | −0.77 ± 0.57 [1/5] | −0.60 ± 0.67 [2/5] | −0.81 ± 0.72 [1/5] |
| sketch | photo | −2.51 ± 1.22 [1/5] | +0.90 ± 1.73 [3/5] | −0.36 ± 0.95 [2/5] | −0.60 ± 1.02 [2/5] |

Averaged over the twelve pairs of target and source:

| architecture | classifier | the in-domain expert | all three | all three − in-domain expert |
|---|---|---|---|---|
| `stream16` | linear | 52.38 ± 0.45 | 50.46 ± 0.38 | −1.92 ± 0.50 [0/5] |
| `stream16` | mlp | 55.09 ± 0.22 | 55.08 ± 0.28 | −0.02 ± 0.28 [3/5] |
| `stream64` | linear | 59.83 ± 0.22 | 58.11 ± 0.13 | −1.72 ± 0.26 [0/5] |
| `stream64` | mlp | 60.86 ± 0.05 | 60.35 ± 0.11 | −0.51 ± 0.09 [0/5] |

On the source domains a classifier that reads all three experts is not more
accurate than one that reads the in-domain expert. Averaged over the twelve
pairs, the linear classifier on all three is 1.92 ± 0.50 below at `stream16`
and 1.72 ± 0.26 below at `stream64`, on 0 of 5 seeds above zero and beyond
2.78 SE in both. The MLP on all three is level at `stream16` (−0.02 ± 0.28)
and 0.51 ± 0.09 below at `stream64`, the latter beyond 2.78 SE. Of the 48
differences for single pairs of target and source, none is above zero beyond
2.78 SE, and 9 are below it beyond 2.78 SE. By test domain, no difference is
above zero beyond 2.78 SE either.

The classifier on all three is far above a classifier on an out-of-domain
expert: by 5.68 to 6.73 points on art painting and by 17.23 to 42.32 on the
other three domains, on 5 of 5 seeds in every row. So the three streams
together identify the image well enough to do what the in-domain expert
does, and the other two experts add nothing to it.

### The width hypothesis

The hypothesis was that a narrow stream forces each expert to discard
information that another expert keeps, so that the advantage of reading all
three would be larger at `stream16` than at `stream64`. The advantage is all
three minus the picked single on the held-out target, and all three minus
the in-domain expert on the source test sets:

| classifier | test sets | advantage at `stream16` | advantage at `stream64` | `stream16` − `stream64` |
|---|---|---|---|---|
| linear | held-out target, four targets | −0.41 ± 1.15 [2/5] | −1.31 ± 0.62 [1/5] | +0.90 ± 1.39 [3/5] |
| linear | held-out target art painting | +0.54 ± 2.15 [2/5] | −2.29 ± 1.19 [1/5] | +2.83 ± 2.65 [2/5] |
| linear | held-out target cartoon | −2.69 ± 1.63 [2/5] | −1.36 ± 2.14 [2/5] | −1.32 ± 3.27 [2/5] |
| linear | held-out target photo | +0.90 ± 1.97 [3/5] | +0.90 ± 0.63 [4/5] | +0.00 ± 2.41 [2/5] |
| linear | held-out target sketch | −0.38 ± 3.09 [2/5] | −2.47 ± 0.96 [1/5] | +2.09 ± 2.98 [3/5] |
| linear | source test sets, twelve pairs | −1.92 ± 0.50 [0/5] | −1.72 ± 0.26 [0/5] | −0.20 ± 0.41 [2/5] |
| linear | source test set art painting | −3.33 ± 0.51 [0/5] | −3.54 ± 0.59 [0/5] | +0.21 ± 0.78 [2/5] |
| linear | source test set cartoon | −3.68 ± 0.85 [0/5] | −2.83 ± 0.52 [0/5] | −0.85 ± 0.74 [1/5] |
| linear | source test set photo | −1.52 ± 0.81 [1/5] | −0.42 ± 0.36 [2/5] | −1.10 ± 0.97 [1/5] |
| linear | source test set sketch | +0.84 ± 0.61 [4/5] | −0.08 ± 0.52 [2/5] | +0.92 ± 0.29 [5/5] |
| mlp | held-out target, four targets | −2.01 ± 0.77 [0/5] | +0.71 ± 0.39 [4/5] | −2.72 ± 0.74 [0/5] |
| mlp | held-out target art painting | −2.39 ± 0.33 [0/5] | −0.93 ± 0.87 [2/5] | −1.46 ± 1.01 [1/5] |
| mlp | held-out target cartoon | −0.77 ± 2.60 [2/5] | +0.81 ± 0.46 [3/5] | −1.58 ± 2.19 [2/5] |
| mlp | held-out target photo | +1.32 ± 1.27 [4/5] | +3.47 ± 0.49 [5/5] | −2.16 ± 1.43 [1/5] |
| mlp | held-out target sketch | −6.21 ± 2.29 [1/5] | −0.53 ± 1.49 [3/5] | −5.67 ± 1.85 [0/5] |
| mlp | source test sets, twelve pairs | −0.02 ± 0.28 [3/5] | −0.51 ± 0.09 [0/5] | +0.49 ± 0.23 [4/5] |
| mlp | source test set art painting | −1.61 ± 0.39 [0/5] | −0.98 ± 0.48 [1/5] | −0.63 ± 0.83 [2/5] |
| mlp | source test set cartoon | +0.53 ± 0.62 [2/5] | −0.71 ± 0.33 [1/5] | +1.24 ± 0.63 [4/5] |
| mlp | source test set photo | +0.64 ± 0.64 [3/5] | +0.24 ± 0.49 [2/5] | +0.40 ± 0.44 [4/5] |
| mlp | source test set sketch | +0.37 ± 0.32 [3/5] | −0.58 ± 0.19 [1/5] | +0.95 ± 0.32 [5/5] |

The data do not support the hypothesis. On the held-out target the
difference between the advantage at `stream16` and at `stream64` is +0.90 ±
1.39 for the linear classifier, not established, and −2.72 ± 0.74 for the
MLP, on 0 of 5 seeds above zero and beyond 2.78 SE in the direction opposite
to the hypothesis. On the source test sets it is −0.20 ± 0.41 for the linear
classifier and +0.49 ± 0.23 for the MLP, neither established. The one place
that agrees with the hypothesis is the sketch test set as a source, where
the advantage is 0.92 ± 0.29 (linear) and 0.95 ± 0.32 (MLP) larger at
`stream16`, on 5 of 5 seeds. There the advantage at `stream16` is itself not
established (+0.84 ± 0.61 and +0.37 ± 0.32), so this is a difference of
under one point between two values near zero, among 20 comparisons. At
neither width is there an advantage for the width to enlarge.

### The classifier against bagging

The same experts' bagging accuracy comes from the first job, at the same
target, architecture and test set and 100 expert epochs. On the held-out
target:

| target | architecture | expert picked by joint_val, own answer | bagging | linear, picked single − bagging | linear, all three − bagging | mlp, picked single − bagging | mlp, all three − bagging |
|---|---|---|---|---|---|---|---|
| art painting | `stream16` | 20.29 ± 0.86 | 15.37 ± 1.05 | +7.02 ± 2.25 [4/5] | +7.56 ± 1.02 [5/5] | +9.71 ± 0.94 [5/5] | +7.32 ± 0.98 [5/5] |
| art painting | `stream64` | 18.98 ± 1.26 | 21.27 ± 1.77 | +2.59 ± 2.11 [2/5] | +0.29 ± 2.05 [3/5] | +0.34 ± 1.55 [4/5] | −0.59 ± 2.11 [2/5] |
| cartoon | `stream16` | 24.01 ± 1.74 | 19.06 ± 1.10 | +5.16 ± 2.03 [5/5] | +2.47 ± 0.64 [5/5] | +6.57 ± 2.11 [4/5] | +5.80 ± 1.32 [5/5] |
| cartoon | `stream64` | 27.46 ± 2.21 | 24.73 ± 1.48 | +2.81 ± 2.80 [4/5] | +1.45 ± 1.12 [3/5] | +5.29 ± 1.58 [5/5] | +6.10 ± 1.53 [5/5] |
| photo | `stream16` | 36.71 ± 0.77 | 31.62 ± 2.35 | +3.29 ± 1.07 [5/5] | +4.19 ± 2.10 [5/5] | +5.69 ± 2.32 [4/5] | +7.01 ± 2.61 [5/5] |
| photo | `stream64` | 35.21 ± 1.89 | 34.97 ± 0.83 | +2.16 ± 0.59 [4/5] | +3.05 ± 0.35 [5/5] | +0.54 ± 0.48 [4/5] | +4.01 ± 0.72 [5/5] |
| sketch | `stream16` | 23.74 ± 1.65 | 23.36 ± 2.75 | +0.43 ± 2.83 [2/5] | +0.05 ± 3.51 [1/5] | +3.21 ± 2.68 [3/5] | −3.00 ± 2.01 [0/5] |
| sketch | `stream64` | 29.47 ± 0.96 | 27.40 ± 1.30 | +3.51 ± 1.35 [5/5] | +1.04 ± 1.54 [3/5] | +2.32 ± 0.98 [5/5] | +1.78 ± 1.79 [4/5] |
| four targets | `stream16` | 26.19 ± 0.48 | 22.35 ± 1.11 | +3.98 ± 1.29 [4/5] | +3.57 ± 1.31 [5/5] | +6.29 ± 0.83 [5/5] | +4.28 ± 0.41 [5/5] |
| four targets | `stream64` | 27.78 ± 0.99 | 27.09 ± 0.35 | +2.77 ± 0.76 [5/5] | +1.46 ± 0.23 [5/5] | +2.12 ± 0.26 [5/5] | +2.83 ± 0.45 [5/5] |

On a source domain's test set, where the first job also gives the in-domain
expert's own answer:

| test domain | architecture | in-domain expert, own answer | bagging | linear, in-domain single − own answer | linear, all three − own answer | linear, all three − bagging | mlp, in-domain single − own answer | mlp, all three − own answer | mlp, all three − bagging |
|---|---|---|---|---|---|---|---|---|---|
| art painting | `stream16` | 37.17 ± 0.38 | 24.65 ± 1.04 | −4.55 ± 0.94 [0/5] | −7.89 ± 0.91 [0/5] | +4.63 ± 1.39 [5/5] | −2.96 ± 0.51 [0/5] | −4.57 ± 0.50 [0/5] | +7.95 ± 1.04 [5/5] |
| art painting | `stream64` | 37.82 ± 0.31 | 30.78 ± 0.55 | −2.29 ± 0.50 [0/5] | −5.84 ± 0.48 [0/5] | +1.20 ± 0.99 [3/5] | −2.42 ± 0.49 [0/5] | −3.40 ± 0.65 [0/5] | +3.64 ± 0.98 [5/5] |
| cartoon | `stream16` | 62.60 ± 0.61 | 46.70 ± 0.96 | −3.55 ± 0.61 [0/5] | −7.24 ± 0.86 [0/5] | +8.67 ± 1.11 [5/5] | −1.89 ± 0.82 [0/5] | −1.36 ± 0.34 [0/5] | +14.54 ± 0.78 [5/5] |
| cartoon | `stream64` | 68.40 ± 0.56 | 49.68 ± 1.39 | −3.03 ± 0.49 [0/5] | −5.86 ± 0.52 [0/5] | +12.86 ± 1.31 [5/5] | −1.55 ± 0.63 [0/5] | −2.26 ± 0.73 [0/5] | +16.46 ± 1.40 [5/5] |
| photo | `stream16` | 59.54 ± 0.66 | 47.35 ± 1.74 | −5.91 ± 0.97 [0/5] | −7.43 ± 0.63 [0/5] | +4.77 ± 1.67 [5/5] | −3.79 ± 0.50 [0/5] | −3.15 ± 0.72 [0/5] | +9.04 ± 1.44 [5/5] |
| photo | `stream64` | 62.08 ± 0.71 | 49.00 ± 0.96 | −1.82 ± 0.62 [0/5] | −2.24 ± 0.53 [0/5] | +10.84 ± 1.00 [5/5] | −0.50 ± 0.68 [3/5] | −0.26 ± 0.25 [2/5] | +12.81 ± 0.93 [5/5] |
| sketch | `stream16` | 67.99 ± 1.03 | 47.88 ± 1.05 | −3.77 ± 0.48 [0/5] | −2.93 ± 0.47 [0/5] | +17.18 ± 1.19 [5/5] | +1.71 ± 0.46 [5/5] | +2.09 ± 0.39 [5/5] | +22.20 ± 1.15 [5/5] |
| sketch | `stream64` | 77.32 ± 0.53 | 50.38 ± 1.36 | +0.85 ± 0.72 [4/5] | +0.76 ± 0.24 [5/5] | +27.70 ± 1.47 [5/5] | +2.28 ± 0.51 [5/5] | +1.70 ± 0.36 [5/5] | +28.64 ± 1.41 [5/5] |
| four domains | `stream16` | 56.83 ± 0.28 | 41.64 ± 0.56 | −4.45 ± 0.47 [0/5] | −6.37 ± 0.48 [0/5] | +8.81 ± 0.89 [5/5] | −1.73 ± 0.19 [0/5] | −1.75 ± 0.13 [0/5] | +13.43 ± 0.56 [5/5] |
| four domains | `stream64` | 61.40 ± 0.19 | 44.96 ± 0.41 | −1.57 ± 0.28 [0/5] | −3.29 ± 0.09 [0/5] | +13.15 ± 0.37 [5/5] | −0.55 ± 0.19 [1/5] | −1.05 ± 0.23 [0/5] | +15.39 ± 0.46 [5/5] |

MLP minus linear:

| architecture | held-out target, picked single | held-out target, all three | source test sets, in-domain expert | source test sets, all three |
|---|---|---|---|---|
| `stream16` | +2.31 ± 1.04 [4/5] | +0.71 ± 1.20 [3/5] | +2.72 ± 0.40 [5/5] | +4.62 ± 0.39 [5/5] |
| `stream64` | −0.65 ± 0.73 [1/5] | +1.37 ± 0.61 [4/5] | +1.02 ± 0.24 [5/5] | +2.24 ± 0.19 [5/5] |

On the held-out target the classifier on all three is above bagging by 3.57
± 1.31 (linear) and 4.28 ± 0.41 (MLP) at `stream16` and by 1.46 ± 0.23 and
2.83 ± 0.45 at `stream64`, on 5 of 5 seeds in all four; the first is just
under 2.78 SE and the other three beyond it. The classifier's epochs are
picked on the target's joint_val images and bagging has no such pick, so
part of these few points can come from the pick.

On the source test sets the classifier on all three is 8.81 to 15.39 points
above bagging, on 5 of 5 seeds. It is not above the in-domain expert's own
answer, which needs no classifier: averaged over the four domains it is 6.37
± 0.48 (linear) and 1.75 ± 0.13 (MLP) below it at `stream16`, and 3.29 ± 0.09
and 1.05 ± 0.23 below at `stream64`, on 0 of 5 seeds above zero. Sketch is
the exception, where the MLP on all three is 2.09 ± 0.39 and 1.70 ± 0.36
above the sketch expert's own answer. The classifier on the in-domain expert
alone is also below that expert's own answer, by 0.55 to 4.45 points on
average. The classifier is trained on the images of three domains and the
expert's own `head` on one, which is a likely reason; it was not tested.

The MLP is more accurate than the linear classifier on the source test sets,
by 1.02 to 4.62 points on 5 of 5 seeds. On the held-out target no difference
between the two is established.

### Where the classifier runs are read

| test sets | architecture | classifier | reads | runs | median best joint_val epoch | best epoch ≤ 5 | 5-epoch window reaches 30 | joint_val, epochs 26 to 30 minus 21 to 25 | picked − last epoch, test | accuracy on the joint images, epoch 30 |
|---|---|---|---|---|---|---|---|---|---|---|
| held-out target | `stream16` | linear | one expert | 60 | 14.5 | 16 | 6 | +0.26 ± 0.12 [4/5] | −0.08 ± 0.40 [2/5] | 37.93 ± 0.28 |
| held-out target | `stream16` | linear | all three | 20 | 9 | 6 | 1 | −0.27 ± 0.07 [0/5] | +1.15 ± 0.80 [4/5] | 54.78 ± 0.39 |
| held-out target | `stream16` | mlp | one expert | 60 | 12.5 | 19 | 6 | +0.00 ± 0.05 [2/5] | +0.18 ± 0.15 [3/5] | 45.41 ± 0.13 |
| held-out target | `stream16` | mlp | all three | 20 | 12.5 | 8 | 2 | +0.15 ± 0.09 [5/5] | +0.07 ± 0.53 [3/5] | 61.98 ± 0.40 |
| held-out target | `stream64` | linear | one expert | 60 | 16 | 25 | 4 | +0.05 ± 0.04 [4/5] | −0.37 ± 0.22 [0/5] | 45.08 ± 0.06 |
| held-out target | `stream64` | linear | all three | 20 | 15 | 6 | 2 | +0.05 ± 0.17 [2/5] | +0.40 ± 0.33 [4/5] | 63.27 ± 0.18 |
| held-out target | `stream64` | mlp | one expert | 60 | 21 | 13 | 10 | +0.14 ± 0.10 [4/5] | +0.45 ± 0.35 [3/5] | 53.54 ± 0.15 |
| held-out target | `stream64` | mlp | all three | 20 | 14.5 | 8 | 1 | −0.37 ± 0.28 [1/5] | +0.83 ± 0.70 [3/5] | 78.07 ± 0.30 |
| source test sets | `stream16` | linear | one expert | 180 | 23 | 12 | 47 | +0.38 ± 0.07 [5/5] | −0.55 ± 0.06 [0/5] | 37.93 ± 0.28 |
| source test sets | `stream16` | linear | all three | 60 | 26 | 3 | 24 | +0.62 ± 0.06 [5/5] | −0.38 ± 0.11 [0/5] | 54.78 ± 0.39 |
| source test sets | `stream16` | mlp | one expert | 180 | 22 | 24 | 38 | +0.43 ± 0.06 [5/5] | −0.43 ± 0.06 [0/5] | 45.41 ± 0.13 |
| source test sets | `stream16` | mlp | all three | 60 | 22 | 0 | 11 | +0.26 ± 0.10 [5/5] | −0.35 ± 0.14 [0/5] | 61.98 ± 0.40 |
| source test sets | `stream64` | linear | one expert | 180 | 24 | 13 | 52 | +0.45 ± 0.07 [5/5] | −0.59 ± 0.13 [0/5] | 45.08 ± 0.06 |
| source test sets | `stream64` | linear | all three | 60 | 20 | 7 | 9 | +0.20 ± 0.10 [3/5] | −0.37 ± 0.14 [1/5] | 63.27 ± 0.18 |
| source test sets | `stream64` | mlp | one expert | 180 | 22 | 22 | 43 | +0.45 ± 0.07 [5/5] | −0.61 ± 0.21 [0/5] | 53.54 ± 0.15 |
| source test sets | `stream64` | mlp | all three | 60 | 10.5 | 14 | 1 | −0.36 ± 0.11 [0/5] | +0.38 ± 0.20 [4/5] | 78.07 ± 0.30 |

On the source test sets most classifiers had not levelled off at epoch 30:
joint_val accuracy over epochs 26 to 30 is 0.20 to 0.62 above epochs 21 to
25 for every classifier except the MLP on all three at `stream64`, which had
passed its best epoch (−0.36 ± 0.11, median best epoch 10.5). The rises are
a fraction of a point per 5 epochs. On the held-out target the best epoch
falls early and unevenly, at epoch 5 or before in 101 of 320 runs. The
classifier on all three fits the images it trains on better than a
classifier on one expert, 54.78 to 78.07 against 37.93 to 53.54 at epoch 30,
which is expected since for a single expert two thirds of those images are
out of domain.

## Third job: the pooled models, the gate and the channel

This job trains the channel. It copies the design of the
[second digit experiment](digits-five-v2.md): a channel with three mixers,
of which `self` is the control, a gate, and a pooled model, all given the
same images. The claim under test is that `rmsnorm_attention`, in which the
experts hear each other, is more accurate than `self`, in which each expert
hears only itself and which has the same trained weights.

### Setup

The expert is `stream64x4`: the `stream64` expert of the earlier jobs with 4
blocks per stage in place of 2, trained for 100 epochs. Each domain is the
target in turn and the three experts are trained on the three other domains.
The channel uses the `linear_taper_gelu` encoder and decoder and is trained
for 30 epochs on the joint images of the three source domains, as are the
gate and the second phase of the pooled model. Nothing is trained on the
target. The images are used at 64×64 and at 128×128; at 128 the embedding
has kernel and stride 8, so the stream stays 16×16.

| axis | values |
|---|---|
| target | art painting, cartoon, photo, sketch |
| image size | 64, 128 |
| joint images per source domain | all, 200 |
| mixer | `rmsnorm_attention`, `self`, `mean` |
| taper r | 4, 2, 1 |
| loss | `ensemble`, `per_expert` |
| direction | fwd (`stage1` to `stage2`), bwd (`stage2` to `stage1`) |
| gate read point | `stage1`, `stage2`, `stage3` |
| gate width | 2, 8 |
| pooled model | `stream64x4`, `stream64x15` |

A pooled model is one network trained for 100 epochs on the expert images of
the three source domains together (phase 1), and then for 30 epochs on the
joint images (phase 2). Per size and target there are 4 arms of the experts
alone, 2 pooled models after phase 1, and at each image count 2 pooled
models after phase 2, 6 gates and 36 channels: 94 arms, 752 in all, each
with trial seeds 0 to 4.

The target is tested on more images than in the earlier jobs. Since nothing
is trained on the target, its expert and joint images are added to its test
images (`--test-unused`), and only its joint_val images are left out,
because they pick the epochs. The source domains are tested on their test
images as before.

| target | dog | elephant | giraffe | guitar | horse | house | person | total | majority class | majority-class rate |
|---|---|---|---|---|---|---|---|---|---|---|
| art painting | 349 | 235 | 262 | 170 | 184 | 271 | 414 | 1,885 | person | 21.96 |
| cartoon | 358 | 420 | 318 | 124 | 299 | 265 | 373 | 2,157 | elephant | 19.47 |
| photo | 174 | 185 | 167 | 171 | 184 | 258 | 397 | 1,536 | person | 25.85 |
| sketch | 710 | 681 | 693 | 559 | 750 | 74 | 147 | 3,614 | horse | 20.75 |

A channel, gate or phase 2 run is read as in the second job: the median of
test accuracy over the 5 trained epochs around the epoch with the highest
accuracy on the target's joint_val images. Step 0 of a channel or gate run
is bagging of the frozen experts, and step 0 of a phase 2 run is the pooled
model after phase 1. In the tables a value is the mean ± SE over the 5
seeds, a difference is taken seed by seed, and the bracket gives the number
of seeds in which it is above zero. With 5 seeds a difference is called
established when it is further than 2.78 SE from zero.

### Checks

`ensemble.log` names no failed arm and holds no traceback. No arm has more
or fewer than 5 runs, and all 3,760 runs finished. Every run has the
expected number of steps, and its tags agree with its logged parameters.

| size | target | arms with 5 runs | arms |
|---|---|---|---|
| 64 | art painting | 94 | 94 |
| 64 | cartoon | 94 | 94 |
| 64 | photo | 94 | 94 |
| 64 | sketch | 94 | 94 |
| 128 | art painting | 94 | 94 |
| 128 | cartoon | 94 | 94 |
| 128 | photo | 94 | 94 |
| 128 | sketch | 94 | 94 |

The design assumed that the channel's trained weights would be about 27%,
14% and 7% of the three experts' weights at r = 4, 2 and 1. The measured
shares are 26.45%, 13.24% and 6.63% at size 64 and 25.97%, 13.00% and 6.51%
at size 128, where the experts' embedding is larger. The gate at width 8 has
within 1% of the weights of the channel at r = 4, and the gate at width 2
within 1% of the channel at r = 1; these are the two pairs compared below.
The pooled `stream64x4` has the weights of one expert. The pooled
`stream64x15` has 1,858,439 weights at size 64, against 1,890,381 for the
three experts and the channel at r = 4 together.

| size |  | weights | % of the three experts |
|---|---|---|---|
| 64 | three experts | 1,494,933 | 100.00 |
| 64 | channel, r = 1 | 99,078 | 6.63 |
| 64 | channel, r = 2 | 197,868 | 13.24 |
| 64 | channel, r = 4 | 395,448 | 26.45 |
| 64 | gate, width 2 | 98,331 | 6.58 |
| 64 | gate, width 8 | 393,315 | 26.31 |
| 64 | pooled `stream64x15` | 1,858,439 | 124.32 |
| 64 | pooled `stream64x4` | 498,311 | 33.33 |
| 128 | three experts | 1,522,581 | 100.00 |
| 128 | channel, r = 1 | 99,078 | 6.51 |
| 128 | channel, r = 2 | 197,868 | 13.00 |
| 128 | channel, r = 4 | 395,448 | 25.97 |
| 128 | gate, width 2 | 98,331 | 6.46 |
| 128 | gate, width 8 | 393,315 | 25.83 |
| 128 | pooled `stream64x15` | 1,867,655 | 122.66 |
| 128 | pooled `stream64x4` | 507,527 | 33.33 |

Arms that are meant to share experts do. For each size, target and seed, the
experts-alone arms on all four test sets, the 12 gates and the 72 channels
log one `pool.digest`, at both image counts, and so do the three arms of
each pooled model. Test accuracy at step 0 is identical across the arms that
share experts, and step 0 of a phase 2 run is identical to the phase 1 run.

### The experts alone

| size | target | expert's domain | majority-class rate, own domain | own domain | other two source domains | target | target − its majority-class rate |
|---|---|---|---|---|---|---|---|
| 64 | art painting | cartoon | 19.40 | 68.19 ± 0.61 | 25.64 ± 1.18 | 24.70 ± 0.51 | +2.74 ± 0.51 [5/5] |
| 64 | art painting | photo | 25.75 | 57.84 ± 0.70 | 16.45 ± 0.23 | 17.76 ± 0.55 | −4.20 ± 0.55 [0/5] |
| 64 | art painting | sketch | 20.74 | 77.35 ± 0.54 | 14.87 ± 0.64 | 13.20 ± 0.31 | −8.76 ± 0.31 [0/5] |
| 64 | cartoon | art painting | 21.95 | 36.05 ± 0.54 | 30.81 ± 0.58 | 26.60 ± 1.34 | +7.13 ± 1.34 [5/5] |
| 64 | cartoon | photo | 25.75 | 60.66 ± 1.36 | 18.30 ± 0.94 | 21.34 ± 1.11 | +1.87 ± 1.11 [3/5] |
| 64 | cartoon | sketch | 20.74 | 75.14 ± 0.40 | 15.51 ± 2.12 | 20.66 ± 1.69 | +1.19 ± 1.69 [3/5] |
| 64 | photo | art painting | 21.95 | 37.41 ± 0.85 | 25.66 ± 1.72 | 33.84 ± 1.53 | +7.99 ± 1.53 [5/5] |
| 64 | photo | cartoon | 19.40 | 69.00 ± 0.37 | 23.00 ± 1.03 | 27.64 ± 1.51 | +1.80 ± 1.51 [3/5] |
| 64 | photo | sketch | 20.74 | 76.16 ± 1.48 | 16.53 ± 1.00 | 10.74 ± 0.64 | −15.10 ± 0.64 [0/5] |
| 64 | sketch | art painting | 21.95 | 39.02 ± 0.68 | 35.63 ± 0.85 | 18.59 ± 0.85 | −2.16 ± 0.85 [1/5] |
| 64 | sketch | cartoon | 19.40 | 67.85 ± 1.06 | 23.87 ± 0.78 | 27.43 ± 1.53 | +6.68 ± 1.53 [5/5] |
| 64 | sketch | photo | 25.75 | 64.43 ± 0.48 | 21.22 ± 0.44 | 19.37 ± 2.34 | −1.38 ± 2.34 [2/5] |
| 128 | art painting | cartoon | 19.40 | 70.06 ± 0.49 | 29.42 ± 0.31 | 24.58 ± 1.18 | +2.62 ± 1.18 [4/5] |
| 128 | art painting | photo | 25.75 | 58.02 ± 1.24 | 18.85 ± 1.19 | 18.46 ± 0.38 | −3.50 ± 0.38 [0/5] |
| 128 | art painting | sketch | 20.74 | 75.01 ± 1.65 | 18.24 ± 0.75 | 14.05 ± 1.36 | −7.92 ± 1.36 [0/5] |
| 128 | cartoon | art painting | 21.95 | 36.83 ± 0.95 | 27.64 ± 0.49 | 29.30 ± 1.20 | +9.83 ± 1.20 [5/5] |
| 128 | cartoon | photo | 25.75 | 58.56 ± 1.15 | 17.79 ± 1.42 | 17.35 ± 2.51 | −2.12 ± 2.51 [2/5] |
| 128 | cartoon | sketch | 20.74 | 75.45 ± 1.14 | 11.52 ± 0.58 | 21.32 ± 0.66 | +1.85 ± 0.66 [5/5] |
| 128 | photo | art painting | 21.95 | 35.95 ± 1.09 | 24.60 ± 0.77 | 36.07 ± 1.32 | +10.22 ± 1.32 [5/5] |
| 128 | photo | cartoon | 19.40 | 68.32 ± 1.62 | 24.61 ± 1.31 | 26.11 ± 1.96 | +0.26 ± 1.96 [3/5] |
| 128 | photo | sketch | 20.74 | 75.47 ± 1.46 | 17.98 ± 0.96 | 14.08 ± 1.34 | −11.77 ± 1.34 [0/5] |
| 128 | sketch | art painting | 21.95 | 36.83 ± 0.86 | 32.90 ± 0.95 | 20.38 ± 1.53 | −0.37 ± 1.53 [2/5] |
| 128 | sketch | cartoon | 19.40 | 67.51 ± 0.66 | 25.38 ± 1.22 | 27.12 ± 1.96 | +6.37 ± 1.96 [4/5] |
| 128 | sketch | photo | 25.75 | 61.38 ± 1.69 | 21.97 ± 1.19 | 18.84 ± 2.45 | −1.91 ± 2.45 [1/5] |

The experts know their own domain and little else. On its own domain an
expert reaches 57.84 to 77.35, except the art painting expert at 35.95 to
39.02. On the target the experts reach 10.74 to 36.07. At each size three of
the twelve are established below the target's majority-class rate, the
accuracy of always naming the most common class: the photo and sketch
experts on art painting, and the sketch expert on photo, which at 10.74 and
14.08 is also below chance (14.29). At each size four are established above
it.

| size | target | majority-class rate | expert picked by joint_val | bagging | bagging − picked expert | bagging − majority-class rate |
|---|---|---|---|---|---|---|
| 64 | art painting | 21.96 | 19.59 ± 1.60 | 19.11 ± 2.36 | −0.48 ± 2.87 [2/5] | −2.85 ± 2.36 [2/5] |
| 64 | cartoon | 19.47 | 26.60 ± 1.34 | 25.95 ± 1.07 | −0.65 ± 1.89 [3/5] | +6.48 ± 1.07 [5/5] |
| 64 | photo | 25.85 | 34.18 ± 1.40 | 31.93 ± 1.57 | −2.25 ± 1.50 [1/5] | +6.08 ± 1.57 [5/5] |
| 64 | sketch | 20.75 | 27.43 ± 1.53 | 24.57 ± 1.85 | −2.86 ± 1.20 [0/5] | +3.82 ± 1.85 [4/5] |
| 64 | four targets | 22.01 | 26.95 ± 1.00 | 25.39 ± 0.55 | −1.56 ± 1.23 [1/5] | +3.38 ± 0.55 [5/5] |
| 128 | art painting | 21.96 | 19.86 ± 1.30 | 19.25 ± 1.69 | −0.62 ± 2.47 [3/5] | −2.72 ± 1.69 [1/5] |
| 128 | cartoon | 19.47 | 29.30 ± 1.20 | 26.76 ± 2.17 | −2.54 ± 1.39 [1/5] | +7.29 ± 2.17 [5/5] |
| 128 | photo | 25.85 | 36.07 ± 1.32 | 30.96 ± 2.27 | −5.10 ± 2.15 [0/5] | +5.12 ± 2.27 [4/5] |
| 128 | sketch | 20.75 | 27.12 ± 1.96 | 24.90 ± 2.72 | −2.22 ± 1.99 [2/5] | +4.15 ± 2.72 [4/5] |
| 128 | four targets | 22.01 | 28.09 ± 1.05 | 25.47 ± 1.47 | −2.62 ± 0.95 [0/5] | +3.46 ± 1.47 [4/5] |

Bagging on the target is 25.39 ± 0.55 averaged over the four targets at size
64, which is 3.38 ± 0.55 above the majority-class rate, and 25.47 ± 1.47 at
size 128. On art painting it is below that rate at both sizes, although not
by an established amount. On no target is the mean of bagging above that of
the expert picked by joint_val.

| size | target | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | SD |
|---|---|---|---|---|---|---|---|
| 64 | art painting | 14.75 | 13.85 | 17.77 | 25.73 | 23.45 | 5.27 |
| 64 | cartoon | 29.90 | 25.54 | 24.48 | 26.10 | 23.74 | 2.39 |
| 64 | photo | 35.94 | 35.35 | 30.73 | 28.19 | 29.43 | 3.52 |
| 64 | sketch | 19.26 | 21.14 | 26.04 | 28.33 | 28.09 | 4.14 |
| 128 | art painting | 24.67 | 20.16 | 19.95 | 14.85 | 16.60 | 3.77 |
| 128 | cartoon | 31.94 | 21.37 | 25.03 | 23.64 | 31.80 | 4.85 |
| 128 | photo | 31.18 | 28.71 | 38.54 | 31.71 | 24.67 | 5.07 |
| 128 | sketch | 28.25 | 21.33 | 29.99 | 15.91 | 29.03 | 6.08 |

Bagging varies widely between seeds: on art painting at size 64 it runs from
13.85 to 25.73, and on sketch at size 128 from 15.91 to 29.99. The seeds
differ in the experts' initial weights and training order, not in the
images.

| size | target | in-domain expert | bagging | bagging − in-domain expert |
|---|---|---|---|---|
| 64 | art painting | 67.80 ± 0.50 | 43.12 ± 2.53 | −24.67 ± 2.33 [0/5] |
| 64 | cartoon | 57.28 ± 0.31 | 42.47 ± 1.17 | −14.81 ± 1.04 [0/5] |
| 64 | photo | 60.86 ± 0.72 | 43.96 ± 0.31 | −16.89 ± 0.68 [0/5] |
| 64 | sketch | 57.10 ± 0.29 | 46.89 ± 0.64 | −10.21 ± 0.54 [0/5] |
| 64 | four targets | 60.76 ± 0.14 | 44.11 ± 0.46 | −16.65 ± 0.33 [0/5] |
| 128 | art painting | 67.70 ± 0.99 | 48.36 ± 0.72 | −19.34 ± 1.55 [0/5] |
| 128 | cartoon | 56.95 ± 0.56 | 42.61 ± 1.32 | −14.33 ± 1.65 [0/5] |
| 128 | photo | 59.91 ± 0.55 | 44.73 ± 1.52 | −15.18 ± 1.61 [0/5] |
| 128 | sketch | 55.24 ± 0.90 | 44.92 ± 1.12 | −10.32 ± 0.97 [0/5] |
| 128 | four targets | 59.95 ± 0.18 | 45.16 ± 0.53 | −14.79 ± 0.44 [0/5] |

On the source test sets bagging is 10.21 to 24.67 below the in-domain
expert, as in the first job.

| target |  | `stream64` | `stream64x4` | `stream64x4` − `stream64` |
|---|---|---|---|---|
| art painting | in-domain expert, source test sets | 69.41 ± 0.03 | 67.80 ± 0.50 | −1.61 ± 0.52 [1/5] |
| art painting | out-of-domain expert, source test sets | 19.55 ± 1.05 | 18.99 ± 0.60 | −0.56 ± 0.89 [2/5] |
| art painting | bagging, source test sets | 45.04 ± 1.00 | 43.12 ± 2.53 | −1.92 ± 1.75 [1/5] |
| art painting | bagging, target (other test images) | 21.27 ± 1.77 | 19.11 ± 2.36 | −2.16 ± 2.20 [2/5] |
| cartoon | in-domain expert, source test sets | 58.05 ± 0.66 | 57.28 ± 0.31 | −0.77 ± 0.44 [2/5] |
| cartoon | out-of-domain expert, source test sets | 20.35 ± 0.31 | 21.54 ± 0.69 | +1.19 ± 0.87 [4/5] |
| cartoon | bagging, source test sets | 42.09 ± 1.17 | 42.47 ± 1.17 | +0.38 ± 0.61 [4/5] |
| cartoon | bagging, target (other test images) | 24.73 ± 1.48 | 25.95 ± 1.07 | +1.22 ± 1.73 [3/5] |
| photo | in-domain expert, source test sets | 61.40 ± 0.49 | 60.86 ± 0.72 | −0.54 ± 0.50 [1/5] |
| photo | out-of-domain expert, source test sets | 21.53 ± 0.32 | 21.73 ± 0.61 | +0.20 ± 0.86 [3/5] |
| photo | bagging, source test sets | 46.11 ± 0.97 | 43.96 ± 0.31 | −2.14 ± 0.79 [0/5] |
| photo | bagging, target (other test images) | 34.97 ± 0.83 | 31.93 ± 1.57 | −3.04 ± 2.26 [2/5] |
| sketch | in-domain expert, source test sets | 56.76 ± 0.19 | 57.10 ± 0.29 | +0.34 ± 0.32 [3/5] |
| sketch | out-of-domain expert, source test sets | 27.09 ± 0.54 | 26.91 ± 0.43 | −0.18 ± 0.39 [2/5] |
| sketch | bagging, source test sets | 46.61 ± 0.68 | 46.89 ± 0.64 | +0.29 ± 1.05 [4/5] |
| sketch | bagging, target (other test images) | 27.40 ± 1.30 | 24.57 ± 1.85 | −2.83 ± 2.10 [1/5] |
| four targets | in-domain expert, source test sets | 61.40 ± 0.19 | 60.76 ± 0.14 | −0.65 ± 0.08 [0/5] |
| four targets | out-of-domain expert, source test sets | 22.13 ± 0.18 | 22.29 ± 0.17 | +0.16 ± 0.29 [3/5] |
| four targets | bagging, source test sets | 44.96 ± 0.41 | 44.11 ± 0.46 | −0.85 ± 0.58 [2/5] |
| four targets | bagging, target (other test images) | 27.09 ± 0.35 | 25.39 ± 0.55 | −1.70 ± 0.55 [1/5] |

The settings of the first job's `stream64` experts at 100 epochs match those
of this job at size 64, except for the number of blocks, and on the source
test sets the test images are the same. With 4 blocks per stage the
in-domain expert is 0.65 ± 0.08 lower, in every seed, and the out-of-domain
expert and bagging are unchanged. Bagging on the target is 1.70 ± 0.55
lower, but the target's test images differ between the jobs, so this row
compares two sets of images as well as two experts.

### Accuracy on the target

| size | target | majority-class rate | bagging | `rmsnorm_attention` | `self` | `mean` | gate | pooled `stream64x4`, phase 1 | pooled `stream64x15`, phase 1 | pooled `stream64x4`, phase 2 | pooled `stream64x15`, phase 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | art painting | 21.96 | 19.11 ± 2.36 | 22.89 ± 0.89 | 22.61 ± 1.04 | 23.02 ± 0.86 | 19.66 ± 0.58 | 21.53 ± 0.51 | 21.31 ± 0.56 | 22.33 ± 0.39 | 21.05 ± 0.23 |
| 64 | cartoon | 19.47 | 25.95 ± 1.07 | 27.53 ± 0.72 | 28.08 ± 0.71 | 27.78 ± 0.67 | 25.59 ± 0.53 | 29.01 ± 1.51 | 30.38 ± 1.92 | 31.14 ± 0.53 | 32.06 ± 1.39 |
| 64 | photo | 25.85 | 31.93 ± 1.57 | 35.82 ± 0.91 | 35.84 ± 1.01 | 36.55 ± 0.70 | 34.28 ± 1.23 | 28.72 ± 0.95 | 28.93 ± 1.08 | 34.93 ± 0.91 | 33.70 ± 0.87 |
| 64 | sketch | 20.75 | 24.57 ± 1.85 | 27.15 ± 0.75 | 27.37 ± 0.32 | 27.08 ± 0.80 | 27.39 ± 1.31 | 28.69 ± 1.45 | 26.91 ± 1.47 | 28.98 ± 1.10 | 29.02 ± 1.56 |
| 64 | four targets | 22.01 | 25.39 ± 0.55 | 28.35 ± 0.26 | 28.48 ± 0.25 | 28.61 ± 0.30 | 26.73 ± 0.28 | 26.99 ± 0.50 | 26.88 ± 0.24 | 29.35 ± 0.42 | 28.96 ± 0.38 |
| 128 | art painting | 21.96 | 19.25 ± 1.69 | 23.00 ± 0.65 | 22.46 ± 0.83 | 22.99 ± 0.82 | 20.18 ± 0.15 | 22.44 ± 0.74 | 21.05 ± 0.37 | 22.65 ± 0.40 | 21.27 ± 0.34 |
| 128 | cartoon | 19.47 | 26.76 ± 2.17 | 28.30 ± 1.75 | 28.06 ± 1.69 | 28.18 ± 1.70 | 25.55 ± 1.47 | 29.48 ± 0.81 | 29.29 ± 1.27 | 31.50 ± 0.57 | 31.71 ± 0.59 |
| 128 | photo | 25.85 | 30.96 ± 2.27 | 36.10 ± 1.28 | 36.15 ± 1.16 | 36.13 ± 1.07 | 36.28 ± 0.89 | 33.59 ± 1.90 | 30.21 ± 1.81 | 36.12 ± 0.77 | 36.11 ± 0.70 |
| 128 | sketch | 20.75 | 24.90 ± 2.72 | 27.66 ± 1.00 | 28.20 ± 0.91 | 28.21 ± 0.99 | 26.86 ± 1.97 | 29.56 ± 1.56 | 28.44 ± 1.46 | 30.16 ± 0.83 | 29.19 ± 1.18 |
| 128 | four targets | 22.01 | 25.47 ± 1.47 | 28.76 ± 0.78 | 28.72 ± 0.82 | 28.88 ± 0.86 | 27.22 ± 0.86 | 28.77 ± 0.67 | 27.25 ± 0.53 | 30.11 ± 0.36 | 29.57 ± 0.42 |

Everything in this job stays between 19 and 38 on the target, against
majority-class rates of 19.47 to 25.85. On art painting no kind of arm is
more than about one point above the majority-class rate.

### The channel against `self`

This is the main result. A cell is one combination of image count, loss,
direction and taper, and there are 24 per size and target. In each cell the
`self` arm is subtracted, seed by seed, from the `rmsnorm_attention` arm and
from the `mean` arm.

| size | target | mixer | mixer − `self` | cells | above zero | above by 1 SE | below by 1 SE | above by 2.78 SE | below by 2.78 SE |
|---|---|---|---|---|---|---|---|---|---|
| 64 | art painting | `rmsnorm_attention` | +0.28 ± 0.32 [3/5] | 24 | 14 | 7 | 4 | 0 | 0 |
| 64 | art painting | `mean` | +0.40 ± 0.42 [4/5] | 24 | 16 | 4 | 5 | 0 | 1 |
| 64 | cartoon | `rmsnorm_attention` | −0.55 ± 0.13 [0/5] | 24 | 8 | 4 | 11 | 0 | 2 |
| 64 | cartoon | `mean` | −0.31 ± 0.22 [2/5] | 24 | 12 | 2 | 8 | 0 | 2 |
| 64 | photo | `rmsnorm_attention` | −0.03 ± 0.45 [2/5] | 24 | 12 | 3 | 3 | 1 | 0 |
| 64 | photo | `mean` | +0.71 ± 0.55 [3/5] | 24 | 16 | 8 | 1 | 1 | 0 |
| 64 | sketch | `rmsnorm_attention` | −0.22 ± 0.45 [3/5] | 24 | 11 | 5 | 7 | 0 | 0 |
| 64 | sketch | `mean` | −0.28 ± 0.52 [2/5] | 24 | 10 | 3 | 4 | 0 | 1 |
| 64 | four targets | `rmsnorm_attention` | −0.13 ± 0.18 [1/5] | 24 | 10 | 4 | 4 | 0 | 0 |
| 64 | four targets | `mean` | +0.13 ± 0.28 [4/5] | 24 | 15 | 4 | 2 | 0 | 1 |
| 128 | art painting | `rmsnorm_attention` | +0.54 ± 0.37 [4/5] | 24 | 16 | 6 | 5 | 1 | 0 |
| 128 | art painting | `mean` | +0.52 ± 0.33 [4/5] | 24 | 14 | 7 | 3 | 1 | 2 |
| 128 | cartoon | `rmsnorm_attention` | +0.24 ± 0.29 [3/5] | 24 | 15 | 5 | 2 | 1 | 0 |
| 128 | cartoon | `mean` | +0.12 ± 0.05 [4/5] | 24 | 15 | 5 | 2 | 0 | 0 |
| 128 | photo | `rmsnorm_attention` | −0.05 ± 0.48 [2/5] | 24 | 13 | 2 | 4 | 0 | 0 |
| 128 | photo | `mean` | −0.02 ± 0.38 [2/5] | 24 | 12 | 2 | 3 | 0 | 0 |
| 128 | sketch | `rmsnorm_attention` | −0.54 ± 0.40 [2/5] | 24 | 8 | 1 | 8 | 0 | 2 |
| 128 | sketch | `mean` | +0.01 ± 0.45 [3/5] | 24 | 11 | 7 | 2 | 1 | 0 |
| 128 | four targets | `rmsnorm_attention` | +0.05 ± 0.17 [3/5] | 24 | 13 | 3 | 7 | 0 | 0 |
| 128 | four targets | `mean` | +0.16 ± 0.07 [4/5] | 24 | 13 | 6 | 2 | 0 | 0 |
| 64 | every target, cell by cell | `rmsnorm_attention` |  | 96 | 45 | 19 | 25 | 1 | 2 |
| 64 | every target, cell by cell | `mean` |  | 96 | 54 | 17 | 18 | 1 | 4 |
| 128 | every target, cell by cell | `rmsnorm_attention` |  | 96 | 52 | 14 | 19 | 2 | 2 |
| 128 | every target, cell by cell | `mean` |  | 96 | 52 | 21 | 10 | 2 | 2 |
| both | every target, cell by cell | `rmsnorm_attention` |  | 192 | 97 | 33 | 44 | 3 | 4 |
| both | every target, cell by cell | `mean` |  | 192 | 106 | 38 | 28 | 3 | 6 |

**Communication did not beat `self`.** Averaged over the 24 cells and the
four targets, `rmsnorm_attention` minus `self` is −0.13 ± 0.18 at size 64
and +0.05 ± 0.17 at size 128, and `mean` minus `self` is +0.13 ± 0.28 and
+0.16 ± 0.07. None of the four is established. Of the 192 cells at the two
sizes, `rmsnorm_attention` is above `self` in 97; it is above by more than
1 SE in 33 and below by more than 1 SE in 44; it is established above in 3
and established below in 4. For `mean` the counts are 106 above, 38 and 28
beyond 1 SE, and 3 and 6 established. If the two mixers were equal in every
cell, 5 seeds would put about 37% of the cells beyond 1 SE, 36 on each side
of 192, and about 5% beyond 2.78 SE, 10 in all. The counts are what
equality predicts.

By target, `rmsnorm_attention` minus `self` at size 64 is +0.28 ± 0.32 on
art painting, −0.55 ± 0.13 on cartoon, −0.03 ± 0.45 on photo and
−0.22 ± 0.45 on sketch. At size 128 it is +0.54 ± 0.37, +0.24 ± 0.29,
−0.05 ± 0.48 and −0.54 ± 0.40. The value on cartoon at size 64 is the only
established one, it is negative, and it does not repeat at size 128.

| size | target | mixer | images all | images 200 | r = 4 | r = 2 | r = 1 | ensemble | per_expert | fwd | bwd |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | art painting | `rmsnorm_attention` | +0.15 ± 0.05 [5/5] | +0.41 ± 0.62 [2/5] | −0.01 ± 0.14 [3/5] | −0.16 ± 0.28 [2/5] | +1.00 ± 1.01 [3/5] | −0.32 ± 0.27 [2/5] | +0.88 ± 0.62 [3/5] | −0.03 ± 0.23 [2/5] | +0.59 ± 0.56 [2/5] |
| 64 | art painting | `mean` | +0.49 ± 0.38 [4/5] | +0.32 ± 0.55 [2/5] | +0.35 ± 0.40 [4/5] | +0.04 ± 0.73 [3/5] | +0.82 ± 1.12 [3/5] | −0.37 ± 0.55 [2/5] | +1.18 ± 0.74 [3/5] | +0.41 ± 0.49 [3/5] | +0.40 ± 0.56 [3/5] |
| 64 | cartoon | `rmsnorm_attention` | −0.98 ± 0.15 [0/5] | −0.12 ± 0.40 [3/5] | −1.74 ± 0.10 [0/5] | +0.03 ± 0.32 [3/5] | +0.06 ± 0.62 [3/5] | −0.56 ± 0.27 [1/5] | −0.53 ± 0.09 [0/5] | −0.33 ± 0.30 [2/5] | −0.76 ± 0.04 [0/5] |
| 64 | cartoon | `mean` | −0.40 ± 0.38 [3/5] | −0.22 ± 0.31 [1/5] | −0.61 ± 0.30 [1/5] | −0.01 ± 0.54 [3/5] | −0.31 ± 0.46 [2/5] | −0.55 ± 0.33 [1/5] | −0.06 ± 0.31 [2/5] | −0.30 ± 0.37 [2/5] | −0.32 ± 0.16 [1/5] |
| 64 | photo | `rmsnorm_attention` | +0.10 ± 0.65 [2/5] | −0.16 ± 0.49 [2/5] | −0.01 ± 0.41 [3/5] | +0.22 ± 0.81 [3/5] | −0.30 ± 0.69 [2/5] | +0.80 ± 0.67 [4/5] | −0.86 ± 0.82 [2/5] | −0.21 ± 0.42 [1/5] | +0.16 ± 0.55 [3/5] |
| 64 | photo | `mean` | +1.06 ± 0.65 [3/5] | +0.36 ± 0.63 [3/5] | +0.45 ± 0.39 [3/5] | +0.64 ± 0.78 [3/5] | +1.02 ± 0.99 [3/5] | +1.26 ± 0.77 [3/5] | +0.15 ± 0.44 [3/5] | +0.86 ± 0.67 [3/5] | +0.55 ± 0.59 [4/5] |
| 64 | sketch | `rmsnorm_attention` | −0.04 ± 0.49 [3/5] | −0.40 ± 0.43 [2/5] | −0.45 ± 0.56 [1/5] | +0.49 ± 0.42 [3/5] | −0.70 ± 0.77 [2/5] | +0.09 ± 0.46 [3/5] | −0.52 ± 0.59 [2/5] | −0.21 ± 0.45 [2/5] | −0.22 ± 0.59 [2/5] |
| 64 | sketch | `mean` | −0.04 ± 0.60 [3/5] | −0.53 ± 0.48 [2/5] | +0.62 ± 0.15 [5/5] | −0.32 ± 0.66 [3/5] | −1.16 ± 1.23 [2/5] | −0.05 ± 0.77 [2/5] | −0.52 ± 0.50 [2/5] | −0.12 ± 0.50 [2/5] | −0.45 ± 0.61 [2/5] |
| 64 | four targets | `rmsnorm_attention` | −0.19 ± 0.20 [1/5] | −0.07 ± 0.20 [2/5] | −0.55 ± 0.11 [0/5] | +0.15 ± 0.26 [4/5] | +0.02 ± 0.45 [2/5] | +0.00 ± 0.24 [3/5] | −0.26 ± 0.27 [2/5] | −0.20 ± 0.23 [1/5] | −0.06 ± 0.22 [4/5] |
| 64 | four targets | `mean` | +0.28 ± 0.31 [4/5] | −0.02 ± 0.26 [4/5] | +0.20 ± 0.16 [3/5] | +0.09 ± 0.30 [3/5] | +0.10 ± 0.67 [3/5] | +0.07 ± 0.47 [3/5] | +0.19 ± 0.20 [4/5] | +0.21 ± 0.33 [4/5] | +0.05 ± 0.28 [4/5] |
| 128 | art painting | `rmsnorm_attention` | +0.54 ± 0.33 [4/5] | +0.54 ± 0.48 [4/5] | −0.42 ± 0.54 [1/5] | +0.65 ± 0.78 [4/5] | +1.38 ± 0.75 [4/5] | −0.28 ± 0.55 [2/5] | +1.35 ± 0.66 [5/5] | +0.66 ± 0.50 [4/5] | +0.41 ± 0.31 [4/5] |
| 128 | art painting | `mean` | +0.52 ± 0.35 [3/5] | +0.53 ± 0.57 [2/5] | −0.13 ± 0.40 [2/5] | +1.30 ± 1.03 [4/5] | +0.41 ± 0.87 [4/5] | −0.15 ± 0.87 [2/5] | +1.20 ± 0.65 [4/5] | +0.73 ± 0.49 [4/5] | +0.32 ± 0.26 [4/5] |
| 128 | cartoon | `rmsnorm_attention` | +0.08 ± 0.23 [3/5] | +0.39 ± 0.38 [3/5] | −0.18 ± 0.36 [2/5] | −0.04 ± 0.51 [2/5] | +0.94 ± 0.69 [4/5] | +0.34 ± 0.28 [3/5] | +0.13 ± 0.62 [2/5] | +0.35 ± 0.30 [4/5] | +0.13 ± 0.39 [4/5] |
| 128 | cartoon | `mean` | +0.38 ± 0.08 [5/5] | −0.14 ± 0.13 [2/5] | −0.14 ± 0.47 [2/5] | +0.37 ± 0.37 [3/5] | +0.13 ± 0.66 [4/5] | −0.06 ± 0.35 [2/5] | +0.30 ± 0.40 [2/5] | +0.24 ± 0.11 [4/5] | +0.00 ± 0.18 [3/5] |
| 128 | photo | `rmsnorm_attention` | −0.79 ± 0.65 [1/5] | +0.69 ± 0.54 [3/5] | +0.13 ± 0.40 [3/5] | −0.40 ± 0.71 [2/5] | +0.12 ± 1.34 [1/5] | +0.62 ± 0.31 [4/5] | −0.71 ± 0.84 [1/5] | −0.29 ± 0.72 [2/5] | +0.19 ± 0.35 [2/5] |
| 128 | photo | `mean` | +0.31 ± 0.63 [2/5] | −0.35 ± 0.26 [1/5] | +0.28 ± 0.48 [2/5] | −0.35 ± 0.75 [2/5] | +0.01 ± 0.79 [2/5] | +0.20 ± 0.36 [2/5] | −0.24 ± 0.45 [1/5] | +0.04 ± 0.20 [2/5] | −0.08 ± 0.67 [2/5] |
| 128 | sketch | `rmsnorm_attention` | −0.77 ± 0.48 [1/5] | −0.31 ± 0.46 [2/5] | +0.05 ± 0.26 [3/5] | −1.25 ± 0.69 [1/5] | −0.42 ± 0.63 [2/5] | −0.48 ± 0.64 [3/5] | −0.60 ± 0.35 [1/5] | −0.76 ± 0.54 [2/5] | −0.32 ± 0.55 [2/5] |
| 128 | sketch | `mean` | −0.04 ± 0.52 [2/5] | +0.07 ± 0.46 [2/5] | +0.54 ± 0.16 [5/5] | −0.97 ± 0.67 [2/5] | +0.47 ± 0.89 [4/5] | +0.48 ± 0.28 [4/5] | −0.45 ± 1.02 [3/5] | −0.61 ± 0.66 [2/5] | +0.64 ± 0.52 [4/5] |
| 128 | four targets | `rmsnorm_attention` | −0.23 ± 0.21 [2/5] | +0.33 ± 0.24 [3/5] | −0.11 ± 0.12 [2/5] | −0.26 ± 0.31 [3/5] | +0.50 ± 0.72 [3/5] | +0.05 ± 0.15 [3/5] | +0.04 ± 0.43 [3/5] | −0.01 ± 0.30 [2/5] | +0.10 ± 0.16 [4/5] |
| 128 | four targets | `mean` | +0.29 ± 0.20 [4/5] | +0.03 ± 0.08 [3/5] | +0.14 ± 0.20 [3/5] | +0.09 ± 0.52 [4/5] | +0.25 ± 0.39 [3/5] | +0.12 ± 0.28 [2/5] | +0.20 ± 0.38 [3/5] | +0.10 ± 0.12 [4/5] | +0.22 ± 0.23 [4/5] |

The table above splits the same differences along each axis: 9 subsets, 2
mixers and 10 pairs of size and target, 180 values, of which 36 are for the
four targets. Among those 36, one is established, and it is negative:
`rmsnorm_attention` at r = 4 and size 64 is 0.55 ± 0.11 below `self`, in
every seed. At size 128 the same subset gives −0.11 ± 0.12. No subset shows
an established advantage for `rmsnorm_attention` or `mean` over the four
targets. Among the 144 values for single targets some are established in
each direction; about 7 are expected beyond 2.78 SE by chance.

The cells themselves follow, for each size averaged over the four targets
and then for each target.

Size 64, four targets:

| images | loss | dir | `rmsnorm_attention`, r = 4 | `rmsnorm_attention`, r = 2 | `rmsnorm_attention`, r = 1 | `mean`, r = 4 | `mean`, r = 2 | `mean`, r = 1 |
|---|---|---|---|---|---|---|---|---|
| all | ensemble | fwd | −0.22 ± 0.76 [2/5] | +0.27 ± 0.64 [3/5] | +0.40 ± 0.67 [3/5] | +0.74 ± 0.67 [3/5] | +0.51 ± 0.97 [2/5] | +0.55 ± 0.96 [2/5] |
| all | ensemble | bwd | +0.18 ± 0.57 [3/5] | +0.10 ± 0.77 [4/5] | −0.30 ± 0.33 [2/5] | +0.03 ± 0.52 [2/5] | −0.05 ± 0.63 [2/5] | +0.41 ± 0.64 [4/5] |
| all | per_expert | fwd | −1.21 ± 0.47 [1/5] | +0.28 ± 0.57 [4/5] | −1.15 ± 1.54 [2/5] | −0.39 ± 0.51 [2/5] | +1.11 ± 0.62 [4/5] | −0.14 ± 0.63 [3/5] |
| all | per_expert | bwd | −1.04 ± 0.60 [1/5] | +0.70 ± 0.35 [4/5] | −0.31 ± 1.02 [3/5] | +0.44 ± 0.76 [4/5] | +0.69 ± 0.34 [4/5] | −0.55 ± 1.11 [1/5] |
| 200 | ensemble | fwd | −0.96 ± 0.52 [1/5] | −0.14 ± 0.65 [3/5] | +0.74 ± 0.57 [4/5] | −0.61 ± 0.22 [1/5] | −0.51 ± 0.53 [1/5] | +0.35 ± 1.47 [3/5] |
| 200 | ensemble | bwd | −0.37 ± 0.67 [2/5] | −0.37 ± 0.58 [3/5] | +0.68 ± 0.60 [4/5] | +0.28 ± 0.46 [3/5] | −1.18 ± 0.54 [1/5] | +0.35 ± 0.82 [4/5] |
| 200 | per_expert | fwd | −0.27 ± 0.40 [1/5] | −0.24 ± 0.51 [3/5] | +0.11 ± 0.56 [2/5] | +0.94 ± 0.38 [4/5] | −0.05 ± 0.62 [3/5] | +0.09 ± 0.68 [2/5] |
| 200 | per_expert | bwd | −0.51 ± 0.31 [1/5] | +0.58 ± 0.43 [4/5] | −0.04 ± 0.93 [2/5] | +0.20 ± 0.23 [3/5] | +0.21 ± 0.62 [3/5] | −0.29 ± 0.79 [2/5] |

Size 64, art painting:

| images | loss | dir | `rmsnorm_attention`, r = 4 | `rmsnorm_attention`, r = 2 | `rmsnorm_attention`, r = 1 | `mean`, r = 4 | `mean`, r = 2 | `mean`, r = 1 |
|---|---|---|---|---|---|---|---|---|
| all | ensemble | fwd | +0.25 ± 0.73 [3/5] | −1.08 ± 0.69 [1/5] | −0.12 ± 0.55 [2/5] | −1.20 ± 0.40 [1/5] | −1.33 ± 0.64 [1/5] | −0.38 ± 0.59 [2/5] |
| all | ensemble | bwd | +0.40 ± 0.99 [2/5] | −2.54 ± 1.86 [2/5] | −0.54 ± 1.19 [1/5] | +0.21 ± 1.09 [3/5] | −2.42 ± 1.28 [1/5] | +0.84 ± 1.25 [2/5] |
| all | per_expert | fwd | −0.07 ± 0.51 [2/5] | +2.03 ± 1.52 [4/5] | −1.37 ± 2.54 [3/5] | +1.39 ± 1.02 [3/5] | +3.99 ± 2.15 [4/5] | +0.58 ± 0.71 [3/5] |
| all | per_expert | bwd | +0.02 ± 0.42 [3/5] | +1.32 ± 1.20 [4/5] | +3.46 ± 2.49 [3/5] | +1.51 ± 1.14 [4/5] | +1.24 ± 1.55 [3/5] | +1.45 ± 2.03 [3/5] |
| 200 | ensemble | fwd | −1.68 ± 2.16 [2/5] | −1.57 ± 1.46 [1/5] | +1.09 ± 2.83 [3/5] | −1.37 ± 1.15 [1/5] | −0.45 ± 0.65 [2/5] | +0.58 ± 2.58 [2/5] |
| 200 | ensemble | bwd | +0.71 ± 0.70 [3/5] | −0.62 ± 0.50 [1/5] | +1.81 ± 2.11 [3/5] | +0.40 ± 0.73 [4/5] | −1.03 ± 0.66 [2/5] | +1.73 ± 2.15 [3/5] |
| 200 | per_expert | fwd | +0.67 ± 0.80 [3/5] | +0.38 ± 0.38 [4/5] | +1.05 ± 0.62 [3/5] | +2.30 ± 1.70 [3/5] | +0.29 ± 1.25 [4/5] | +0.54 ± 1.29 [4/5] |
| 200 | per_expert | bwd | −0.37 ± 0.82 [2/5] | +0.82 ± 0.89 [4/5] | +2.61 ± 2.40 [3/5] | −0.45 ± 1.03 [2/5] | +0.03 ± 1.15 [1/5] | +1.23 ± 3.04 [4/5] |

Size 64, cartoon:

| images | loss | dir | `rmsnorm_attention`, r = 4 | `rmsnorm_attention`, r = 2 | `rmsnorm_attention`, r = 1 | `mean`, r = 4 | `mean`, r = 2 | `mean`, r = 1 |
|---|---|---|---|---|---|---|---|---|
| all | ensemble | fwd | −2.08 ± 1.66 [1/5] | −0.15 ± 1.06 [2/5] | −0.69 ± 1.27 [3/5] | −0.32 ± 1.28 [3/5] | +0.14 ± 1.32 [2/5] | +0.19 ± 1.09 [4/5] |
| all | ensemble | bwd | −1.99 ± 1.72 [1/5] | −0.36 ± 0.66 [3/5] | +0.33 ± 1.10 [2/5] | −2.18 ± 0.73 [1/5] | +0.44 ± 1.08 [4/5] | +0.42 ± 0.86 [3/5] |
| all | per_expert | fwd | −2.66 ± 0.66 [0/5] | +1.03 ± 1.28 [3/5] | +0.18 ± 0.62 [3/5] | −1.94 ± 0.62 [0/5] | +0.72 ± 1.42 [3/5] | −1.04 ± 1.14 [2/5] |
| all | per_expert | bwd | −3.13 ± 0.30 [0/5] | −0.52 ± 1.29 [2/5] | −1.66 ± 1.23 [1/5] | −0.21 ± 0.51 [2/5] | +0.32 ± 1.73 [3/5] | −1.30 ± 1.16 [3/5] |
| 200 | ensemble | fwd | −1.56 ± 1.38 [1/5] | −1.00 ± 0.98 [2/5] | +2.28 ± 0.88 [5/5] | −1.85 ± 1.26 [1/5] | −1.41 ± 0.92 [1/5] | +0.06 ± 1.60 [3/5] |
| 200 | ensemble | bwd | −1.19 ± 1.17 [2/5] | −1.06 ± 0.94 [1/5] | +0.70 ± 0.53 [3/5] | −0.22 ± 0.99 [1/5] | −2.78 ± 1.38 [1/5] | +0.89 ± 0.33 [5/5] |
| 200 | per_expert | fwd | −0.87 ± 0.63 [1/5] | +1.38 ± 1.21 [4/5] | +0.12 ± 1.17 [3/5] | +0.98 ± 1.22 [2/5] | +1.85 ± 1.35 [3/5] | −0.93 ± 0.86 [1/5] |
| 200 | per_expert | bwd | −0.45 ± 0.90 [2/5] | +0.94 ± 0.68 [4/5] | −0.77 ± 0.72 [2/5] | +0.89 ± 0.96 [4/5] | +0.65 ± 1.57 [3/5] | −0.75 ± 0.75 [2/5] |

Size 64, photo:

| images | loss | dir | `rmsnorm_attention`, r = 4 | `rmsnorm_attention`, r = 2 | `rmsnorm_attention`, r = 1 | `mean`, r = 4 | `mean`, r = 2 | `mean`, r = 1 |
|---|---|---|---|---|---|---|---|---|
| all | ensemble | fwd | +1.81 ± 0.61 [5/5] | +1.32 ± 1.48 [3/5] | +1.03 ± 1.51 [2/5] | +2.90 ± 1.01 [4/5] | +3.06 ± 1.97 [3/5] | +1.90 ± 2.36 [2/5] |
| all | ensemble | bwd | +0.39 ± 1.83 [2/5] | +2.57 ± 1.09 [5/5] | +0.36 ± 0.55 [4/5] | −0.49 ± 1.58 [2/5] | +2.99 ± 1.89 [3/5] | +1.71 ± 1.36 [4/5] |
| all | per_expert | fwd | −0.96 ± 1.15 [2/5] | −3.11 ± 1.80 [1/5] | −2.85 ± 3.07 [2/5] | +0.85 ± 0.62 [4/5] | −1.55 ± 1.84 [2/5] | +0.53 ± 0.94 [4/5] |
| all | per_expert | bwd | +0.86 ± 1.04 [2/5] | +0.70 ± 1.36 [2/5] | −0.89 ± 1.49 [2/5] | −0.03 ± 1.98 [3/5] | +1.11 ± 1.05 [4/5] | −0.29 ± 1.11 [2/5] |
| 200 | ensemble | fwd | −0.74 ± 1.34 [2/5] | +2.59 ± 1.65 [4/5] | −0.03 ± 1.09 [2/5] | −0.46 ± 0.95 [3/5] | +0.96 ± 2.26 [2/5] | +1.81 ± 1.28 [3/5] |
| 200 | ensemble | bwd | +0.57 ± 1.20 [2/5] | −0.26 ± 1.88 [2/5] | +0.01 ± 1.22 [3/5] | +0.05 ± 0.61 [2/5] | +0.03 ± 1.20 [3/5] | +0.68 ± 1.37 [3/5] |
| 200 | per_expert | fwd | −0.98 ± 0.64 [1/5] | −1.76 ± 1.32 [2/5] | +1.13 ± 1.61 [3/5] | +0.00 ± 0.87 [3/5] | −1.69 ± 1.42 [1/5] | +2.02 ± 1.59 [3/5] |
| 200 | per_expert | bwd | −1.00 ± 1.98 [2/5] | −0.25 ± 1.07 [1/5] | −1.16 ± 1.69 [3/5] | +0.81 ± 1.53 [3/5] | +0.25 ± 1.37 [3/5] | −0.17 ± 1.00 [3/5] |

Size 64, sketch:

| images | loss | dir | `rmsnorm_attention`, r = 4 | `rmsnorm_attention`, r = 2 | `rmsnorm_attention`, r = 1 | `mean`, r = 4 | `mean`, r = 2 | `mean`, r = 1 |
|---|---|---|---|---|---|---|---|---|
| all | ensemble | fwd | −0.87 ± 1.01 [2/5] | +1.01 ± 0.83 [4/5] | +1.39 ± 1.38 [3/5] | +1.58 ± 0.88 [4/5] | +0.15 ± 1.12 [3/5] | +0.48 ± 1.23 [2/5] |
| all | ensemble | bwd | +1.90 ± 1.17 [3/5] | +0.74 ± 1.10 [3/5] | −1.34 ± 0.88 [2/5] | +2.57 ± 1.81 [3/5] | −1.22 ± 2.32 [3/5] | −1.32 ± 0.81 [0/5] |
| all | per_expert | fwd | −1.14 ± 0.92 [1/5] | +1.18 ± 0.55 [5/5] | −0.56 ± 1.00 [1/5] | −1.86 ± 0.65 [1/5] | +1.27 ± 1.45 [3/5] | −0.66 ± 0.77 [3/5] |
| all | per_expert | bwd | −1.91 ± 2.38 [3/5] | +1.29 ± 1.00 [4/5] | −2.15 ± 2.14 [2/5] | +0.49 ± 1.06 [2/5] | +0.09 ± 0.51 [2/5] | −2.06 ± 2.67 [3/5] |
| 200 | ensemble | fwd | +0.12 ± 1.44 [2/5] | −0.60 ± 0.40 [2/5] | −0.38 ± 0.31 [1/5] | +1.25 ± 0.73 [4/5] | −1.15 ± 0.64 [1/5] | −1.06 ± 1.79 [1/5] |
| 200 | ensemble | bwd | −1.57 ± 1.45 [2/5] | +0.45 ± 1.52 [3/5] | +0.20 ± 0.83 [2/5] | +0.89 ± 0.97 [4/5] | −0.94 ± 1.85 [2/5] | −1.88 ± 1.62 [1/5] |
| 200 | per_expert | fwd | +0.11 ± 1.06 [3/5] | −0.96 ± 1.14 [2/5] | −1.87 ± 1.38 [2/5] | +0.46 ± 1.38 [3/5] | −0.64 ± 0.91 [2/5] | −1.28 ± 1.77 [3/5] |
| 200 | per_expert | bwd | −0.21 ± 1.10 [3/5] | +0.80 ± 1.09 [3/5] | −0.84 ± 1.89 [2/5] | −0.44 ± 1.18 [3/5] | −0.11 ± 1.58 [3/5] | −1.46 ± 1.98 [2/5] |

Size 128, four targets:

| images | loss | dir | `rmsnorm_attention`, r = 4 | `rmsnorm_attention`, r = 2 | `rmsnorm_attention`, r = 1 | `mean`, r = 4 | `mean`, r = 2 | `mean`, r = 1 |
|---|---|---|---|---|---|---|---|---|
| all | ensemble | fwd | +0.66 ± 0.86 [2/5] | −0.10 ± 0.41 [2/5] | −0.86 ± 0.59 [2/5] | +0.51 ± 0.31 [4/5] | +0.17 ± 0.73 [4/5] | +0.01 ± 0.29 [2/5] |
| all | ensemble | bwd | +0.20 ± 0.56 [3/5] | +0.19 ± 1.10 [2/5] | +0.07 ± 0.48 [4/5] | +0.73 ± 0.40 [3/5] | +0.35 ± 1.00 [3/5] | +0.86 ± 0.71 [3/5] |
| all | per_expert | fwd | −0.34 ± 0.62 [3/5] | −1.13 ± 1.08 [2/5] | −0.31 ± 1.17 [3/5] | +0.59 ± 0.83 [3/5] | +0.30 ± 0.64 [3/5] | −0.07 ± 0.25 [3/5] |
| all | per_expert | bwd | −0.97 ± 0.81 [2/5] | −0.96 ± 0.72 [1/5] | +0.75 ± 1.21 [3/5] | −0.42 ± 0.63 [3/5] | +0.95 ± 0.78 [3/5] | −0.50 ± 1.38 [3/5] |
| 200 | ensemble | fwd | +0.36 ± 0.73 [4/5] | +0.18 ± 0.82 [2/5] | +0.18 ± 0.62 [1/5] | −0.01 ± 0.72 [3/5] | −0.05 ± 0.74 [2/5] | −0.09 ± 0.54 [2/5] |
| 200 | ensemble | bwd | −0.43 ± 0.43 [3/5] | −0.55 ± 0.53 [2/5] | +0.69 ± 1.10 [2/5] | +0.08 ± 0.48 [3/5] | −0.67 ± 0.56 [2/5] | −0.47 ± 0.77 [2/5] |
| 200 | per_expert | fwd | +0.09 ± 0.71 [3/5] | −0.13 ± 0.39 [3/5] | +1.27 ± 0.77 [3/5] | −0.32 ± 1.11 [2/5] | −0.77 ± 0.68 [2/5] | +0.94 ± 0.35 [5/5] |
| 200 | per_expert | bwd | −0.42 ± 0.18 [1/5] | +0.43 ± 0.38 [3/5] | +2.23 ± 0.83 [5/5] | −0.06 ± 0.31 [2/5] | +0.42 ± 0.73 [3/5] | +1.35 ± 0.90 [4/5] |

Size 128, art painting:

| images | loss | dir | `rmsnorm_attention`, r = 4 | `rmsnorm_attention`, r = 2 | `rmsnorm_attention`, r = 1 | `mean`, r = 4 | `mean`, r = 2 | `mean`, r = 1 |
|---|---|---|---|---|---|---|---|---|
| all | ensemble | fwd | +0.77 ± 1.79 [3/5] | +0.28 ± 1.50 [2/5] | −1.31 ± 1.12 [1/5] | +1.04 ± 1.29 [4/5] | +1.25 ± 1.10 [4/5] | −2.73 ± 0.95 [0/5] |
| all | ensemble | bwd | +0.90 ± 0.63 [3/5] | +0.15 ± 1.81 [3/5] | +0.34 ± 1.85 [3/5] | +0.40 ± 0.88 [3/5] | +1.70 ± 2.07 [3/5] | −0.12 ± 1.91 [3/5] |
| all | per_expert | fwd | −0.10 ± 0.69 [2/5] | +1.15 ± 1.43 [4/5] | +2.97 ± 0.90 [5/5] | +0.32 ± 1.50 [4/5] | +1.95 ± 0.82 [4/5] | +1.56 ± 1.84 [4/5] |
| all | per_expert | bwd | −1.34 ± 0.82 [1/5] | +0.42 ± 1.72 [2/5] | +2.20 ± 2.65 [4/5] | −0.27 ± 1.47 [2/5] | +2.45 ± 1.45 [4/5] | −1.35 ± 2.45 [3/5] |
| 200 | ensemble | fwd | −2.07 ± 0.95 [0/5] | +0.23 ± 1.57 [2/5] | +0.40 ± 1.01 [3/5] | −0.62 ± 1.22 [2/5] | −0.04 ± 2.09 [3/5] | +0.93 ± 0.82 [4/5] |
| 200 | ensemble | bwd | −0.23 ± 0.71 [2/5] | −1.60 ± 1.20 [2/5] | −1.20 ± 1.45 [1/5] | −0.68 ± 1.55 [1/5] | −0.95 ± 0.96 [2/5] | −1.99 ± 1.31 [2/5] |
| 200 | per_expert | fwd | +0.15 ± 1.48 [3/5] | +1.57 ± 1.48 [3/5] | +3.86 ± 2.06 [3/5] | +0.16 ± 1.29 [3/5] | +1.79 ± 2.84 [3/5] | +3.14 ± 2.49 [4/5] |
| 200 | per_expert | bwd | −1.43 ± 0.70 [1/5] | +3.00 ± 1.72 [3/5] | +3.76 ± 1.52 [4/5] | −1.43 ± 0.28 [0/5] | +2.23 ± 0.71 [5/5] | +3.84 ± 1.49 [5/5] |

Size 128, cartoon:

| images | loss | dir | `rmsnorm_attention`, r = 4 | `rmsnorm_attention`, r = 2 | `rmsnorm_attention`, r = 1 | `mean`, r = 4 | `mean`, r = 2 | `mean`, r = 1 |
|---|---|---|---|---|---|---|---|---|
| all | ensemble | fwd | −0.05 ± 0.78 [3/5] | +0.45 ± 1.51 [3/5] | +0.66 ± 0.35 [5/5] | −0.03 ± 1.14 [3/5] | +0.13 ± 1.20 [3/5] | +0.71 ± 0.50 [3/5] |
| all | ensemble | bwd | −0.42 ± 1.25 [3/5] | +0.57 ± 1.65 [3/5] | +0.94 ± 0.55 [4/5] | −0.33 ± 0.77 [2/5] | +0.17 ± 0.98 [4/5] | −0.03 ± 1.26 [3/5] |
| all | per_expert | fwd | +0.84 ± 0.95 [2/5] | −0.91 ± 1.01 [2/5] | +0.50 ± 1.53 [2/5] | +1.87 ± 0.73 [5/5] | +0.23 ± 1.14 [2/5] | +0.12 ± 0.81 [2/5] |
| all | per_expert | bwd | −0.46 ± 1.74 [3/5] | −2.87 ± 1.36 [1/5] | +1.76 ± 1.96 [3/5] | −0.66 ± 1.28 [2/5] | +1.59 ± 0.76 [3/5] | +0.76 ± 1.44 [3/5] |
| 200 | ensemble | fwd | +0.16 ± 1.04 [2/5] | +1.24 ± 0.84 [3/5] | −0.06 ± 0.46 [4/5] | −1.06 ± 1.07 [3/5] | +0.81 ± 0.73 [4/5] | +0.03 ± 0.55 [3/5] |
| 200 | ensemble | bwd | −1.62 ± 1.28 [2/5] | +1.08 ± 1.16 [4/5] | +1.17 ± 0.60 [3/5] | −1.21 ± 0.59 [1/5] | +0.95 ± 0.69 [4/5] | −0.84 ± 0.77 [2/5] |
| 200 | per_expert | fwd | +0.54 ± 0.57 [3/5] | +0.29 ± 1.45 [2/5] | +0.52 ± 1.05 [4/5] | +0.98 ± 1.40 [4/5] | −1.06 ± 1.37 [1/5] | +0.11 ± 1.00 [3/5] |
| 200 | per_expert | bwd | −0.45 ± 0.89 [2/5] | −0.21 ± 1.37 [3/5] | +2.02 ± 0.69 [5/5] | −0.67 ± 1.04 [2/5] | +0.18 ± 1.10 [2/5] | +0.14 ± 0.60 [3/5] |

Size 128, photo:

| images | loss | dir | `rmsnorm_attention`, r = 4 | `rmsnorm_attention`, r = 2 | `rmsnorm_attention`, r = 1 | `mean`, r = 4 | `mean`, r = 2 | `mean`, r = 1 |
|---|---|---|---|---|---|---|---|---|
| all | ensemble | fwd | +1.77 ± 1.88 [3/5] | +0.52 ± 1.09 [2/5] | −1.67 ± 1.55 [1/5] | +2.59 ± 1.52 [4/5] | −0.40 ± 1.15 [1/5] | +1.25 ± 0.95 [3/5] |
| all | ensemble | bwd | +0.66 ± 0.90 [3/5] | +0.73 ± 1.13 [4/5] | −0.07 ± 0.98 [2/5] | +1.09 ± 1.55 [4/5] | +0.18 ± 0.89 [2/5] | +0.52 ± 2.04 [1/5] |
| all | per_expert | fwd | −1.48 ± 1.60 [2/5] | −3.42 ± 3.07 [1/5] | −1.94 ± 2.58 [2/5] | +0.39 ± 1.25 [4/5] | −0.66 ± 1.17 [2/5] | −0.08 ± 0.55 [2/5] |
| all | per_expert | bwd | −2.16 ± 1.33 [1/5] | −1.74 ± 1.12 [1/5] | −0.68 ± 2.16 [2/5] | −2.04 ± 0.88 [1/5] | +0.34 ± 2.22 [3/5] | +0.49 ± 1.47 [4/5] |
| 200 | ensemble | fwd | +1.88 ± 1.49 [5/5] | −0.08 ± 1.91 [3/5] | +1.05 ± 1.84 [2/5] | +1.20 ± 1.32 [3/5] | −0.48 ± 1.55 [2/5] | −1.54 ± 0.84 [1/5] |
| 200 | ensemble | bwd | +0.47 ± 1.44 [2/5] | +0.66 ± 0.92 [3/5] | +1.45 ± 1.87 [4/5] | −0.21 ± 0.85 [2/5] | −1.56 ± 1.75 [2/5] | −0.21 ± 1.93 [2/5] |
| 200 | per_expert | fwd | +0.05 ± 0.97 [3/5] | −0.55 ± 1.46 [2/5] | +0.42 ± 1.07 [1/5] | −0.95 ± 0.95 [2/5] | −1.26 ± 1.04 [1/5] | +0.47 ± 1.54 [1/5] |
| 200 | per_expert | bwd | −0.14 ± 0.55 [3/5] | +0.69 ± 1.33 [2/5] | +2.41 ± 2.22 [3/5] | +0.21 ± 0.65 [4/5] | +1.05 ± 2.15 [1/5] | −0.86 ± 1.91 [2/5] |

Size 128, sketch:

| images | loss | dir | `rmsnorm_attention`, r = 4 | `rmsnorm_attention`, r = 2 | `rmsnorm_attention`, r = 1 | `mean`, r = 4 | `mean`, r = 2 | `mean`, r = 1 |
|---|---|---|---|---|---|---|---|---|
| all | ensemble | fwd | +0.15 ± 0.85 [2/5] | −1.63 ± 1.74 [1/5] | −1.11 ± 1.22 [2/5] | −1.54 ± 1.60 [2/5] | −0.29 ± 0.66 [2/5] | +0.82 ± 0.34 [4/5] |
| all | ensemble | bwd | −0.37 ± 1.06 [3/5] | −0.71 ± 1.00 [2/5] | −0.95 ± 1.26 [3/5] | +1.75 ± 0.77 [4/5] | −0.64 ± 1.16 [3/5] | +3.07 ± 1.91 [5/5] |
| all | per_expert | fwd | −0.64 ± 0.46 [1/5] | −1.34 ± 0.43 [1/5] | −2.76 ± 1.72 [1/5] | −0.22 ± 1.12 [2/5] | −0.30 ± 0.72 [3/5] | −1.90 ± 2.20 [3/5] |
| all | per_expert | bwd | +0.09 ± 0.72 [3/5] | +0.33 ± 1.36 [3/5] | −0.27 ± 1.68 [3/5] | +1.28 ± 0.78 [3/5] | −0.58 ± 1.48 [3/5] | −1.92 ± 3.02 [3/5] |
| 200 | ensemble | fwd | +1.49 ± 1.53 [3/5] | −0.67 ± 0.51 [1/5] | −0.66 ± 0.55 [2/5] | +0.43 ± 1.00 [3/5] | −0.50 ± 0.74 [2/5] | +0.20 ± 0.97 [3/5] |
| 200 | ensemble | bwd | −0.32 ± 1.44 [3/5] | −2.36 ± 1.38 [2/5] | +1.33 ± 2.27 [3/5] | +2.43 ± 2.15 [3/5] | −1.11 ± 1.36 [3/5] | +1.18 ± 2.26 [3/5] |
| 200 | per_expert | fwd | −0.37 ± 2.44 [3/5] | −1.83 ± 0.33 [0/5] | +0.28 ± 0.71 [3/5] | −1.48 ± 2.36 [2/5] | −2.57 ± 2.18 [1/5] | +0.04 ± 0.51 [3/5] |
| 200 | per_expert | bwd | +0.34 ± 0.59 [4/5] | −1.76 ± 0.96 [1/5] | +0.75 ± 0.57 [3/5] | +1.67 ± 0.50 [5/5] | −1.77 ± 1.20 [1/5] | +2.29 ± 1.06 [4/5] |

### Trained arms against bagging

| size | target | arms | step 0 | trained − step 0, images all | trained − step 0, images 200 | cells | above zero | above by 2.78 SE | below by 2.78 SE |
|---|---|---|---|---|---|---|---|---|---|
| 64 | art painting | `rmsnorm_attention` | 19.11 ± 2.36 | +3.38 ± 1.66 [3/5] | +4.18 ± 1.90 [3/5] | 24 | 24 | 1 | 0 |
| 64 | art painting | `self` | 19.11 ± 2.36 | +3.24 ± 1.63 [3/5] | +3.77 ± 1.57 [4/5] | 24 | 23 | 1 | 0 |
| 64 | art painting | `mean` | 19.11 ± 2.36 | +3.73 ± 1.92 [4/5] | +4.09 ± 1.77 [4/5] | 24 | 24 | 1 | 0 |
| 64 | art painting | gate | 19.11 ± 2.36 | +0.53 ± 2.05 [3/5] | +0.57 ± 2.06 [3/5] | 12 | 12 | 0 | 0 |
| 64 | art painting | pooled `stream64x4`, phase 2 minus phase 1 | 21.53 ± 0.51 | +1.12 ± 0.40 [4/5] | +0.49 ± 0.58 [3/5] | 2 | 2 | 1 | 0 |
| 64 | art painting | pooled `stream64x15`, phase 2 minus phase 1 | 21.31 ± 0.56 | −0.37 ± 0.63 [1/5] | −0.14 ± 0.70 [2/5] | 2 | 0 | 0 | 0 |
| 64 | cartoon | `rmsnorm_attention` | 25.95 ± 1.07 | +1.71 ± 0.96 [4/5] | +1.45 ± 0.35 [5/5] | 24 | 24 | 2 | 0 |
| 64 | cartoon | `self` | 25.95 ± 1.07 | +2.69 ± 0.86 [5/5] | +1.58 ± 0.57 [5/5] | 24 | 23 | 9 | 0 |
| 64 | cartoon | `mean` | 25.95 ± 1.07 | +2.29 ± 1.13 [4/5] | +1.36 ± 0.56 [5/5] | 24 | 24 | 4 | 0 |
| 64 | cartoon | gate | 25.95 ± 1.07 | +0.01 ± 1.07 [2/5] | −0.73 ± 1.00 [2/5] | 12 | 4 | 0 | 0 |
| 64 | cartoon | pooled `stream64x4`, phase 2 minus phase 1 | 29.01 ± 1.51 | +3.11 ± 1.58 [3/5] | +1.14 ± 1.99 [3/5] | 2 | 2 | 0 | 0 |
| 64 | cartoon | pooled `stream64x15`, phase 2 minus phase 1 | 30.38 ± 1.92 | +0.98 ± 1.59 [4/5] | +2.38 ± 1.08 [4/5] | 2 | 2 | 0 | 0 |
| 64 | photo | `rmsnorm_attention` | 31.93 ± 1.57 | +4.19 ± 1.06 [5/5] | +3.59 ± 1.16 [5/5] | 24 | 23 | 10 | 0 |
| 64 | photo | `self` | 31.93 ± 1.57 | +4.09 ± 0.79 [5/5] | +3.74 ± 0.75 [5/5] | 24 | 24 | 14 | 0 |
| 64 | photo | `mean` | 31.93 ± 1.57 | +5.15 ± 1.24 [5/5] | +4.10 ± 1.23 [5/5] | 24 | 24 | 13 | 0 |
| 64 | photo | gate | 31.93 ± 1.57 | +2.56 ± 0.95 [4/5] | +2.14 ± 0.97 [4/5] | 12 | 12 | 6 | 0 |
| 64 | photo | pooled `stream64x4`, phase 2 minus phase 1 | 28.72 ± 0.95 | +8.02 ± 1.65 [5/5] | +4.39 ± 2.11 [5/5] | 2 | 2 | 1 | 0 |
| 64 | photo | pooled `stream64x15`, phase 2 minus phase 1 | 28.93 ± 1.08 | +7.62 ± 1.56 [5/5] | +1.91 ± 1.69 [4/5] | 2 | 2 | 1 | 0 |
| 64 | sketch | `rmsnorm_attention` | 24.57 ± 1.85 | +2.36 ± 1.14 [4/5] | +2.80 ± 1.22 [4/5] | 24 | 24 | 2 | 0 |
| 64 | sketch | `self` | 24.57 ± 1.85 | +2.40 ± 1.55 [4/5] | +3.19 ± 1.63 [4/5] | 24 | 24 | 0 | 0 |
| 64 | sketch | `mean` | 24.57 ± 1.85 | +2.36 ± 1.18 [5/5] | +2.67 ± 1.26 [4/5] | 24 | 24 | 2 | 0 |
| 64 | sketch | gate | 24.57 ± 1.85 | +2.78 ± 1.12 [5/5] | +2.86 ± 1.16 [5/5] | 12 | 12 | 2 | 0 |
| 64 | sketch | pooled `stream64x4`, phase 2 minus phase 1 | 28.69 ± 1.45 | −2.14 ± 1.26 [1/5] | +2.72 ± 1.56 [4/5] | 2 | 1 | 0 | 0 |
| 64 | sketch | pooled `stream64x15`, phase 2 minus phase 1 | 26.91 ± 1.47 | +1.49 ± 1.10 [4/5] | +2.74 ± 2.31 [4/5] | 2 | 2 | 0 | 0 |
| 64 | four targets | `rmsnorm_attention` | 25.39 ± 0.55 | +2.91 ± 0.58 [5/5] | +3.01 ± 0.56 [5/5] | 24 | 24 | 17 | 0 |
| 64 | four targets | `self` | 25.39 ± 0.55 | +3.10 ± 0.69 [5/5] | +3.07 ± 0.61 [5/5] | 24 | 24 | 19 | 0 |
| 64 | four targets | `mean` | 25.39 ± 0.55 | +3.38 ± 0.66 [5/5] | +3.05 ± 0.51 [5/5] | 24 | 24 | 16 | 0 |
| 64 | four targets | gate | 25.39 ± 0.55 | +1.47 ± 0.61 [4/5] | +1.21 ± 0.62 [3/5] | 12 | 12 | 1 | 0 |
| 64 | four targets | pooled `stream64x4`, phase 2 minus phase 1 | 26.99 ± 0.50 | +2.53 ± 0.51 [5/5] | +2.18 ± 1.04 [4/5] | 2 | 2 | 1 | 0 |
| 64 | four targets | pooled `stream64x15`, phase 2 minus phase 1 | 26.88 ± 0.24 | +2.43 ± 0.53 [5/5] | +1.73 ± 0.80 [4/5] | 2 | 2 | 1 | 0 |
| 128 | art painting | `rmsnorm_attention` | 19.25 ± 1.69 | +3.84 ± 1.34 [4/5] | +3.66 ± 1.11 [5/5] | 24 | 24 | 4 | 0 |
| 128 | art painting | `self` | 19.25 ± 1.69 | +3.31 ± 1.15 [4/5] | +3.12 ± 0.65 [5/5] | 24 | 24 | 9 | 0 |
| 128 | art painting | `mean` | 19.25 ± 1.69 | +3.82 ± 1.01 [5/5] | +3.66 ± 1.16 [5/5] | 24 | 24 | 5 | 0 |
| 128 | art painting | gate | 19.25 ± 1.69 | +1.00 ± 1.73 [4/5] | +0.85 ± 1.57 [4/5] | 12 | 12 | 0 | 0 |
| 128 | art painting | pooled `stream64x4`, phase 2 minus phase 1 | 22.44 ± 0.74 | +0.04 ± 0.99 [3/5] | +0.37 ± 0.45 [2/5] | 2 | 2 | 0 | 0 |
| 128 | art painting | pooled `stream64x15`, phase 2 minus phase 1 | 21.05 ± 0.37 | −0.06 ± 0.55 [2/5] | +0.50 ± 0.59 [3/5] | 2 | 1 | 0 | 0 |
| 128 | cartoon | `rmsnorm_attention` | 26.76 ± 2.17 | +1.86 ± 0.80 [4/5] | +1.22 ± 0.45 [4/5] | 24 | 21 | 4 | 0 |
| 128 | cartoon | `self` | 26.76 ± 2.17 | +1.77 ± 0.76 [4/5] | +0.83 ± 0.36 [4/5] | 24 | 21 | 3 | 0 |
| 128 | cartoon | `mean` | 26.76 ± 2.17 | +2.15 ± 0.69 [4/5] | +0.69 ± 0.43 [4/5] | 24 | 22 | 4 | 0 |
| 128 | cartoon | gate | 26.76 ± 2.17 | −0.82 ± 1.40 [1/5] | −1.60 ± 0.97 [1/5] | 12 | 0 | 0 | 0 |
| 128 | cartoon | pooled `stream64x4`, phase 2 minus phase 1 | 29.48 ± 0.81 | +2.36 ± 1.31 [4/5] | +1.68 ± 1.14 [4/5] | 2 | 2 | 0 | 0 |
| 128 | cartoon | pooled `stream64x15`, phase 2 minus phase 1 | 29.29 ± 1.27 | +2.87 ± 1.54 [4/5] | +1.97 ± 1.09 [4/5] | 2 | 2 | 0 | 0 |
| 128 | photo | `rmsnorm_attention` | 30.96 ± 2.27 | +4.97 ± 1.12 [5/5] | +5.29 ± 1.33 [5/5] | 24 | 24 | 14 | 0 |
| 128 | photo | `self` | 30.96 ± 2.27 | +5.76 ± 1.40 [5/5] | +4.60 ± 1.10 [5/5] | 24 | 24 | 15 | 0 |
| 128 | photo | `mean` | 30.96 ± 2.27 | +6.07 ± 1.57 [5/5] | +4.26 ± 1.20 [5/5] | 24 | 24 | 14 | 0 |
| 128 | photo | gate | 30.96 ± 2.27 | +5.46 ± 1.69 [5/5] | +5.18 ± 1.65 [5/5] | 12 | 12 | 11 | 0 |
| 128 | photo | pooled `stream64x4`, phase 2 minus phase 1 | 33.59 ± 1.90 | +3.82 ± 1.84 [4/5] | +1.24 ± 0.94 [4/5] | 2 | 2 | 0 | 0 |
| 128 | photo | pooled `stream64x15`, phase 2 minus phase 1 | 30.21 ± 1.81 | +7.01 ± 1.78 [5/5] | +4.80 ± 1.82 [5/5] | 2 | 2 | 1 | 0 |
| 128 | sketch | `rmsnorm_attention` | 24.90 ± 2.72 | +2.78 ± 2.27 [4/5] | +2.73 ± 1.97 [4/5] | 24 | 22 | 0 | 0 |
| 128 | sketch | `self` | 24.90 ± 2.72 | +3.55 ± 2.61 [4/5] | +3.05 ± 2.31 [4/5] | 24 | 24 | 0 | 0 |
| 128 | sketch | `mean` | 24.90 ± 2.72 | +3.51 ± 2.15 [4/5] | +3.12 ± 2.05 [4/5] | 24 | 24 | 1 | 0 |
| 128 | sketch | gate | 24.90 ± 2.72 | +2.16 ± 1.99 [2/5] | +1.76 ± 1.65 [3/5] | 12 | 12 | 0 | 0 |
| 128 | sketch | pooled `stream64x4`, phase 2 minus phase 1 | 29.56 ± 1.56 | −1.17 ± 0.97 [1/5] | +2.38 ± 1.70 [4/5] | 2 | 1 | 0 | 0 |
| 128 | sketch | pooled `stream64x15`, phase 2 minus phase 1 | 28.44 ± 1.46 | −0.04 ± 1.78 [2/5] | +1.55 ± 1.22 [3/5] | 2 | 1 | 0 | 0 |
| 128 | four targets | `rmsnorm_attention` | 25.47 ± 1.47 | +3.36 ± 0.89 [5/5] | +3.23 ± 0.71 [5/5] | 24 | 24 | 15 | 0 |
| 128 | four targets | `self` | 25.47 ± 1.47 | +3.60 ± 0.92 [5/5] | +2.90 ± 0.62 [5/5] | 24 | 24 | 19 | 0 |
| 128 | four targets | `mean` | 25.47 ± 1.47 | +3.89 ± 0.73 [5/5] | +2.93 ± 0.67 [5/5] | 24 | 24 | 20 | 0 |
| 128 | four targets | gate | 25.47 ± 1.47 | +1.95 ± 0.75 [5/5] | +1.55 ± 0.69 [4/5] | 12 | 12 | 2 | 0 |
| 128 | four targets | pooled `stream64x4`, phase 2 minus phase 1 | 28.77 ± 0.67 | +1.26 ± 0.75 [4/5] | +1.42 ± 0.36 [5/5] | 2 | 2 | 1 | 0 |
| 128 | four targets | pooled `stream64x15`, phase 2 minus phase 1 | 27.25 ± 0.53 | +2.44 ± 0.28 [5/5] | +2.21 ± 0.61 [5/5] | 2 | 2 | 2 | 0 |

The trained channel is above bagging, and `self` is above it by as much as
the mixers that communicate. Averaged over the four targets at size 64 and
over the arms with all images, `rmsnorm_attention` is 2.91 ± 0.58 above
step 0, `self` 3.10 ± 0.69 and `mean` 3.38 ± 0.66; at size 128 the values
are 3.36 ± 0.89, 3.60 ± 0.92 and 3.89 ± 0.73. With 200 images they are 2.90
to 3.23 at both sizes. All 24 cells of every mixer are above zero in those
averages, and 15 to 20 of them are established. For a single target the
gain is established in fewer cells, because bagging itself varies so much
between seeds. The gain does not come from the epoch pick alone: at the
last epoch, with nothing picked, the channel arms are 2.03 to 2.95 above
step 0 (table under "Where the runs are read"). Since `self` gains the same
amount, the gain is an effect of training a decoder into each expert on the
source images, not of one expert hearing another.

The gate gains less: 1.21 to 1.95 over the four targets, established in 3
of its 24 cells. Phase 2 raises the pooled models by 1.26 to 2.53.

| size | target | arm | accuracy | arm − bagging |
|---|---|---|---|---|
| 64 | art painting | `all-per_expert-fwd-mean-r2` | 25.08 ± 1.21 | +5.97 ± 2.85 [4/5] |
| 64 | art painting | `all-per_expert-bwd-self-r1` | 18.89 ± 2.03 | −0.22 ± 0.63 [3/5] |
| 64 | cartoon | `all-per_expert-fwd-self-r4` | 30.90 ± 1.05 | +4.95 ± 1.59 [5/5] |
| 64 | cartoon | `200-moe-stage3-w8` | 23.95 ± 0.85 | −2.00 ± 1.40 [1/5] |
| 64 | photo | `200-per_expert-bwd-mean-r4` | 40.01 ± 1.04 | +8.09 ± 2.54 [5/5] |
| 64 | photo | `all-per_expert-fwd-rmsnorm_attention-r1` | 29.65 ± 3.60 | −2.28 ± 3.13 [2/5] |
| 64 | sketch | `all-ensemble-fwd-mean-r4` | 29.55 ± 0.60 | +4.98 ± 1.53 [5/5] |
| 64 | sketch | `all-ensemble-bwd-mean-r2` | 24.73 ± 2.25 | +0.15 ± 2.61 [3/5] |
| 128 | art painting | `all-per_expert-bwd-rmsnorm_attention-r1` | 25.82 ± 2.52 | +6.58 ± 2.82 [5/5] |
| 128 | art painting | `200-moe-stage1-w2` | 19.47 ± 0.34 | +0.22 ± 1.85 [3/5] |
| 128 | cartoon | `all-per_expert-fwd-mean-r4` | 32.04 ± 1.32 | +5.29 ± 0.96 [5/5] |
| 128 | cartoon | `200-moe-stage3-w2` | 24.50 ± 1.24 | −2.26 ± 1.10 [1/5] |
| 128 | photo | `all-per_expert-bwd-self-r4` | 41.35 ± 0.65 | +10.39 ± 2.10 [5/5] |
| 128 | photo | `200-ensemble-fwd-mean-r1` | 31.15 ± 2.68 | +0.18 ± 0.59 [2/5] |
| 128 | sketch | `200-per_expert-bwd-mean-r4` | 31.33 ± 0.53 | +6.43 ± 2.57 [5/5] |
| 128 | sketch | `all-per_expert-fwd-rmsnorm_attention-r1` | 24.12 ± 1.43 | −0.79 ± 2.27 [2/5] |

Few arms fall below bagging. On each target the lowest of the 84 trained
arms is at most 2.28 below it, and no arm is established below it. On
cartoon at size 128 all 12 gate arms are below bagging, none by an
established amount.

### The channel against the gate

| size | target | images | width | `stage1` | `stage2` | `stage3` |
|---|---|---|---|---|---|---|
| 64 | art painting | all | 2 | 19.48 ± 0.61 | 20.03 ± 0.59 | 19.50 ± 0.57 |
| 64 | art painting | all | 8 | 19.52 ± 0.56 | 19.49 ± 0.61 | 19.81 ± 0.46 |
| 64 | art painting | 200 | 2 | 19.21 ± 0.65 | 19.19 ± 0.54 | 20.77 ± 1.31 |
| 64 | art painting | 200 | 8 | 19.62 ± 0.55 | 19.46 ± 0.51 | 19.84 ± 0.63 |
| 64 | cartoon | all | 2 | 26.94 ± 0.61 | 26.74 ± 0.89 | 24.88 ± 0.32 |
| 64 | cartoon | all | 8 | 26.92 ± 0.72 | 25.78 ± 0.47 | 24.52 ± 0.33 |
| 64 | cartoon | 200 | 2 | 25.61 ± 1.23 | 26.11 ± 0.63 | 25.00 ± 0.90 |
| 64 | cartoon | 200 | 8 | 25.10 ± 1.27 | 25.54 ± 0.80 | 23.95 ± 0.85 |
| 64 | photo | all | 2 | 34.91 ± 1.16 | 35.12 ± 1.17 | 32.51 ± 1.91 |
| 64 | photo | all | 8 | 35.00 ± 0.96 | 35.20 ± 1.15 | 34.19 ± 1.32 |
| 64 | photo | 200 | 2 | 34.57 ± 1.46 | 34.36 ± 1.17 | 33.09 ± 1.74 |
| 64 | photo | 200 | 8 | 34.30 ± 1.03 | 34.41 ± 1.00 | 33.68 ± 1.35 |
| 64 | sketch | all | 2 | 27.28 ± 1.30 | 27.87 ± 1.52 | 27.61 ± 1.25 |
| 64 | sketch | all | 8 | 26.98 ± 1.35 | 26.91 ± 1.59 | 27.45 ± 1.39 |
| 64 | sketch | 200 | 2 | 27.44 ± 1.36 | 27.43 ± 1.25 | 27.60 ± 1.18 |
| 64 | sketch | 200 | 8 | 27.30 ± 1.36 | 27.42 ± 1.29 | 27.39 ± 1.25 |
| 64 | four targets | all | 2 | 27.15 ± 0.34 | 27.44 ± 0.41 | 26.13 ± 0.36 |
| 64 | four targets | all | 8 | 27.10 ± 0.39 | 26.84 ± 0.34 | 26.49 ± 0.25 |
| 64 | four targets | 200 | 2 | 26.71 ± 0.44 | 26.77 ± 0.33 | 26.61 ± 0.17 |
| 64 | four targets | 200 | 8 | 26.58 ± 0.47 | 26.71 ± 0.31 | 26.22 ± 0.38 |
| 128 | art painting | all | 2 | 19.80 ± 0.27 | 20.34 ± 0.22 | 20.31 ± 0.12 |
| 128 | art painting | all | 8 | 20.16 ± 0.35 | 20.62 ± 0.13 | 20.28 ± 0.07 |
| 128 | art painting | 200 | 2 | 19.47 ± 0.34 | 19.78 ± 0.29 | 21.69 ± 0.83 |
| 128 | art painting | 200 | 8 | 19.70 ± 0.33 | 19.99 ± 0.22 | 19.98 ± 0.19 |
| 128 | cartoon | all | 2 | 26.43 ± 1.89 | 26.28 ± 1.71 | 24.63 ± 1.49 |
| 128 | cartoon | all | 8 | 26.38 ± 1.65 | 26.48 ± 1.61 | 25.46 ± 1.51 |
| 128 | cartoon | 200 | 2 | 25.23 ± 1.77 | 25.54 ± 1.40 | 24.50 ± 1.24 |
| 128 | cartoon | 200 | 8 | 25.11 ± 1.61 | 25.67 ± 1.54 | 24.94 ± 1.38 |
| 128 | photo | all | 2 | 36.88 ± 1.10 | 36.38 ± 0.95 | 35.91 ± 0.93 |
| 128 | photo | all | 8 | 36.35 ± 1.28 | 36.42 ± 1.04 | 36.58 ± 0.80 |
| 128 | photo | 200 | 2 | 36.69 ± 0.97 | 36.61 ± 0.90 | 35.52 ± 0.56 |
| 128 | photo | 200 | 8 | 35.17 ± 0.82 | 36.28 ± 1.20 | 36.58 ± 0.99 |
| 128 | sketch | all | 2 | 26.90 ± 1.88 | 27.14 ± 2.02 | 27.01 ± 1.99 |
| 128 | sketch | all | 8 | 26.95 ± 1.91 | 26.78 ± 2.15 | 27.60 ± 1.79 |
| 128 | sketch | 200 | 2 | 27.05 ± 1.91 | 26.70 ± 2.02 | 26.18 ± 2.17 |
| 128 | sketch | 200 | 8 | 26.90 ± 1.96 | 26.56 ± 2.09 | 26.57 ± 2.02 |
| 128 | four targets | all | 2 | 27.50 ± 0.89 | 27.53 ± 0.84 | 26.96 ± 0.77 |
| 128 | four targets | all | 8 | 27.46 ± 0.95 | 27.57 ± 0.93 | 27.48 ± 0.78 |
| 128 | four targets | 200 | 2 | 27.11 ± 0.79 | 27.16 ± 0.88 | 26.97 ± 0.90 |
| 128 | four targets | 200 | 8 | 26.72 ± 0.70 | 27.12 ± 1.02 | 27.02 ± 0.96 |

| size | target | images | taper r | gate width | gate | `rmsnorm_attention` − gate | `self` − gate | `mean` − gate | picked channel arm − picked gate arm |
|---|---|---|---|---|---|---|---|---|---|
| 64 | art painting | all | 4 | 8 | 19.61 ± 0.52 | +3.46 ± 0.68 [5/5] | +3.31 ± 0.79 [5/5] | +3.79 ± 1.00 [5/5] | +3.79 ± 1.70 [5/5] |
| 64 | art painting | all | 1 | 2 | 19.67 ± 0.50 | +2.15 ± 1.72 [4/5] | +1.79 ± 1.63 [4/5] | +2.42 ± 2.00 [4/5] | +2.08 ± 1.90 [4/5] |
| 64 | art painting | 200 | 4 | 8 | 19.64 ± 0.54 | +3.62 ± 0.87 [5/5] | +3.79 ± 1.05 [5/5] | +4.01 ± 0.64 [5/5] | +4.94 ± 0.72 [5/5] |
| 64 | art painting | 200 | 1 | 2 | 19.73 ± 0.82 | +2.93 ± 1.82 [4/5] | +1.29 ± 1.66 [3/5] | +2.31 ± 1.82 [4/5] | +3.06 ± 1.76 [4/5] |
| 64 | cartoon | all | 4 | 8 | 25.74 ± 0.39 | +2.02 ± 0.43 [5/5] | +4.48 ± 0.40 [5/5] | +3.32 ± 0.55 [5/5] | +3.99 ± 0.51 [5/5] |
| 64 | cartoon | all | 1 | 2 | 26.19 ± 0.51 | +0.81 ± 1.08 [3/5] | +1.27 ± 0.45 [4/5] | +0.84 ± 0.85 [4/5] | +0.90 ± 0.91 [4/5] |
| 64 | cartoon | 200 | 4 | 8 | 24.86 ± 0.83 | +2.13 ± 0.85 [4/5] | +3.14 ± 0.75 [5/5] | +3.09 ± 0.73 [5/5] | +3.59 ± 1.37 [5/5] |
| 64 | cartoon | 200 | 1 | 2 | 25.57 ± 0.68 | +2.07 ± 0.87 [4/5] | +1.49 ± 0.47 [5/5] | +1.31 ± 0.65 [4/5] | +2.79 ± 1.40 [4/5] |
| 64 | photo | all | 4 | 8 | 34.80 ± 1.11 | +3.57 ± 1.11 [4/5] | +3.04 ± 1.55 [4/5] | +3.85 ± 0.99 [5/5] | +3.71 ± 1.45 [5/5] |
| 64 | photo | all | 1 | 2 | 34.18 ± 1.37 | −0.63 ± 0.72 [2/5] | −0.04 ± 0.96 [1/5] | +0.92 ± 0.70 [4/5] | +1.68 ± 0.72 [4/5] |
| 64 | photo | 200 | 4 | 8 | 34.13 ± 1.10 | +2.82 ± 1.08 [4/5] | +3.36 ± 1.34 [4/5] | +3.46 ± 1.42 [4/5] | +5.60 ± 1.95 [5/5] |
| 64 | photo | 200 | 1 | 2 | 34.01 ± 1.42 | −0.54 ± 1.00 [2/5] | −0.53 ± 1.11 [1/5] | +0.55 ± 0.85 [3/5] | +0.23 ± 0.76 [3/5] |
| 64 | sketch | all | 4 | 8 | 27.11 ± 1.41 | +0.26 ± 1.10 [2/5] | +0.77 ± 1.26 [2/5] | +1.46 ± 1.25 [4/5] | +1.93 ± 1.39 [3/5] |
| 64 | sketch | all | 1 | 2 | 27.59 ± 1.33 | −1.71 ± 1.46 [1/5] | −1.04 ± 1.47 [1/5] | −1.93 ± 1.74 [1/5] | +0.11 ± 1.16 [2/5] |
| 64 | sketch | 200 | 4 | 8 | 27.37 ± 1.27 | −0.08 ± 0.87 [3/5] | +0.30 ± 1.05 [2/5] | +0.85 ± 1.46 [2/5] | +1.52 ± 0.43 [5/5] |
| 64 | sketch | 200 | 1 | 2 | 27.49 ± 1.26 | −0.57 ± 1.13 [2/5] | +0.16 ± 1.40 [2/5] | −1.26 ± 1.79 [2/5] | +0.24 ± 1.59 [3/5] |
| 64 | four targets | all | 4 | 8 | 26.81 ± 0.29 | +2.33 ± 0.08 [5/5] | +2.90 ± 0.25 [5/5] | +3.10 ± 0.27 [5/5] | +3.35 ± 0.22 [5/5] |
| 64 | four targets | all | 1 | 2 | 26.91 ± 0.30 | +0.16 ± 0.61 [2/5] | +0.49 ± 0.27 [4/5] | +0.56 ± 0.74 [3/5] | +1.19 ± 0.53 [4/5] |
| 64 | four targets | 200 | 4 | 8 | 26.50 ± 0.35 | +2.12 ± 0.22 [5/5] | +2.65 ± 0.23 [5/5] | +2.85 ± 0.36 [5/5] | +3.91 ± 0.75 [5/5] |
| 64 | four targets | 200 | 1 | 2 | 26.70 ± 0.27 | +0.97 ± 0.62 [3/5] | +0.60 ± 0.37 [4/5] | +0.73 ± 0.80 [3/5] | +1.58 ± 0.74 [4/5] |
| 128 | art painting | all | 4 | 8 | 20.35 ± 0.15 | +2.72 ± 0.34 [5/5] | +2.66 ± 0.33 [5/5] | +3.03 ± 0.39 [5/5] | +3.23 ± 1.21 [5/5] |
| 128 | art painting | all | 1 | 2 | 20.15 ± 0.17 | +3.51 ± 1.46 [4/5] | +2.46 ± 1.01 [4/5] | +1.80 ± 1.73 [3/5] | +5.25 ± 0.41 [5/5] |
| 128 | art painting | 200 | 4 | 8 | 19.89 ± 0.19 | +3.39 ± 0.31 [5/5] | +4.29 ± 0.70 [5/5] | +3.65 ± 0.21 [5/5] | +3.76 ± 0.82 [5/5] |
| 128 | art painting | 200 | 1 | 2 | 20.31 ± 0.30 | +2.02 ± 1.04 [3/5] | +0.31 ± 1.20 [3/5] | +1.79 ± 1.41 [3/5] | +4.46 ± 1.34 [4/5] |
| 128 | cartoon | all | 4 | 8 | 26.11 ± 1.58 | +3.38 ± 1.00 [5/5] | +3.40 ± 1.18 [5/5] | +3.61 ± 1.18 [5/5] | +5.67 ± 0.91 [5/5] |
| 128 | cartoon | all | 1 | 2 | 25.78 ± 1.69 | +2.40 ± 0.66 [5/5] | +1.43 ± 1.61 [4/5] | +1.82 ± 1.02 [4/5] | +0.97 ± 1.16 [3/5] |
| 128 | cartoon | 200 | 4 | 8 | 25.24 ± 1.42 | +2.23 ± 0.88 [4/5] | +2.58 ± 0.92 [4/5] | +2.09 ± 0.81 [4/5] | +3.36 ± 1.21 [4/5] |
| 128 | cartoon | 200 | 1 | 2 | 25.09 ± 1.44 | +3.12 ± 0.82 [5/5] | +2.21 ± 1.04 [4/5] | +2.06 ± 0.73 [4/5] | +3.71 ± 1.24 [5/5] |
| 128 | photo | all | 4 | 8 | 36.45 ± 1.01 | +1.69 ± 0.54 [4/5] | +2.00 ± 0.85 [5/5] | +2.51 ± 0.47 [5/5] | +5.00 ± 1.19 [5/5] |
| 128 | photo | all | 1 | 2 | 36.39 ± 0.98 | −2.85 ± 1.93 [1/5] | −1.77 ± 0.99 [1/5] | −1.22 ± 0.56 [1/5] | −1.02 ± 0.76 [2/5] |
| 128 | photo | 200 | 4 | 8 | 36.01 ± 0.93 | +2.36 ± 0.38 [5/5] | +1.79 ± 0.68 [4/5] | +1.85 ± 0.38 [5/5] | +4.30 ± 1.07 [5/5] |
| 128 | photo | 200 | 1 | 2 | 36.28 ± 0.68 | −2.21 ± 1.68 [2/5] | −3.54 ± 1.81 [1/5] | −4.08 ± 1.20 [1/5] | −2.47 ± 1.49 [2/5] |
| 128 | sketch | all | 4 | 8 | 27.11 ± 1.95 | +2.04 ± 1.02 [5/5] | +2.23 ± 1.40 [4/5] | +2.54 ± 1.38 [4/5] | +3.53 ± 1.03 [5/5] |
| 128 | sketch | all | 1 | 2 | 27.02 ± 1.95 | −1.59 ± 1.42 [1/5] | −0.32 ± 1.05 [2/5] | −0.31 ± 1.25 [3/5] | +1.41 ± 1.41 [3/5] |
| 128 | sketch | 200 | 4 | 8 | 26.68 ± 2.01 | +1.72 ± 1.72 [4/5] | +1.44 ± 1.87 [3/5] | +2.20 ± 1.80 [3/5] | +4.76 ± 1.67 [5/5] |
| 128 | sketch | 200 | 1 | 2 | 26.64 ± 2.01 | −0.20 ± 1.37 [3/5] | −0.63 ± 0.75 [2/5] | +0.30 ± 1.83 [3/5] | +2.79 ± 1.39 [4/5] |
| 128 | four targets | all | 4 | 8 | 27.50 ± 0.88 | +2.46 ± 0.55 [5/5] | +2.57 ± 0.60 [5/5] | +2.92 ± 0.43 [5/5] | +4.36 ± 0.72 [5/5] |
| 128 | four targets | all | 1 | 2 | 27.33 ± 0.83 | +0.36 ± 0.89 [4/5] | +0.45 ± 0.49 [3/5] | +0.53 ± 0.50 [3/5] | +1.65 ± 0.31 [5/5] |
| 128 | four targets | 200 | 4 | 8 | 26.95 ± 0.89 | +2.43 ± 0.29 [5/5] | +2.53 ± 0.24 [5/5] | +2.45 ± 0.41 [5/5] | +4.04 ± 0.24 [5/5] |
| 128 | four targets | 200 | 1 | 2 | 27.08 ± 0.85 | +0.68 ± 0.89 [3/5] | −0.41 ± 0.81 [2/5] | +0.02 ± 0.74 [3/5] | +2.12 ± 0.91 [4/5] |

At r = 4 against width 8 the channel is above the gate: over the four
targets with all images by 2.33 ± 0.08 for `rmsnorm_attention`, 2.90 ± 0.25
for `self` and 3.10 ± 0.27 for `mean` at size 64, and by 2.46 ± 0.55,
2.57 ± 0.60 and 2.92 ± 0.43 at size 128; with 200 images by 2.12 to 2.85.
At r = 1 against width 2 the differences over the four targets are −0.41 to
0.97 and none is established; on photo at size 128 the channel is below the
gate there. The advantage over the gate at r = 4 is again as large for
`self` as for the mixers that communicate. The last column picks, for each
target, the channel arm and the gate arm with the highest joint_val score;
the channel is picked among 12 arms and the gate among 3, which favours the
channel.

### The channel against the pooled models

| size | target | bagging | `stream64x4` | `stream64x15` | `stream64x15` − `stream64x4` | `stream64x4` − bagging |
|---|---|---|---|---|---|---|
| 64 | art painting | 19.11 ± 2.36 | 21.53 ± 0.51 | 21.31 ± 0.56 | −0.22 ± 0.63 [2/5] | +2.42 ± 2.57 [3/5] |
| 64 | cartoon | 25.95 ± 1.07 | 29.01 ± 1.51 | 30.38 ± 1.92 | +1.36 ± 1.55 [3/5] | +3.06 ± 2.51 [3/5] |
| 64 | photo | 31.93 ± 1.57 | 28.72 ± 0.95 | 28.93 ± 1.08 | +0.21 ± 1.04 [3/5] | −3.20 ± 2.47 [1/5] |
| 64 | sketch | 24.57 ± 1.85 | 28.69 ± 1.45 | 26.91 ± 1.47 | −1.79 ± 1.21 [1/5] | +4.12 ± 2.54 [4/5] |
| 64 | four targets | 25.39 ± 0.55 | 26.99 ± 0.50 | 26.88 ± 0.24 | −0.11 ± 0.40 [2/5] | +1.60 ± 0.80 [4/5] |
| 128 | art painting | 19.25 ± 1.69 | 22.44 ± 0.74 | 21.05 ± 0.37 | −1.39 ± 0.91 [1/5] | +3.19 ± 2.22 [4/5] |
| 128 | cartoon | 26.76 ± 2.17 | 29.48 ± 0.81 | 29.29 ± 1.27 | −0.19 ± 0.96 [2/5] | +2.72 ± 2.48 [3/5] |
| 128 | photo | 30.96 ± 2.27 | 33.59 ± 1.90 | 30.21 ± 1.81 | −3.39 ± 3.39 [2/5] | +2.63 ± 3.38 [3/5] |
| 128 | sketch | 24.90 ± 2.72 | 29.56 ± 1.56 | 28.44 ± 1.46 | −1.12 ± 2.02 [3/5] | +4.65 ± 2.25 [4/5] |
| 128 | four targets | 25.47 ± 1.47 | 28.77 ± 0.67 | 27.25 ± 0.53 | −1.52 ± 0.92 [1/5] | +3.30 ± 2.08 [3/5] |

The pooled model with 15 blocks per stage is not better than the one with
4. After phase 1 the difference over the four targets is −0.11 ± 0.40 at
size 64 and −1.52 ± 0.92 at size 128. After phase 2 it is −0.21 ± 0.67 and
−0.57 ± 0.80 at size 64 and −0.34 ± 0.75 and −0.73 ± 0.64 at size 128. None
of these is established. On art painting the larger model is established
lower after phase 2 with all images at size 64 (−1.72 ± 0.55) and at both
image counts at size 128.

| size | target | images | `stream64x4` | phase 2 − phase 1 | `stream64x15` | phase 2 − phase 1 | `stream64x15` − `stream64x4` |
|---|---|---|---|---|---|---|---|
| 64 | art painting | all | 22.65 ± 0.50 | +1.12 ± 0.40 [4/5] | 20.93 ± 0.39 | −0.37 ± 0.63 [1/5] | −1.72 ± 0.55 [0/5] |
| 64 | art painting | 200 | 22.02 ± 0.37 | +0.49 ± 0.58 [3/5] | 21.17 ± 0.20 | −0.14 ± 0.70 [2/5] | −0.85 ± 0.53 [2/5] |
| 64 | cartoon | all | 32.12 ± 0.86 | +3.11 ± 1.58 [3/5] | 31.36 ± 1.43 | +0.98 ± 1.59 [4/5] | −0.76 ± 1.40 [2/5] |
| 64 | cartoon | 200 | 30.15 ± 0.74 | +1.14 ± 1.99 [3/5] | 32.76 ± 1.51 | +2.38 ± 1.08 [4/5] | +2.61 ± 1.43 [4/5] |
| 64 | photo | all | 36.74 ± 0.88 | +8.02 ± 1.65 [5/5] | 36.55 ± 1.29 | +7.62 ± 1.56 [5/5] | −0.20 ± 1.67 [3/5] |
| 64 | photo | 200 | 33.11 ± 1.68 | +4.39 ± 2.11 [5/5] | 30.85 ± 0.84 | +1.91 ± 1.69 [4/5] | −2.27 ± 2.00 [2/5] |
| 64 | sketch | all | 26.55 ± 1.97 | −2.14 ± 1.26 [1/5] | 28.40 ± 1.54 | +1.49 ± 1.10 [4/5] | +1.84 ± 1.49 [4/5] |
| 64 | sketch | 200 | 31.42 ± 0.66 | +2.72 ± 1.56 [4/5] | 29.65 ± 2.26 | +2.74 ± 2.31 [4/5] | −1.77 ± 1.77 [2/5] |
| 64 | four targets | all | 29.52 ± 0.65 | +2.53 ± 0.51 [5/5] | 29.31 ± 0.39 | +2.43 ± 0.53 [5/5] | −0.21 ± 0.67 [2/5] |
| 64 | four targets | 200 | 29.17 ± 0.62 | +2.18 ± 1.04 [4/5] | 28.61 ± 0.61 | +1.73 ± 0.80 [4/5] | −0.57 ± 0.80 [1/5] |
| 128 | art painting | all | 22.48 ± 0.43 | +0.04 ± 0.99 [3/5] | 20.99 ± 0.23 | −0.06 ± 0.55 [2/5] | −1.50 ± 0.34 [0/5] |
| 128 | art painting | 200 | 22.81 ± 0.60 | +0.37 ± 0.45 [2/5] | 21.55 ± 0.54 | +0.50 ± 0.59 [3/5] | −1.26 ± 0.37 [0/5] |
| 128 | cartoon | all | 31.84 ± 0.62 | +2.36 ± 1.31 [4/5] | 32.16 ± 0.78 | +2.87 ± 1.54 [4/5] | +0.32 ± 0.65 [2/5] |
| 128 | cartoon | 200 | 31.15 ± 0.64 | +1.68 ± 1.14 [4/5] | 31.27 ± 0.48 | +1.97 ± 1.09 [4/5] | +0.11 ± 0.63 [3/5] |
| 128 | photo | all | 37.41 ± 0.75 | +3.82 ± 1.84 [4/5] | 37.21 ± 0.68 | +7.01 ± 1.78 [5/5] | −0.20 ± 1.23 [4/5] |
| 128 | photo | 200 | 34.83 ± 1.19 | +1.24 ± 0.94 [4/5] | 35.01 ± 1.02 | +4.80 ± 1.82 [5/5] | +0.18 ± 1.64 [3/5] |
| 128 | sketch | all | 28.38 ± 0.86 | −1.17 ± 0.97 [1/5] | 28.40 ± 1.77 | −0.04 ± 1.78 [2/5] | +0.02 ± 2.55 [3/5] |
| 128 | sketch | 200 | 31.94 ± 1.27 | +2.38 ± 1.70 [4/5] | 29.99 ± 0.93 | +1.55 ± 1.22 [3/5] | −1.95 ± 1.17 [1/5] |
| 128 | four targets | all | 30.03 ± 0.51 | +1.26 ± 0.75 [4/5] | 29.69 ± 0.33 | +2.44 ± 0.28 [5/5] | −0.34 ± 0.75 [2/5] |
| 128 | four targets | 200 | 30.18 ± 0.56 | +1.42 ± 0.36 [5/5] | 29.45 ± 0.55 | +2.21 ± 0.61 [5/5] | −0.73 ± 0.64 [1/5] |

| size | target | images | channel | accuracy | − `stream64x4`, phase 1 | − `stream64x15`, phase 1 | − `stream64x4`, phase 2 | − `stream64x15`, phase 2 |
|---|---|---|---|---|---|---|---|---|
| 64 | art painting | all | average of the 36 arms | 22.56 ± 0.95 | +1.03 ± 1.25 [3/5] | +1.25 ± 0.86 [4/5] | −0.09 ± 1.21 [3/5] | +1.62 ± 0.99 [3/5] |
| 64 | art painting | all | arm picked by joint_val | 22.11 ± 1.74 | +0.58 ± 1.99 [3/5] | +0.81 ± 1.49 [3/5] | −0.54 ± 1.88 [3/5] | +1.18 ± 1.66 [3/5] |
| 64 | art painting | 200 | average of the 36 arms | 23.12 ± 0.88 | +1.60 ± 1.18 [4/5] | +1.82 ± 0.77 [4/5] | +1.11 ± 0.88 [4/5] | +1.96 ± 0.84 [4/5] |
| 64 | art painting | 200 | arm picked by joint_val | 24.80 ± 1.01 | +3.27 ± 1.23 [4/5] | +3.49 ± 1.02 [5/5] | +2.78 ± 1.13 [4/5] | +3.63 ± 0.92 [5/5] |
| 64 | cartoon | all | average of the 36 arms | 28.18 ± 0.66 | −0.83 ± 1.71 [2/5] | −2.20 ± 2.43 [2/5] | −3.94 ± 1.05 [0/5] | −3.18 ± 1.81 [2/5] |
| 64 | cartoon | all | arm picked by joint_val | 30.90 ± 1.05 | +1.89 ± 1.30 [4/5] | +0.53 ± 2.37 [2/5] | −1.21 ± 1.12 [1/5] | −0.45 ± 2.13 [3/5] |
| 64 | cartoon | 200 | average of the 36 arms | 27.41 ± 0.82 | −1.60 ± 2.19 [2/5] | −2.96 ± 2.66 [1/5] | −2.74 ± 0.88 [1/5] | −5.34 ± 2.05 [1/5] |
| 64 | cartoon | 200 | arm picked by joint_val | 29.23 ± 1.22 | +0.21 ± 2.47 [2/5] | −1.15 ± 3.09 [2/5] | −0.93 ± 1.52 [2/5] | −3.53 ± 2.71 [1/5] |
| 64 | photo | all | average of the 36 arms | 36.41 ± 0.93 | +7.68 ± 1.68 [5/5] | +7.47 ± 1.20 [5/5] | −0.34 ± 1.17 [2/5] | −0.14 ± 1.40 [3/5] |
| 64 | photo | all | arm picked by joint_val | 38.91 ± 1.33 | +10.18 ± 2.16 [5/5] | +9.97 ± 2.08 [5/5] | +2.16 ± 1.35 [4/5] | +2.36 ± 1.38 [5/5] |
| 64 | photo | 200 | average of the 36 arms | 35.74 ± 0.77 | +7.01 ± 1.52 [5/5] | +6.80 ± 1.04 [5/5] | +2.62 ± 1.33 [4/5] | +4.89 ± 1.09 [5/5] |
| 64 | photo | 200 | arm picked by joint_val | 40.01 ± 1.04 | +11.29 ± 0.51 [5/5] | +11.08 ± 1.35 [5/5] | +6.90 ± 2.48 [4/5] | +9.17 ± 1.57 [5/5] |
| 64 | sketch | all | average of the 36 arms | 26.94 ± 0.74 | −1.75 ± 1.54 [1/5] | +0.04 ± 1.75 [3/5] | +0.39 ± 2.10 [2/5] | −1.45 ± 1.99 [2/5] |
| 64 | sketch | all | arm picked by joint_val | 28.91 ± 1.00 | +0.22 ± 2.39 [2/5] | +2.00 ± 2.08 [3/5] | +2.36 ± 2.65 [3/5] | +0.51 ± 2.07 [3/5] |
| 64 | sketch | 200 | average of the 36 arms | 27.46 ± 0.51 | −1.24 ± 1.51 [1/5] | +0.55 ± 1.53 [3/5] | −3.96 ± 1.09 [0/5] | −2.19 ± 2.70 [2/5] |
| 64 | sketch | 200 | arm picked by joint_val | 28.94 ± 1.26 | +0.24 ± 2.25 [3/5] | +2.03 ± 1.77 [3/5] | −2.48 ± 1.41 [1/5] | −0.71 ± 2.76 [2/5] |
| 64 | four targets | all | average of the 36 arms | 28.52 ± 0.28 | +1.53 ± 0.56 [4/5] | +1.64 ± 0.39 [5/5] | −1.00 ± 0.69 [1/5] | −0.79 ± 0.64 [2/5] |
| 64 | four targets | all | arm picked by joint_val | 30.21 ± 0.24 | +3.22 ± 0.41 [5/5] | +3.33 ± 0.21 [5/5] | +0.69 ± 0.68 [2/5] | +0.90 ± 0.58 [4/5] |
| 64 | four targets | 200 | average of the 36 arms | 28.43 ± 0.25 | +1.44 ± 0.70 [4/5] | +1.55 ± 0.42 [5/5] | −0.74 ± 0.50 [0/5] | −0.17 ± 0.66 [2/5] |
| 64 | four targets | 200 | arm picked by joint_val | 30.74 ± 0.72 | +3.75 ± 0.91 [5/5] | +3.86 ± 0.66 [5/5] | +1.57 ± 0.86 [4/5] | +2.14 ± 1.26 [4/5] |
| 128 | art painting | all | average of the 36 arms | 22.91 ± 0.61 | +0.46 ± 1.14 [2/5] | +1.85 ± 0.78 [4/5] | +0.42 ± 0.46 [4/5] | +1.92 ± 0.49 [5/5] |
| 128 | art painting | all | arm picked by joint_val | 25.56 ± 0.50 | +3.12 ± 0.63 [5/5] | +4.51 ± 0.78 [5/5] | +3.08 ± 0.75 [5/5] | +4.57 ± 0.47 [5/5] |
| 128 | art painting | 200 | average of the 36 arms | 22.73 ± 0.90 | +0.29 ± 1.41 [2/5] | +1.68 ± 1.03 [3/5] | −0.09 ± 1.20 [2/5] | +1.18 ± 0.96 [3/5] |
| 128 | art painting | 200 | arm picked by joint_val | 23.73 ± 0.80 | +1.29 ± 1.02 [4/5] | +2.68 ± 1.10 [5/5] | +0.92 ± 1.00 [3/5] | +2.19 ± 1.03 [4/5] |
| 128 | cartoon | all | average of the 36 arms | 28.69 ± 1.54 | −0.79 ± 2.02 [1/5] | −0.60 ± 2.55 [2/5] | −3.15 ± 1.37 [1/5] | −3.47 ± 1.35 [1/5] |
| 128 | cartoon | all | arm picked by joint_val | 32.04 ± 1.32 | +2.57 ± 1.80 [4/5] | +2.75 ± 2.38 [4/5] | +0.20 ± 1.10 [3/5] | −0.11 ± 1.10 [3/5] |
| 128 | cartoon | 200 | average of the 36 arms | 27.67 ± 1.88 | −1.81 ± 2.29 [1/5] | −1.62 ± 2.85 [2/5] | −3.48 ± 2.25 [2/5] | −3.59 ± 2.04 [1/5] |
| 128 | cartoon | 200 | arm picked by joint_val | 29.33 ± 1.79 | −0.15 ± 2.19 [2/5] | +0.04 ± 2.81 [2/5] | −1.83 ± 2.18 [2/5] | −1.94 ± 2.02 [2/5] |
| 128 | photo | all | average of the 36 arms | 36.57 ± 1.09 | +2.97 ± 2.66 [3/5] | +6.36 ± 0.86 [5/5] | −0.84 ± 1.45 [1/5] | −0.65 ± 1.19 [2/5] |
| 128 | photo | all | arm picked by joint_val | 41.35 ± 0.65 | +7.76 ± 2.14 [5/5] | +11.15 ± 1.60 [5/5] | +3.95 ± 0.54 [5/5] | +4.14 ± 1.06 [5/5] |
| 128 | photo | 200 | average of the 36 arms | 35.68 ± 1.17 | +2.09 ± 2.67 [2/5] | +5.47 ± 0.86 [5/5] | +0.85 ± 1.77 [2/5] | +0.67 ± 1.01 [3/5] |
| 128 | photo | 200 | arm picked by joint_val | 39.47 ± 1.06 | +5.87 ± 2.78 [4/5] | +9.26 ± 1.70 [5/5] | +4.64 ± 2.10 [4/5] | +4.45 ± 1.14 [5/5] |
| 128 | sketch | all | average of the 36 arms | 28.18 ± 0.95 | −1.38 ± 1.92 [2/5] | −0.26 ± 2.26 [3/5] | −0.20 ± 1.44 [2/5] | −0.22 ± 1.99 [3/5] |
| 128 | sketch | all | arm picked by joint_val | 30.48 ± 1.34 | +0.92 ± 2.29 [2/5] | +2.04 ± 2.70 [4/5] | +2.10 ± 1.71 [4/5] | +2.08 ± 2.39 [3/5] |
| 128 | sketch | 200 | average of the 36 arms | 27.87 ± 0.99 | −1.69 ± 1.73 [2/5] | −0.57 ± 2.18 [3/5] | −4.07 ± 1.84 [1/5] | −2.12 ± 1.29 [0/5] |
| 128 | sketch | 200 | arm picked by joint_val | 31.33 ± 0.53 | +1.77 ± 1.51 [2/5] | +2.89 ± 1.93 [4/5] | −0.61 ± 1.69 [2/5] | +1.34 ± 1.10 [4/5] |
| 128 | four targets | all | average of the 36 arms | 29.08 ± 0.74 | +0.32 ± 1.38 [2/5] | +1.84 ± 0.96 [4/5] | −0.94 ± 0.83 [1/5] | −0.60 ± 0.80 [1/5] |
| 128 | four targets | all | arm picked by joint_val | 32.36 ± 0.61 | +3.59 ± 1.14 [4/5] | +5.11 ± 1.02 [5/5] | +2.33 ± 0.65 [5/5] | +2.67 ± 0.87 [4/5] |
| 128 | four targets | 200 | average of the 36 arms | 28.49 ± 0.90 | −0.28 ± 1.54 [2/5] | +1.24 ± 1.04 [4/5] | −1.70 ± 1.42 [2/5] | −0.97 ± 1.03 [2/5] |
| 128 | four targets | 200 | arm picked by joint_val | 30.96 ± 0.66 | +2.20 ± 1.17 [3/5] | +3.72 ± 0.85 [5/5] | +0.78 ± 1.16 [3/5] | +1.51 ± 0.88 [4/5] |

The average channel arm is not above the pooled models after phase 2. Over
the four targets the average of the 36 channel arms is 0.17 to 1.70 below
them in all eight comparisons, none established. After phase 1 it is 1.24
to 1.84 above `stream64x15`, established at size 64 only (1.64 ± 0.39 and
1.55 ± 0.42), and −0.28 to 1.53 from `stream64x4`. The targets disagree. On
photo the channel is 2.09 to 7.68 above the pooled models after phase 1; on
cartoon it is below the pooled models in every comparison of the averaged
arms at both sizes.

The rows for the arm picked by joint_val are higher, but that arm is the
best of 36 on the target's joint_val images and is compared with a single
pooled model, so those rows overstate the channel. The picked arm uses the
`self` mixer in 6 of the 16 cases, `mean` in 7 and `rmsnorm_attention` in
3:

| size | target | images all | images 200 |
|---|---|---|---|
| 64 | art painting | `all-ensemble-bwd-self-r1` | `200-ensemble-bwd-self-r2` |
| 64 | cartoon | `all-per_expert-fwd-self-r4` | `200-ensemble-bwd-self-r2` |
| 64 | photo | `all-per_expert-bwd-mean-r4` | `200-per_expert-bwd-mean-r4` |
| 64 | sketch | `all-per_expert-bwd-self-r4` | `200-per_expert-fwd-rmsnorm_attention-r4` |
| 128 | art painting | `all-per_expert-fwd-rmsnorm_attention-r1` | `200-per_expert-fwd-mean-r4` |
| 128 | cartoon | `all-per_expert-fwd-mean-r4` | `200-ensemble-fwd-mean-r2` |
| 128 | photo | `all-per_expert-bwd-self-r4` | `200-per_expert-bwd-rmsnorm_attention-r4` |
| 128 | sketch | `all-ensemble-bwd-mean-r4` | `200-per_expert-bwd-mean-r4` |

### The axes

| size | target | mixer | images all − 200 | r 4 − 2 | r 2 − 1 | `per_expert` − `ensemble` | bwd − fwd |
|---|---|---|---|---|---|---|---|
| 64 | art painting | `rmsnorm_attention` | −0.80 ± 0.37 [0/5] | −0.11 ± 0.32 [3/5] | +1.03 ± 1.31 [3/5] | +0.15 ± 0.97 [2/5] | +0.47 ± 0.35 [4/5] |
| 64 | art painting | `self` | −0.54 ± 0.26 [1/5] | −0.26 ± 0.44 [3/5] | +2.19 ± 0.97 [4/5] | −1.05 ± 0.32 [0/5] | −0.15 ± 0.37 [2/5] |
| 64 | art painting | `mean` | −0.36 ± 0.29 [1/5] | +0.05 ± 0.36 [2/5] | +1.41 ± 1.73 [3/5] | +0.49 ± 1.22 [3/5] | −0.17 ± 0.58 [2/5] |
| 64 | cartoon | `rmsnorm_attention` | +0.26 ± 0.71 [2/5] | −0.53 ± 0.23 [1/5] | +0.58 ± 0.67 [3/5] | −0.05 ± 1.17 [1/5] | −0.13 ± 0.37 [2/5] |
| 64 | cartoon | `self` | +1.11 ± 0.35 [5/5] | +1.24 ± 0.37 [5/5] | +0.61 ± 0.37 [3/5] | −0.08 ± 1.04 [2/5] | +0.30 ± 0.18 [4/5] |
| 64 | cartoon | `mean` | +0.93 ± 0.72 [3/5] | +0.64 ± 0.48 [3/5] | +0.91 ± 0.56 [3/5] | +0.41 ± 1.09 [2/5] | +0.27 ± 0.30 [4/5] |
| 64 | photo | `rmsnorm_attention` | +0.61 ± 0.33 [4/5] | +1.37 ± 1.00 [3/5] | +2.78 ± 0.81 [5/5] | −0.98 ± 0.98 [2/5] | +1.67 ± 0.47 [5/5] |
| 64 | photo | `self` | +0.35 ± 0.55 [3/5] | +1.60 ± 1.34 [4/5] | +2.25 ± 0.77 [5/5] | +0.68 ± 0.38 [4/5] | +1.30 ± 0.41 [5/5] |
| 64 | photo | `mean` | +1.05 ± 0.51 [4/5] | +1.41 ± 0.68 [5/5] | +1.87 ± 0.62 [5/5] | −0.43 ± 0.30 [1/5] | +0.99 ± 0.44 [4/5] |
| 64 | sketch | `rmsnorm_attention` | −0.44 ± 0.44 [2/5] | −0.39 ± 0.15 [0/5] | +1.32 ± 1.04 [3/5] | +0.45 ± 0.51 [3/5] | −0.56 ± 0.61 [2/5] |
| 64 | sketch | `self` | −0.80 ± 0.34 [1/5] | +0.55 ± 0.39 [3/5] | +0.13 ± 0.74 [2/5] | +1.06 ± 0.66 [4/5] | −0.55 ± 0.50 [2/5] |
| 64 | sketch | `mean` | −0.31 ± 0.44 [3/5] | +1.48 ± 0.63 [5/5] | +0.97 ± 1.30 [3/5] | +0.59 ± 0.49 [4/5] | −0.88 ± 0.52 [1/5] |
| 64 | four targets | `rmsnorm_attention` | −0.09 ± 0.20 [2/5] | +0.09 ± 0.32 [2/5] | +1.43 ± 0.58 [4/5] | −0.11 ± 0.26 [2/5] | +0.36 ± 0.30 [4/5] |
| 64 | four targets | `self` | +0.03 ± 0.25 [3/5] | +0.78 ± 0.39 [4/5] | +1.30 ± 0.21 [5/5] | +0.15 ± 0.37 [3/5] | +0.22 ± 0.25 [2/5] |
| 64 | four targets | `mean` | +0.33 ± 0.24 [4/5] | +0.90 ± 0.30 [5/5] | +1.29 ± 0.66 [4/5] | +0.27 ± 0.37 [3/5] | +0.05 ± 0.11 [2/5] |
| 128 | art painting | `rmsnorm_attention` | +0.18 ± 0.34 [2/5] | +0.35 ± 0.85 [3/5] | −0.17 ± 0.94 [3/5] | +1.85 ± 1.53 [4/5] | −0.31 ± 0.37 [1/5] |
| 128 | art painting | `self` | +0.18 ± 0.53 [3/5] | +1.42 ± 1.18 [3/5] | +0.56 ± 0.80 [3/5] | +0.22 ± 1.32 [3/5] | −0.07 ± 0.28 [2/5] |
| 128 | art painting | `mean` | +0.17 ± 0.43 [3/5] | −0.01 ± 1.01 [2/5] | +1.45 ± 1.49 [3/5] | +1.57 ± 1.18 [4/5] | −0.48 ± 0.29 [2/5] |
| 128 | cartoon | `rmsnorm_attention` | +0.64 ± 0.43 [3/5] | +0.26 ± 0.32 [4/5] | +0.03 ± 0.72 [2/5] | −0.76 ± 0.56 [1/5] | −0.28 ± 0.33 [2/5] |
| 128 | cartoon | `self` | +0.95 ± 0.49 [4/5] | +0.40 ± 0.30 [4/5] | +1.02 ± 1.08 [3/5] | −0.55 ± 0.72 [2/5] | −0.06 ± 0.08 [1/5] |
| 128 | cartoon | `mean` | +1.46 ± 0.35 [5/5] | −0.11 ± 0.28 [1/5] | +1.26 ± 0.71 [4/5] | −0.19 ± 0.55 [2/5] | −0.29 ± 0.22 [1/5] |
| 128 | photo | `rmsnorm_attention` | −0.32 ± 0.57 [2/5] | +2.02 ± 0.79 [5/5] | +2.43 ± 1.48 [4/5] | −0.30 ± 1.01 [2/5] | +1.63 ± 0.29 [5/5] |
| 128 | photo | `self` | +1.16 ± 0.42 [4/5] | +1.49 ± 1.00 [4/5] | +2.96 ± 1.47 [4/5] | +1.03 ± 0.40 [5/5] | +1.16 ± 0.35 [4/5] |
| 128 | photo | `mean` | +1.81 ± 0.48 [5/5] | +2.12 ± 0.35 [5/5] | +2.60 ± 0.69 [5/5] | +0.58 ± 0.32 [4/5] | +1.03 ± 0.45 [4/5] |
| 128 | sketch | `rmsnorm_attention` | +0.05 ± 0.48 [2/5] | +0.50 ± 0.26 [3/5] | +2.34 ± 1.70 [4/5] | +1.24 ± 1.09 [4/5] | +0.60 ± 0.64 [3/5] |
| 128 | sketch | `self` | +0.50 ± 0.52 [3/5] | −0.79 ± 0.77 [3/5] | +3.16 ± 1.86 [4/5] | +1.36 ± 0.64 [5/5] | +0.17 ± 0.17 [3/5] |
| 128 | sketch | `mean` | +0.39 ± 0.48 [3/5] | +0.72 ± 0.55 [2/5] | +1.72 ± 2.14 [3/5] | +0.42 ± 0.62 [4/5] | +1.41 ± 0.71 [4/5] |
| 128 | four targets | `rmsnorm_attention` | +0.14 ± 0.24 [3/5] | +0.78 ± 0.20 [5/5] | +1.16 ± 0.89 [3/5] | +0.51 ± 0.66 [3/5] | +0.41 ± 0.22 [4/5] |
| 128 | four targets | `self` | +0.70 ± 0.34 [3/5] | +0.63 ± 0.45 [4/5] | +1.92 ± 0.99 [4/5] | +0.51 ± 0.59 [2/5] | +0.30 ± 0.14 [4/5] |
| 128 | four targets | `mean` | +0.96 ± 0.19 [5/5] | +0.68 ± 0.31 [5/5] | +1.76 ± 0.94 [5/5] | +0.60 ± 0.28 [4/5] | +0.42 ± 0.21 [4/5] |

A wider taper is better. Over the four targets r = 2 is above r = 1 by
1.16 to 1.92 and r = 4 above r = 2 by 0.09 to 0.90 for every mixer at both
sizes; three of these twelve differences are established (`self`, r = 2
over r = 1 at size 64, 1.30 ± 0.21; `mean`, r = 4 over r = 2 at size 64,
0.90 ± 0.30; `rmsnorm_attention`, r = 4 over r = 2 at size 128,
0.78 ± 0.20). All joint images against 200 make no difference at size 64
(at most 0.33) and are 0.14 to 0.96 better at size 128, established for
`mean` (0.96 ± 0.19). The loss and the direction change accuracy by at most
0.60 and none of those differences is established. On photo alone, bwd is
above fwd for all three mixers at both sizes (0.99 to 1.67).

| size | target | images all − 200 | width 8 − 2 | `stage2` − `stage1` | `stage3` − `stage2` |
|---|---|---|---|---|---|
| 64 | art painting | −0.04 ± 0.26 [3/5] | −0.08 ± 0.22 [2/5] | +0.08 ± 0.06 [4/5] | +0.44 ± 0.24 [4/5] |
| 64 | cartoon | +0.74 ± 0.59 [4/5] | −0.58 ± 0.21 [1/5] | −0.10 ± 0.48 [2/5] | −1.46 ± 0.59 [1/5] |
| 64 | photo | +0.42 ± 0.24 [4/5] | +0.37 ± 0.39 [3/5] | +0.08 ± 0.17 [2/5] | −1.40 ± 0.46 [0/5] |
| 64 | sketch | −0.08 ± 0.23 [1/5] | −0.30 ± 0.11 [0/5] | +0.15 ± 0.32 [1/5] | +0.11 ± 0.15 [3/5] |
| 64 | four targets | +0.26 ± 0.04 [5/5] | −0.15 ± 0.15 [1/5] | +0.05 ± 0.19 [3/5] | −0.58 ± 0.24 [1/5] |
| 128 | art painting | +0.15 ± 0.21 [2/5] | −0.11 ± 0.15 [2/5] | +0.40 ± 0.21 [4/5] | +0.38 ± 0.22 [4/5] |
| 128 | cartoon | +0.78 ± 0.76 [3/5] | +0.24 ± 0.41 [3/5] | +0.20 ± 0.25 [4/5] | −1.11 ± 0.33 [1/5] |
| 128 | photo | +0.28 ± 0.32 [3/5] | −0.10 ± 0.17 [2/5] | +0.15 ± 0.14 [3/5] | −0.28 ± 0.53 [2/5] |
| 128 | sketch | +0.40 ± 0.36 [3/5] | +0.06 ± 0.10 [3/5] | −0.15 ± 0.24 [2/5] | +0.05 ± 0.22 [2/5] |
| 128 | four targets | +0.40 ± 0.16 [5/5] | +0.02 ± 0.14 [3/5] | +0.15 ± 0.13 [3/5] | −0.24 ± 0.14 [2/5] |

For the gate, all images are 0.26 ± 0.04 above 200 over the four targets at
size 64, which is established, and 0.40 ± 0.16 at size 128, which is not;
width and read point have no established effect.

| target | bagging | in-domain expert, source test sets | `rmsnorm_attention` | `self` | `mean` | gate | pooled `stream64x4`, phase 1 | pooled `stream64x15`, phase 1 |
|---|---|---|---|---|---|---|---|---|
| art painting | +0.14 ± 3.92 [3/5] | −0.09 ± 1.16 [3/5] | +0.11 ± 1.33 [2/5] | −0.15 ± 1.73 [2/5] | −0.03 ± 1.52 [2/5] | +0.51 ± 0.71 [4/5] | +0.91 ± 0.88 [3/5] | −0.25 ± 0.40 [3/5] |
| cartoon | +0.81 ± 2.12 [3/5] | −0.34 ± 0.75 [1/5] | +0.76 ± 1.73 [2/5] | −0.02 ± 1.64 [2/5] | +0.41 ± 1.77 [2/5] | −0.04 ± 1.80 [2/5] | +0.46 ± 1.18 [2/5] | −1.08 ± 0.94 [2/5] |
| photo | −0.96 ± 2.81 [2/5] | −0.94 ± 1.23 [2/5] | +0.28 ± 1.00 [1/5] | +0.30 ± 1.18 [2/5] | −0.43 ± 0.95 [2/5] | +2.00 ± 1.22 [4/5] | +4.87 ± 1.78 [5/5] | +1.28 ± 2.06 [2/5] |
| sketch | +0.33 ± 3.54 [4/5] | −1.86 ± 0.99 [1/5] | +0.51 ± 1.27 [2/5] | +0.83 ± 0.94 [3/5] | +1.13 ± 1.53 [2/5] | −0.53 ± 1.58 [1/5] | +0.86 ± 1.24 [3/5] | +1.53 ± 2.14 [3/5] |
| four targets | +0.08 ± 1.76 [2/5] | −0.81 ± 0.15 [0/5] | +0.41 ± 0.78 [3/5] | +0.24 ± 0.67 [3/5] | +0.27 ± 0.93 [3/5] | +0.49 ± 0.78 [3/5] | +1.78 ± 0.83 [4/5] | +0.37 ± 0.57 [3/5] |

Image size makes no established difference to anything measured on the
target: over the four targets the differences between 128 and 64 are 0.08
to 1.78 with SEs of 0.57 to 1.76. The in-domain expert on the source test
sets is 0.81 ± 0.15 lower at size 128, in every seed.

### Where the runs are read

| size | arms | images | runs | median best joint_val epoch | best epoch ≤ 5 | 5-epoch window reaches 30 | accuracy on the joint images, epoch 30 | joint_val − test, picked epochs | test, picked − last epoch | test, last epoch − step 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | `rmsnorm_attention` | all | 240 | 13.5 | 64 | 24 | 73.90 ± 1.11 | +3.44 ± 0.55 [5/5] | +0.81 ± 0.05 [5/5] | +2.10 ± 0.61 [5/5] |
| 64 | `rmsnorm_attention` | 200 | 240 | 11 | 72 | 21 | 70.76 ± 0.93 | +3.15 ± 0.49 [5/5] | +0.91 ± 0.08 [5/5] | +2.09 ± 0.59 [5/5] |
| 64 | `self` | all | 240 | 11 | 79 | 17 | 73.65 ± 1.85 | +3.58 ± 0.49 [5/5] | +0.48 ± 0.16 [5/5] | +2.62 ± 0.75 [5/5] |
| 64 | `self` | 200 | 240 | 14 | 70 | 26 | 72.14 ± 1.74 | +3.48 ± 0.49 [5/5] | +0.82 ± 0.07 [5/5] | +2.25 ± 0.60 [5/5] |
| 64 | `mean` | all | 240 | 12 | 79 | 23 | 77.33 ± 0.79 | +3.25 ± 0.38 [5/5] | +1.06 ± 0.21 [5/5] | +2.32 ± 0.72 [5/5] |
| 64 | `mean` | 200 | 240 | 10.5 | 71 | 33 | 72.57 ± 0.76 | +3.35 ± 0.43 [5/5] | +1.03 ± 0.12 [5/5] | +2.03 ± 0.58 [5/5] |
| 64 | gate | all | 120 | 5 | 62 | 6 | 71.98 ± 0.18 | +3.16 ± 0.64 [5/5] | +1.06 ± 0.39 [5/5] | +0.41 ± 0.41 [3/5] |
| 64 | gate | 200 | 120 | 5 | 64 | 2 | 69.86 ± 0.19 | +3.37 ± 0.63 [5/5] | +0.96 ± 0.42 [5/5] | +0.25 ± 0.44 [3/5] |
| 64 | pooled `stream64x4` | all | 20 | 10.5 | 5 | 1 | 94.68 ± 0.45 | +3.09 ± 0.26 [5/5] | +0.24 ± 0.82 [3/5] | +2.29 ± 0.62 [5/5] |
| 64 | pooled `stream64x4` | 200 | 20 | 7.5 | 7 | 0 | 94.20 ± 0.63 | +4.07 ± 0.41 [5/5] | +0.02 ± 0.39 [3/5] | +2.17 ± 1.03 [4/5] |
| 64 | pooled `stream64x15` | all | 20 | 8 | 7 | 3 | 89.03 ± 0.41 | +3.30 ± 0.62 [5/5] | +0.53 ± 0.44 [4/5] | +1.90 ± 0.35 [5/5] |
| 64 | pooled `stream64x15` | 200 | 20 | 6.5 | 9 | 3 | 88.45 ± 0.31 | +3.37 ± 0.23 [5/5] | +0.47 ± 0.50 [3/5] | +1.26 ± 0.76 [4/5] |
| 128 | `rmsnorm_attention` | all | 240 | 11 | 71 | 22 | 73.69 ± 1.35 | +3.11 ± 0.25 [5/5] | +0.78 ± 0.25 [5/5] | +2.59 ± 0.88 [5/5] |
| 128 | `rmsnorm_attention` | 200 | 240 | 14 | 47 | 37 | 72.02 ± 1.67 | +2.95 ± 0.28 [5/5] | +0.88 ± 0.18 [5/5] | +2.34 ± 0.89 [5/5] |
| 128 | `self` | all | 240 | 13 | 66 | 30 | 74.22 ± 2.00 | +3.18 ± 0.33 [5/5] | +0.64 ± 0.20 [4/5] | +2.95 ± 1.03 [5/5] |
| 128 | `self` | 200 | 240 | 13 | 66 | 37 | 73.14 ± 2.17 | +2.97 ± 0.38 [5/5] | +0.71 ± 0.33 [4/5] | +2.19 ± 0.88 [5/5] |
| 128 | `mean` | all | 240 | 12 | 64 | 26 | 76.71 ± 1.17 | +3.22 ± 0.24 [5/5] | +0.95 ± 0.11 [5/5] | +2.94 ± 0.80 [5/5] |
| 128 | `mean` | 200 | 240 | 15 | 54 | 36 | 73.28 ± 1.50 | +3.13 ± 0.31 [5/5] | +0.39 ± 0.32 [3/5] | +2.54 ± 0.92 [5/5] |
| 128 | gate | all | 120 | 6.5 | 51 | 3 | 71.45 ± 0.29 | +3.26 ± 0.51 [5/5] | +0.29 ± 0.15 [4/5] | +1.66 ± 0.63 [5/5] |
| 128 | gate | 200 | 120 | 7 | 56 | 5 | 70.18 ± 0.45 | +3.37 ± 0.56 [5/5] | +0.71 ± 0.20 [5/5] | +0.84 ± 0.74 [3/5] |
| 128 | pooled `stream64x4` | all | 20 | 8.5 | 7 | 2 | 95.19 ± 0.43 | +3.62 ± 0.31 [5/5] | +2.33 ± 0.83 [4/5] | −1.07 ± 0.85 [2/5] |
| 128 | pooled `stream64x4` | 200 | 20 | 8.5 | 7 | 0 | 94.07 ± 0.72 | +4.22 ± 0.38 [5/5] | +0.78 ± 0.62 [3/5] | +0.64 ± 0.72 [4/5] |
| 128 | pooled `stream64x15` | all | 20 | 15 | 3 | 2 | 91.41 ± 0.68 | +3.33 ± 0.24 [5/5] | −0.03 ± 0.76 [3/5] | +2.47 ± 0.76 [5/5] |
| 128 | pooled `stream64x15` | 200 | 20 | 9.5 | 5 | 0 | 90.97 ± 0.51 | +3.94 ± 0.71 [5/5] | +0.44 ± 0.48 [3/5] | +1.77 ± 0.54 [4/5] |

The arms fit the source images and do not carry that to the target. At
epoch 30 the channel arms classify 70.76 to 77.33 of the joint images they
train on, and the pooled models 88.45 to 95.19, while accuracy on the
target stays below 38. The best joint_val epoch falls at epoch 5 or before
in a fifth to a third of the channel runs and about half of the gate runs,
so training on the sources often has no further use for the target after a
few epochs. At the picked epochs the joint_val accuracy is 2.95 to 4.22
above the test accuracy. This is the size of the optimism produced by
picking epochs on a few hundred joint_val images, and it is as large as the
gain of the channel over bagging.

| size | target | bagging | channel arms | channel arm − bagging | gate arms | pooled models, phase 1 | mixer − `self` |
|---|---|---|---|---|---|---|---|
| 64 | art painting | 5.27 | 3.18 | 4.63 | 1.41 | 1.20 | 2.87 |
| 64 | cartoon | 2.39 | 2.61 | 2.52 | 1.68 | 3.84 | 2.34 |
| 64 | photo | 3.52 | 3.07 | 3.28 | 2.88 | 2.27 | 3.11 |
| 64 | sketch | 4.14 | 2.52 | 3.69 | 3.00 | 3.26 | 2.78 |
| 128 | art painting | 3.77 | 3.14 | 3.56 | 0.63 | 1.24 | 3.15 |
| 128 | cartoon | 4.85 | 4.15 | 2.08 | 3.50 | 2.33 | 2.28 |
| 128 | photo | 5.07 | 3.41 | 3.78 | 2.15 | 4.15 | 3.19 |
| 128 | sketch | 6.08 | 3.49 | 5.41 | 4.46 | 3.38 | 2.74 |

The SD over seeds of a single difference between a mixer and `self` is 2.28
to 3.19, so its SE with 5 seeds is above 1 and one cell can show only a
difference of three points or more. The average over 24 cells and four
targets has an SE of 0.17 or 0.18 for `rmsnorm_attention`, so an advantage
of half a point would have been visible there at either size.

### What was unexpected

Bagging on art painting is below the majority-class rate, and the sketch
expert is below chance on photo. Bagging on one target differs by up to 14
points between seeds. On photo at size 64 the pooled models after phase 1
are below bagging of three experts that each saw one of the three domains
(−3.20 ± 2.47, not established). On sketch, phase 2 with all images lowers
the pooled `stream64x4` in 4 of 5 seeds at both sizes (−2.14 ± 1.26 and
−1.17 ± 0.97). Larger images did not help. Training was otherwise stable:
no arm is established below bagging.

### Limitations of this job

- All arms are near the floor on the target. Experts trained from scratch
  on 668 to 1,571 images of one domain do not transfer to another domain,
  so the comparison of mixers is made where the experts have little to
  say. The job does not show what a channel does when experts hold useful
  and different information about the test images.
- The channel is tested on the target only. The earlier jobs found that on
  the source domains the in-domain expert is far above bagging, which a
  channel or a gate could exploit; this job has no arm tested on a source
  domain after training, so that is not tested.
- The epochs are picked on 134 to 315 joint_val images of the target. The
  joint_val score at the picked epochs is about 3 points above the test
  score, and comparisons with step 0, which has no pick, are helped by it.
  Comparisons between trained arms are not affected in this way.
- An arm picked by joint_val among 12 or 36 is compared with a gate picked
  among 3 or with one pooled model. The averaged rows do not have this
  problem.
- The tables hold several hundred differences. With a bound of 2.78 SE
  about one in twenty is beyond it by chance, so single established cells
  mean little; the averages over cells and targets are the result.
- There are 5 seeds, and seeds differ by several points in bagging.

## Verdict

**On the held-out domain there is nothing established for a channel to
carry.** A classifier on all three experts is not more accurate than a
classifier on the single expert picked by joint_val, at either width or with
either classifier, and the experts themselves hold little about the target:
bagging at 100 epochs is 22.35 to 27.09 on average, against majority-class
rates of 19.40 to 25.75. Reading all three does match the best expert
without knowing which one it is, and that is the only benefit found there.

**On the source domains there is no complementary information either, but
there is a large difference between experts.** A classifier on all three is
not above a classifier on the in-domain expert (−1.92 to −0.02 on average),
and it is 1.05 to 6.37 below that expert's own answer. At the same time the
in-domain expert is 5.38 to 26.94 points above bagging, and a classifier on
an out-of-domain expert is far below one on all three. What the other
experts lack on a source image is the in-domain expert's answer. A channel
could carry that, and so could a gate that picks the in-domain expert; the
ceiling for both is the in-domain expert, not something above it.

**The width hypothesis is not supported.** The advantage of reading all
three is not larger at `stream16` than at `stream64`. On the held-out target
with the MLP it is smaller.

**The channel did not beat `self`.** In the third job, on the held-out
target, `rmsnorm_attention` minus `self` is −0.13 ± 0.18 at image size 64
and +0.05 ± 0.17 at size 128, and `mean` minus `self` is +0.13 ± 0.28 and
+0.16 ± 0.07, averaged over 24 cells and four targets; the 192 single cells
fall on both sides of zero as equal arms would. Every trained channel arm
is about 3 points above bagging, `self` included, so the gain comes from
training on the source images and not from communication. The channel is
above the gate at r = 4 and not above the pooled models after their second
phase. All of this takes place within a few points of the majority-class
rate.

The first three statements are read from the tables of the first two jobs,
and they agree with the third job: it found nothing carried between experts
on the held-out target. The following is an
interpretation and was not tested. In this setup, experts trained from
scratch on about 700 to 1,600 images of one domain do not transfer to the
other domains, so each image has at most one expert that knows it. That is a
routing problem. It gives a channel something to do on the source domains,
namely to bring bagging up to the in-domain expert, but it does not give the
kind of case the study was designed for, in which several experts each hold
a part of the answer.

## Limitations

The limitations of the third job are listed at the end of its section. For
the first two jobs:

- The test sets hold 334 to 786 images and there are 5 seeds. An SE of 1 to
  3 points is common on the held-out target, so an advantage of one or two
  points there cannot be excluded.
- The classifier reads the mean over positions of the final stream. It shows
  what the three experts hold together at the end, and is not a bound on
  what a channel that exchanges earlier could reach.
- On the held-out target the epochs are picked with the target's joint_val
  labels, and so is the single expert compared with all three. The first is
  the study's protocol and applies to every classifier; the second favours
  the single expert, since the classifier on all three is given no such
  choice.
- A classifier on one expert is trained on the images of all three source
  domains. On a source test set it is therefore not the best classifier that
  could be built on the in-domain expert, and it is below that expert's own
  answer. The comparison with all three is made as specified, and the
  expert's own answer is given beside it.
- Most classifiers were still improving slightly on the source domains at
  epoch 30, and the linear classifier on all three at `stream16` fastest.
  The deficits of the linear classifier on all three could shrink with
  longer training; the tables give no sign that they would turn into an
  advantage.
- The classifier was run at `stream16` and `stream64` and on experts trained
  for 100 epochs only.
- The comparison with bagging sets a classifier with an epoch pick against a
  number with none.
- Experts are weak on art painting even in domain, at 36.50 to 37.82, so the
  results for art painting as a source say little.
- The tables hold many comparisons. A single value near 3 SE can be chance.

## Not in these jobs

A channel, gate or pooled model tested on a source domain. Experts that are pretrained, or trained on more than one
domain.

## Details

- MLflow: the team's server, experiment `v3`, tags `study=pacs` and
  `pass=1`: 640 runs of the first job, 1,280 of the second and 3,760 of the
  third. The runs of the third job are the ones with a `size` tag.
- Arms of the first job: `{target}-{arch}-e{epochs}-experts-on-{test}`,
  tagged `target`, `arch` and `expert_epochs`. Arms of the second:
  `{target}-{arch}-readout-on-{test}`, with each run tagged `head` (`linear`
  or `mlp`) and `reads` (`0`, `1`, `2` or `all`).
- In the first job `test/accuracy` at step 0 is bagging and
  `test/expert_accuracy/expert{i}` is expert *i* alone. Expert *i*'s domain
  is the *i*-th of the target's three source domains, in the order art
  painting, cartoon, photo, sketch.
- Arms of the third job: `{target}-{size}-experts-on-{domain}`,
  `{target}-{size}-pooled-{arch}` (phase 1),
  `{target}-{size}-{images}-pooled-{arch}` (phase 2),
  `{target}-{size}-{images}-moe-{read}-w{width}` and
  `{target}-{size}-{images}-{loss}-{dir}-{mixer}-r{taper}`, tagged `target`,
  `size`, `arch`, `images`, `loss`, `dir`, `mixer` and `taper`.
- Every table on this page is printed by
  `uv run python -m studies.pacs.analyse`, which reads the server with the
  mlflow client and the class counts from the dataset in `data/`. It stops
  if a log names a failed arm, if a run is missing, duplicated or
  unfinished, or if the experts' weights differ between test sets or jobs.
  For the third job it reports the pairs of size and target whose arms are
  all finished and prints its tables for those, so it can be run before the
  job ends and again after.
- The console logs are `pacs.log`, `readout.log` and `ensemble.log` in the
  repository root.
