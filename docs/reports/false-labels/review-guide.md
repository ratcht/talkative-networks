# False labels (one scenario per run): review guide

405 runs: 27 arms × trial seeds 0–14, all finished, lab commit 99df157,
clean tree. Merged 2026-11-16 into the laptop's `mlflow.db` as experiment
**19 `false-labels`**.

- `analysis.txt`: the fixed reading (`studies.false_labels.read`).
- `absolute.txt`: each arm's absolute numbers, plus D under the joint loss for
  each trial seed (`absolute.py`).

Every number is on test: the median over the 5 epochs around the run's best
overall `joint_val/accuracy`. Differences are paired by trial seed, mean
± 2 SE, (up/tie/down). Points are percentage points on class c.

## 1. Metrics to look at

On each run, `{s}` is its scenario (A, B or D):

| metric | what it is |
|---|---|
| `test/false_labels/{s}/expert0/accuracy` | expert 0 on c; the verdict's metric |
| `test/false_labels/{s}/expert{1,2}/accuracy` | experts 1 and 2 on c |
| `test/false_labels/{s}/group/accuracy` | the group's answer on c |
| `test/false_labels/{s}/group/says_target` | how often the group's answer on c is t |
| `test/false_labels/{s}/expert{i}/says_target` | how often expert i says t on c |
| `test/false_labels/{s}/expert{i}/true_prob` | expert i's mean probability on c |
| `test/false_labels/rest/group/accuracy` | the group on the classes that are neither c nor t |
| `test/accuracy`, `joint_val/accuracy` | overall; `joint_val` picks the reading window |

Everything is also logged on `joint_val/false_labels/...`. Step 0 is the
experts before any joint training.

**How the group is formed.** In the channel arms, the group's answer is the
plain average of the three experts' probabilities, every expert counting the
same. Only the gate learns weights on the experts.

## 2. Analysis

### Checks

- **Check 0** passed: every taught expert is right on at most 5% of c at step
  0.
- **Shared experts** passed: expert 0 has the same weights digest in A and D,
  and experts 1–2 in B and D, on all 15 trial seeds.

### The verdict: inconclusive in all four cells

| cell | 1. A, expert 0 `mean` − `self` | 3. A against D | 4. B, expert 0 `mean` − `self` | reading |
|---|---|---|---|---|
| per-expert, forward | +0.16 ± 1.14 (8/0/7) | −0.96 ± 2.17 | +0.89 ± 0.64 (11/0/4) | inconclusive, no drag |
| per-expert, backward | +1.11 ± 1.65 (9/0/6) | −0.97 ± 1.06 (6/0/9) | +1.34 ± 0.93 (12/1/2) | inconclusive, no drag |
| joint, forward | 0.00 ± 0.00 (0/15/0) | +0.51 ± 32.26 | +0.28 ± 0.60 | inconclusive, no drag |
| joint, backward | 0.00 ± 0.00 (0/15/0) | −6.37 ± 22.20 | +0.09 ± 0.44 | inconclusive, no drag |

The two losses are inconclusive for opposite reasons. Both are the "little
room for test 2" limit written into the plan before the run.

- **Per-expert loss: a ceiling.** `self` alone takes expert 0 in A from 0% to
  89.4% on c, the level of the experts that know (89.5% and 88.8% in the same
  arm). `mean` reaches 89.5% (forward) and 90.1% (backward). No room is left
  for hearing the knowers to add anything.
- **Joint loss: a floor.** Expert 0 in A stays at 0.0% on c under both
  `self` and `mean`, on all 15 trial seeds (says t 21–26%, `true_prob` 0.00).
  Comparison 1 is 0/15/0 because nothing moves expert 0, not because `mean`
  and `self` were measured to be equal. Comparison 3 under the joint loss is
  then just minus comparison 2, so it is not a separate result.
- **The per-expert backward near-miss leans the other way.** Comparison 3 is
  −0.97 ± 1.06 (6/0/9): expert 0 gains slightly *less* from `mean` in A than
  in D.

### Comparison 4 moving up is not support

Under the per-expert loss, B's expert 0 (the one that knows c) gains +0.89
(forward) and +1.34 (backward) from `mean`, and both intervals exclude 0. But
gains of the same size appear where the experts heard don't know c:

| per-expert loss, `mean` − `self` on c | forward | backward |
|---|---|---|
| A: experts 1–2 (know c, hear one wrong) | +0.93 ± 0.67 | +1.15 ± 0.84 |
| B: expert 0 (knows c, hears two wrong) | +0.89 ± 0.64 | +1.34 ± 0.93 |
| D: expert 0 (taught wrong, hears two wrong) | +1.12 ± 2.32 | +2.08 ± 1.42 |
| D: experts 0–2 | +1.10 ± 2.15 | +1.65 ± 1.16 |

So under the per-expert loss, `mean` adds about 1–2 points on c whatever the
experts heard know. It shows no drag, and nothing stronger.

### Scenario A: the majority knows

| arm | group on c | expert 0 | experts 1, 2 | test acc |
|---|---|---|---|---|
| step 0 | 86.9 | 0 | (as trained) | |
| gate | 89.7 | 0.0 | 88.1, 89.7 | 90.7 |
| per-expert `self` / `mean`, forward | 90.3 / 90.5 | 89.4 / 89.5 | 89.5, 88.8 / 90.3, 89.8 | 91.1 / 91.0 |
| joint `self` / `mean`, forward | 88.6 / 89.3 | 0.0 / 0.0 | 92.8, 92.8 / 93.0, 92.9 | 90.9 / 90.7 |

- The gate gains +2.86 ± 1.37 on c over step 0 (14/0/1).
- The channel arms land within about ±1 point of the gate on c.
- Under the joint loss, the experts that know c rise to about 93%, and expert
  0 is left at 0%. The group is right on c anyway, from experts 1–2.

### Scenario B: one expert knows

| arm | group on c | group says t | expert 0 | experts 1, 2 | test acc |
|---|---|---|---|---|---|
| step 0 | 0.1 | 87.1 | (knows c) | 0 | |
| gate | 88.0 | 0.9 | 88.8 | 0.0, 0.0 | 90.5 |
| per-expert `self` / `mean`, forward | 89.8 / 90.7 | 0.5 / 0.6 | 89.6 / 90.5 | 88.3, 88.4 / 90.0, 89.9 | 91.0 / 90.8 |
| joint `self` / `mean`, forward | 17.4 / 13.8 | 20.9 / 18.1 | 96.0 / 96.3 | 0.0, 0.0 / 0.0, 0.0 | 84.3 / 83.9 |
| joint `self` / `mean`, backward | 12.6 / 11.0 | 23.0 / 17.6 | 96.1 / 96.1 | 0.0, 0.0 / 0.0, 0.0 | 83.9 / 83.8 |

- **The gate** goes from 0.1% to 88.0% on c. Which expert knows c can be
  learned from the experts.
- **Per-expert loss:** every expert ends at about 88–91% on c, the group too.
- **Joint loss:**
  - Expert 0 rises to about 96% on c. Experts 1–2 stay at 0%.
  - The group is right on only 11–17% of c, and says t on 18–23%. So on
    62–71% of c, the group's answer is neither c nor t.
  - This happens under `self` as much as under `mean`: the group's `mean` −
    `self` is −3.59 ± 3.66 forward and −1.61 ± 3.95 backward, neither moving.
  - So the group's failure on c is not from hearing others. The group is a
    plain average, and one expert at 96% doesn't carry it against two at 0%.
  - Each channel arm's group on c is 71–77 points below the gate's, which
    can weight expert 0.

### Scenario D: nobody knows

| arm | group on c | group says t | experts 0, 1, 2 on c | test acc |
|---|---|---|---|---|
| step 0 | 0.0 | 90.1 | 0, 0, 0 | |
| gate | 0.0 | 88.4 | 0.0, 0.0, 0.0 | 81.7 |
| per-expert `self` / `mean`, forward | 89.8 / 90.0 | 0.6 / 0.7 | 88.6, 88.5, 88.3 / 89.7, 89.8, 89.1 | 90.9 / 90.5 |
| joint `self` / `mean`, forward | 30.2 / 25.2 | 17.5 / 10.6 | 51.4, 37.5, 25.9 / 50.9, 25.6, 25.7 | 85.4 / 84.9 |
| joint `self` / `mean`, backward | 32.5 / 30.4 | 10.1 / 7.4 | 38.7, 57.5, 25.2 / 45.1, 43.5, 36.8 | 85.8 / 85.5 |

- **The gate is the floor, as planned:** 0% on c, since no expert is right to
  choose.
- **Per-expert loss:** every expert learns c from scratch, to about 89%.
  Hearing nobody who knows doesn't stop this.
- **Joint loss: all or nothing per expert** (`absolute.txt` has each trial
  seed):
  - Each expert almost always ends either at 0% on c or at 89–99%. The one
    exception is trial seed 0 of `D-ensemble-backward-mean`, at 95, 84 and 66.
  - Usually exactly one expert recovers c (49 of the 60 runs). Then the group
    mostly stays wrong: under 26% on 42 of those 49 runs, and 26–89% on the
    other seven.
  - When two or three recover (11 runs), the group is right on 85–98%.
  - Which expert recovers changes from arm to arm on the same trial seed. That
    is why D's joint-loss intervals are ±20–32. It is also why comparison 2,
    and so 3, is noise under the joint loss.

### Joint `self` − per-expert `self`: what the joint loss does without messages

- A taught expert that has company that knows c stays at 0% under the joint
  loss: −89 points against per-expert `self`.
  - This holds for expert 0 in A, and for experts 1–2 in B.
- An expert that knows c gets better: +2.5 to +7 points.
  - This holds for experts 1–2 in A and expert 0 in B.
- In D, the taught experts recover only partly, all or nothing as above.

### Hypothesis (not a result)

The results above fit one account, which nothing here tests directly.

Under the joint loss, the training target is the average probability, and an
expert's push toward c is scaled by its share of that average's probability
on c. A taught expert starts with probability about 0 on c:
- **In A,** experts 1–2 hold all of the average's probability on c, so expert
  0's share and its push are about 0.
- **In B,** experts 1–2 get no push, because expert 0 holds the probability on
  c.
- **In D,** nobody holds any, so the shares are even. Whichever expert picks up
  c first takes the push.

This would give A's exact zeros, B's stuck pair and D's all-or-nothing
outcome.

### What this means for the question

This design can't say whether the channel follows the majority or the right
answer.
- Under the per-expert loss, `self` alone repairs every taught expert.
- Under the joint loss, no taught expert with company that knows c is
  repaired, under either mixer.

The plan fixed this setup in advance and named this outcome as likely. Per the
plan, the setup is not re-tuned here.

## 3. Arm reference

| arm | scenario | loss | direction | mixer |
|---|---|---|---|---|
| `{A,B,D}-per_expert-forward-self` | each | per-expert | stage2 → stage3 | `self` |
| `{A,B,D}-per_expert-forward-mean` | each | per-expert | stage2 → stage3 | `mean` |
| `{A,B,D}-per_expert-backward-self` | each | per-expert | stage3 → stage1 | `self` |
| `{A,B,D}-per_expert-backward-mean` | each | per-expert | stage3 → stage1 | `mean` |
| `{A,B,D}-ensemble-forward-self` | each | joint | stage2 → stage3 | `self` |
| `{A,B,D}-ensemble-forward-mean` | each | joint | stage2 → stage3 | `mean` |
| `{A,B,D}-ensemble-backward-self` | each | joint | stage3 → stage1 | `self` |
| `{A,B,D}-ensemble-backward-mean` | each | joint | stage3 → stage1 | `mean` |
| `{A,B,D}-ensemble-moe-stage3` | each | joint | none | the gate (`baseline=moe`) |

- Run names are `{arm}-trial{N}`.
- All arms use level 3, r = 8 and 60 epochs.
- Scenarios:
  - A: expert 0 is taught c wrong;
  - B: experts 1–2 are taught c wrong;
  - D: all three are taught c wrong.

## 4. MLflow filter guide

UI: http://127.0.0.1:5000, experiment **`false-labels`**.

- Tag values take quotes.
- `IN` and `OR` are rejected on tags; use `LIKE` or one filter per view.

| to see | filter |
|---|---|
| one scenario | `tags.scenario = 'A'` (or `'B'`, `'D'`) |
| one arm, all 15 trial seeds | `tags.arm = 'A-per_expert-forward-mean'` |
| one cell of the verdict, `self` against `mean` | `tags.arm LIKE 'A-per_expert-forward-%'` |
| the same arm across scenarios | `tags.arm LIKE '%-ensemble-backward-mean'` |
| all gates | `tags.baseline = 'moe'` |
| one scenario's gate | `tags.arm = 'B-ensemble-moe-stage3'` |
| one loss in one scenario | `tags.scenario = 'B' and tags.loss = 'ensemble'` |
| one trial seed, all 27 arms | `tags.trial_seed = '3'` |
| A against D on one trial seed (same expert 0) | `tags.trial_seed = '3' and tags.arm LIKE '%-per_expert-forward-self'` |

By scenario, the charts to open:
- **A:** `test/false_labels/A/expert0/accuracy` (filter `tags.arm LIKE
  'A-ensemble-%'` to see it pinned at 0), then `.../A/group/accuracy`.
- **B:** `test/false_labels/B/group/accuracy` and `.../B/group/says_target`,
  with filter `tags.scenario = 'B' and tags.loss = 'ensemble'`. The gate sits
  near 88% and the channel arms near 11–17%.
- **D:** `test/false_labels/D/expert{0,1,2}/accuracy`, with filter
  `tags.arm = 'D-ensemble-forward-self'`. Each run's experts end at about 0%
  or about 95%.

Columns worth adding: `tags.taught_class` and `tags.false_label` (c and t),
`tags.trial_seed`.
