# Oversampling diversity: review guide

The study finished on the lab on 2026-11-16: 1,155 of 1,155 runs, all FINISHED,
from commit 0562ed3 with a clean tree. They are merged into the laptop's
MLflow as experiment 18, `oversampling-diversity`:
http://127.0.0.1:5000/#/experiments/18

Every metric name below comes from a real run. Every filter in the filter
guide was run verbatim on the running MLflow server, and returned the run count
it states (`analysis/f_guide_filters.txt`).

**How the numbers are made.** The rules were written before any comparison was
read, in `analysis/checks.md`.

- **A run's score:** its median test accuracy over the 5 epochs around its best
  joint_val epoch, over all 60 epochs. The 30-epoch reading applies the same rule
  to epochs 1–30.
- **Differences:** taken trial seed by trial seed, shown as mean ± 2 SE, with
  (k/15) the number of trial seeds where the difference is positive.
- **Fixed-epoch check:** every accuracy claim is also read on joint_val, as the
  mean over epochs 51–60 (21–30 for the 30-epoch reading). A claim only *holds*
  if that reading points the same way and its ± excludes 0. Otherwise it is
  called weak.
- **Pairing:** all checks passed (`analysis/a_checks.txt`). Within a setting and
  trial seed, all 7 arms share one set of experts. Within a trial seed, every ε
  has the same split of the classes. α = 1 reuses the channel ladder's experts.

## Metrics to look at

Every `test/` name below also exists under `joint_val/`. `joint/`, the
training split, has only `accuracy`, `loss`, the answer grid and
`joint_answer_shift`. `answer_shift_kl` and `marginal_answer_shift` exist only
under `joint_val/`. Step 0 is the frozen experts before any communication.
`_pre` metrics stay at their step-0 value every epoch.

**Accuracy, the score**

| metric | what it tells you |
|---|---|
| `test/accuracy` | the ensemble's accuracy, the number the score is taken from |
| `joint_val/accuracy` | picks the score's 5 epochs; also the fixed-epoch check |
| `joint_val/loss`, `joint/accuracy` | for "peak, then fall back" (finding 5): joint_val loss climbing while joint accuracy keeps rising |

**How different the experts are before communication (read at step 0)**

| metric | what it tells you |
|---|---|
| `joint_val/joint_answer_shift/agreement_pre` | comparison 2's axis: how often two experts give the same answer |
| `joint_val/expert_accuracy`, `…/expert_accuracy/expert{0,1,2}` | each expert's own accuracy. Agreement falls with it, so read the two together |
| `joint_val/answer_grid/some_right_avg_wrong` | images where some expert is right but the average is wrong: the room a combiner has |
| `joint_val/answer_grid/all_right`, `…/none_right_avg_wrong` | every expert right; nobody right |
| `joint_val/joint_answer_shift/top2_overlap_pre`, `…/top3_overlap_pre` | how much of their top 2 / top 3 classes two experts share |

**What communication changed**

| metric | what it tells you |
|---|---|
| `test/joint_answer_shift/agreement_post` vs `…/agreement_pre` | did the experts become more alike? |
| `test/joint_answer_shift/top2_overlap_post` vs `…/top2_overlap_pre` | did their shortlists converge, or only their top answers? |
| `test/expert_accuracy` | each expert's own accuracy after communication |
| `test/joint_answer_shift/corrected`, `…/corrupted`, `…/net` | answers fixed and broken, against bagging |
| `test/answer_grid/some_right_avg_wrong` | at ε = 0, how often the one right expert is still outvoted |

**Routing, `rmsnorm_attention` arms only.** Forward names end in `/ex0`,
backward names in `/ex0/round0`.

| metric | what it tells you |
|---|---|
| `attn_entropy/ex0` | how evenly receivers spread their attention: 0 is one sender, 1.099 is even |
| `attn_top1/ex0` | each receiver's largest weight |
| `qk_cos_gap/ex0` | how far apart a receiver's query puts the senders, by direction |
| `routed_correct/all/ex0` | how often the other expert a receiver hears most is right |
| `routing_mode_share/joint/ex0` | how much routing ignores the input: 1 is the same route for every image |
| `self_attn_rate/ex0` | how often a receiver listens most to itself |
| `attn_heard/expert{r}/from{s}/ex0` | the share of receiver r's attention on sender s |

**Channel size:** `msg_norm/injection/ex0` (`/ex0/round0` backward).
`grad_norm/…`, `update_ratio/…` and `weight_norm/…` end in `/ex0` in both
directions.

**What each arm doesn't log:**
- `self` and `mean` log no routing metrics, since they have no attention.
- The MoE logs only the answer metrics, plus `grad_norm/gate.read` and
  `grad_norm/gate.score`.
- Only backward arms log the per-round grid, `answer_grid/{cell}/ex0/round0`.

## Analysis, most solid first

**The study's two questions, answered directly.**
- **Does communication help more when the experts are more different?**
  - Only within a band. Backward gains appear at middling agreement (about
    34–61%) and grow as agreement falls within it.
  - At the extreme (ε = 0) backward does nothing. Forward gains a lot there, but
    far less than the MoE.
  - From about 80% agreement up, communication adds nothing on the score.
    `mean` and `rmsnorm_attention` also fall back late in training there.
- **Does it matter how they were made different?** This study can't tell.
  Where the two dials are matched, neither gains much, so their gaps agree
  trivially.

Gaps are `mixer` − `self` at 60 epochs on the score, unless marked otherwise.
Tables: `analysis/b_comparisons.txt` (planned), `analysis/d_exploratory.txt`
(exploratory), `analysis/c_ladder.txt` (against the ladder).

**Comparison 2 at a glance.** Settings ordered by agreement before
communication, on joint_val at step 0. "Exp acc" is mean expert accuracy, and
"one right" the share of images exactly one expert gets right; both were added
after launch, before reading. The gaps are on test, at 60 epochs.

| setting | agreement | exp acc | one right | bagging | fwd `mean` | fwd `rmsnorm` | bwd `mean` | bwd `rmsnorm` |
|---|---|---|---|---|---|---|---|---|
| ε = 0 | 0.0 | 32.0 | 96.0 | 52.6 | **+8.76** | **+8.63** | +0.27 | −0.14 |
| ε = 0.003 | 34.0 | 56.6 | 45.1 | 79.8 | +0.26 | +0.07 | **+0.91** | **+0.58** |
| α = 0.1 | 35.6 | 49.9 | 31.4 | 62.5 | +1.56 | +2.13 | +0.49 | +1.04 |
| ε = 0.01 | 52.9 | 68.6 | 29.1 | 84.3 | +0.22 | −0.02 | **+0.46** | +0.31 |
| α = 0.3 | 60.7 | 72.3 | 15.5 | 82.8 | +0.34 | −0.04 | **+0.33** | +0.20 |
| ε = 0.1 | 78.6 | 83.9 | 10.8 | 89.3 | −0.00 | −0.10 | +0.16 | +0.12 |
| α = 1 | 82.0 | 84.7 | 8.0 | 88.7 | −0.01 | −0.18 | +0.10 | +0.05 |
| ε = 0.3 | 87.8 | 88.3 | 6.3 | 90.6 | −0.10 | −0.05 | −0.03 | −0.04 |
| shard | 88.4 | 88.2 | 5.8 | 90.3 | −0.04 | −0.03 | +0.06 | −0.07 |
| α = 3 | 89.3 | 88.6 | 5.3 | 90.4 | −0.07 | −0.11 | +0.02 | −0.10 |
| α = 10 | 91.7 | 89.5 | 4.4 | 90.7 | −0.10 | −0.09 | +0.07 | −0.01 |

- **Bold** marks the positive gaps that hold on joint_val at fixed epochs. The
  negatives that hold, such as forward α = 10 `mean`, are small and belong to
  finding 5.
- α = 0.1's gaps are ± 2–3 points, so it can't be read.
- Along both dials, agreement and expert accuracy fall together while "one
  right" rises, so the gaps track all three alike.

**Planned comparisons**

1. **Backward, communication helps at middling agreement (about 34–61%), but not
   at ε = 0 and not from about 80% up.**
   - At ε = 0.003, `mean` − `self` is **+0.91 ± 0.12 (15/15)**, holding on
     joint_val (+0.61 ± 0.16, 15/15).
   - At ε = 0.01 it is +0.46 ± 0.15 (15/15), holding (+0.46 ± 0.13).
   - At α = 0.3 it is +0.33 ± 0.21 (13/15), holding (+0.34 ± 0.27).
   - `rmsnorm_attention` is smaller: +0.58 ± 0.16 (15/15, holding) at
     ε = 0.003, and +0.31 ± 0.18 at ε = 0.01 (weak on joint_val).
   - Above that band, the small positives (+0.16 at ε = 0.1, +0.10 at α = 1)
     flip sign on joint_val.
   - At ε = 0, where nobody agrees, backward gains nothing: +0.27 ± 1.93.
   - At 30 epochs the band's cells are a little larger: +1.08 and +0.63.
   - **Against the best arm that doesn't communicate** (`analysis/h_followups.txt`):
     backward `self` is the weakest arm in these settings (88.69 against 89.24
     for forward `self` at ε = 0.003). Backward `mean` minus forward `self` is
     +0.37 ± 0.23 (12/15) at ε = 0.003 and +0.27 ± 0.19 (12/15) at ε = 0.01,
     both holding on joint_val. Backward `mean` minus the MoE is +0.65 and
     +0.67 (15/15). So hearing others gains about 0.3–0.4 over the best
     non-communicating arm; the planned +0.91 also includes backward `self`
     falling short. At α = 0.3 backward `mean` beats neither forward `self` nor
     the MoE.
   - **Shared mistakes:** under backward `mean`, images nobody gets right rise
     from 4.3% to 5.4% at ε = 0.003 (+1.0, 15/15), while outvoted images fall by
     1.9. The net is positive, but some disagreements become shared mistakes.
2. **Forward, the only large gain is at ε = 0, the hard specialists.**
   - `mean` − `self` is **+8.8 ± 4.4 (12/15)** and `rmsnorm_attention` − `self`
     is +8.6 ± 6.2 (11/15). Both hold on joint_val (+9.9 and +10.5).
   - Forward gains at ε = 0.003 and 0.01 (+0.26, +0.22) are weak: they hold at
     30 epochs but fade by 51–60.
   - **The ε = 0 gain is all or nothing by trial seed.** Under `mean`, 10 trial
     seeds gain 3–29 points and 5 gain nothing (−0.8 to +0.4). Under
     `rmsnorm_attention`, 9 gain 4–44 points and 6 gain nothing. Trial seeds 6,
     7, 8 and 14 gain under neither.
3. **At ε = 0, weighing answers beats communicating by 26–35 points.**
   - The MoE gets 88.8%, against 62.7% for the best channel arm (forward `mean`)
     and 53.4–54.0% for forward `self` and every backward arm. No trial seed has
     a channel arm ahead (0/15).
   - Some expert is right on 96% of images. The MoE cuts the share where the one
     right expert is outvoted from 43.7% to 7.2%; forward `mean` only to 33.5%.
4. **The forward gain at ε = 0 comes from the classes, not from seeing fewer
   images.**
   - The shard control's gaps are about 0 (−0.04 ± 0.10 forward `mean`).
   - ε = 0 minus shard, on the gap, is +8.8 ± 4.4 (13/15); on joint_val,
     +10.1 ± 5.5.
   - Arm accuracies differ by 27–37 points, but that mostly restates the bagging
     gap (52% against 90%).
5. **From about 80% agreement up, `mean` and `rmsnorm_attention` peak earlier
   and then fall back.** This covers α ≥ 1, ε ≥ 0.1 and shard. By your rule, both
   signs are there, each reported on its own:
   - **Accuracy dip:** joint_val accuracy falls 0.7–1.1 points from its best by
     epochs 56–60 (0.4–0.5 at shard), against 0.3–0.5 for `self`.
   - **Loss climb:** joint_val loss rises 0.05–0.12 from its lowest for `mean`
     and 0.03–0.07 for `rmsnorm_attention` (less at shard), against 0.01–0.03
     for `self`.
   - `mean`'s best epoch comes earlier than `self`'s in every one of these
     settings: on average at epoch 11–26, against 15–43.
   - At fixed epochs 51–60 on test, `mean` − `self` is −0.2 to −0.6 there
     (every ± excludes 0). The score's best-epoch window hides this, so on the
     score they tie.
   - The five holding negatives in comparison 1, such as forward α = 10 `mean`
     −0.10 (−0.65 on joint_val), are this.
6. **Against the MoE elsewhere, the experts' own add-on wins, not
   communication.**
   - At α ≥ 1, ε ≥ 0.003 and shard, the channel arms beat the MoE by 0.2–0.8 on
     the score. There are two exceptions: ε = 0.003 backward `self` (−0.27) and
     ε = 0.1 forward `rmsnorm_attention` (+0.07, within the noise).
   - `self` is ahead too, though it hears nobody.
   - At 51–60 on joint_val, `self` keeps that lead (+0.28 to +1.30, every ±
     excluding 0). `mean` and `rmsnorm_attention` mostly lose it from α = 1 and
     ε = 0.1 up, because of finding 5.
   - At α ≤ 0.3 the channel and the MoE are level within the noise.
7. **The two dials can't be told apart, mostly because neither gains much where
   they're matched.**
   - At ε = 0.1 / α = 1 and ε = 0.3 / α = 3, neither dial gains anything, so
     their gaps agree trivially (differences −0.05 to +0.08, ± 0.10–0.22).
   - The only informative pair is ε = 0.01 / α = 0.3, backward `mean`: +0.46
     against +0.33, a difference of +0.14 ± 0.21. But in these runs that pair is
     8 points apart on agreement (52.9 against 60.7), so it isn't a clean match.
   - The fourth pair (ε = 0.003 / α = 0.1) can't be read: α = 0.1's gaps are
     ± 2–3 points, because some trial seeds leave classes nobody learns.
8. **The 30-epoch reading reproduces the ladder.** At α = 1:
   - forward `self` 90.47 here, 90.47 in the ladder;
   - backward `mean` − `self` +0.11 ± 0.12 here, +0.09 ± 0.09 in the ladder.

   The lab run matches the laptop's ladder on average.

**On multiplicity.** At 60 epochs, 18 of comparison 1's 44 intervals exclude 0,
where about 2 would by chance. Of the 18:
- 6 are positives that hold on joint_val: findings 1 and 2.
- 5 are small negatives that hold: finding 5.
- 7 flip sign or lose significance on joint_val, so they are weak.

**Exploratory (not planned; read with care)**

9. **Communication makes the experts more alike, and each one more accurate.**
   - `mean` − `self` on agreement is +1.4 to +6.2 points at most settings (15/15
     at most of them; +0.4 to +0.7 at shard). On each expert's own accuracy it
     is +0.35 to +2.5.
   - Some of that is forced: two experts that are both right agree, so
     agreement's floor rises about 2 points per point of expert accuracy.
     Agreement rose 2.4–4 times as much as accuracy, so accuracy accounts for
     roughly half or more of the rise.
   - Top-2 overlap separates the two, from α = 0.3 and ε = 0.1 up:
     - Under `self`, agreement rises but top-2 overlap falls by 1–3 points: each
       expert gets more right, but their runners-up drift apart.
     - Under `mean` and `rmsnorm_attention`, top-2 overlap stays within about a
       point of its start or rises, so their shortlists don't drift apart.
10. **Routing gets sharper where experts differ, but barely more right.**
    - With `rmsnorm_attention` at ε = 0.003 and α = 0.1, `attn_entropy` falls
      from about 0.85–0.88 to 0.69–0.76.
    - At α ≥ 3, ε = 0.3 and shard it rises toward even going forward
      (0.92–0.95), and barely moves going backward.
    - The other expert a receiver hears most is right about as often as at step
      0: within 5 points everywhere, with the largest change at ε = 0.003
      backward (0.56 → 0.61).
    - At ε = 0 it is right 30–31% of the time. Picking one of the other two at
      random gives about 32%. Routing there also becomes more fixed (mode share
      0.37–0.40 → 0.53).
11. **ε = 0 was still climbing at 60 in some arms.** On joint_val from 46–50 to
    56–60:
    - forward `self` +0.64 ± 0.63 (11/15);
    - backward `rmsnorm_attention` +1.01 ± 0.87 (13/15).

    Every other setting is flat or falling (finding 5).
12. **What forward communication does at ε = 0.** It lifts each expert's own
    accuracy from 32.0% to 42.1%, so the specialists start answering some
    classes they were never taught. Backward leaves them at 32%.

## Arm reference

**Settings.** The arm prefix names the setting. Agreement and bagging are on
joint_val at step 0, averaged over trial seeds.

| setting | scheme tag | dial tag | the experts | agreement | bagging |
|---|---|---|---|---|---|
| `alpha0.1` | `class_skew` | `alpha = 0.1` | each draws by its own Dirichlet class mix; very lopsided, some classes nobody learns | 35.6 | 62.5 |
| `alpha0.3` | `class_skew` | `alpha = 0.3` | lopsided | 60.7 | 82.8 |
| `alpha1` | `class_skew` | `alpha = 1` | the channel ladder's setting and experts | 82.0 | 88.7 |
| `alpha3` | `class_skew` | `alpha = 3` | mildly skewed | 89.3 | 90.4 |
| `alpha10` | `class_skew` | `alpha = 10` | close to seed-only | 91.7 | 90.7 |
| `epsilon0` | `disjoint_subset` | `epsilon = 0` | hard specialists: 4/3/3 classes each, never see another class | 0.0 | 52.6 |
| `epsilon0.003` | `disjoint_subset` | `epsilon = 0.003` | 0.3% of draws from the other classes | 34.0 | 79.8 |
| `epsilon0.01` | `disjoint_subset` | `epsilon = 0.01` | 1% from the other classes | 52.9 | 84.3 |
| `epsilon0.1` | `disjoint_subset` | `epsilon = 0.1` | 10% from the other classes | 78.6 | 89.3 |
| `epsilon0.3` | `disjoint_subset` | `epsilon = 0.3` | 30% from the other classes | 87.8 | 90.6 |
| `shard` | `data_shard` | — | the control for ε = 0: images cut 40/30/30 within every class | 88.4 | 90.3 |

**Arms in each setting** (15 runs each, trial seeds 0–14):

| arm | |
|---|---|
| `<setting>-forward-self` | level 3, forward stage2 → stage3; each expert hears only itself |
| `<setting>-forward-mean` | forward; each expert hears the plain average of all three |
| `<setting>-forward-rmsnorm_attention` | forward; each expert hears an attention-weighted average |
| `<setting>-backward-self` | level 3, backward stage3 → stage1, one round; hears only itself |
| `<setting>-backward-mean` | backward; hears the average |
| `<setting>-backward-rmsnorm_attention` | backward; attention |
| `<setting>-moe-stage3` | the soft-gated MoE reading stage3; weighs the experts' answers, changes no expert |

- **Tags on every run:** `study`, `scheme`, `alpha` or `epsilon` (no dial tag
  for shard), `direction` (`forward`, `backward`, or `none` for the MoE),
  `arm`, `trial_seed`, `machine = lab` and `git_commit`.
- **Level and baseline tags:** channel arms carry `level = 3`; the MoE carries
  `baseline = moe`.
- **There is no mixer tag.** The mixer is the param `channel.mixer`, and the last
  part of the arm name.
- **Run names** are `<arm>-trial<seed>`.

## Filter guide

Open http://127.0.0.1:5000/#/experiments/18 and paste a filter into the search
box. `IN` and `OR` are rejected, so each view is its own filter.

| to see | filter | runs |
|---|---|---|
| finding 1: the three mixers at ε = 0.003, backward | `tags.arm LIKE 'epsilon0.003-backward-%'` | 45 |
| only `mean` against `self` there | `tags.arm LIKE 'epsilon0.003-backward-%' and params.channel.mixer != 'rmsnorm_attention'` | 30 |
| finding 2: ε = 0, forward | `tags.arm LIKE 'epsilon0-%' and tags.direction = 'forward'` | 45 |
| finding 3: everything at ε = 0, MoE included | `tags.arm LIKE 'epsilon0-%'` | 105 |
| finding 4, first half: ε = 0, forward | `tags.arm LIKE 'epsilon0-forward-%'` | 45 |
| finding 4, second half: shard, forward | `tags.arm LIKE 'shard-forward-%'` | 45 |
| the shard control, everything | `tags.arm LIKE 'shard-%'` | 105 |
| comparison 2 along ε, backward `mean` (group by `epsilon`) | `tags.arm LIKE '%-backward-mean' and tags.scheme = 'disjoint_subset'` | 75 |
| the same along α (group by `alpha`) | `tags.arm LIKE '%-backward-mean' and tags.scheme = 'class_skew'` | 75 |
| one setting and direction, by tags | `tags.scheme = 'class_skew' and tags.alpha = '0.3' and tags.direction = 'backward'` | 45 |
| finding 5: `mean` against `self` at α = 1, backward | `tags.arm LIKE 'alpha1-%' and tags.direction = 'backward' and params.channel.mixer != 'rmsnorm_attention'` | 30 |
| the MoE, every setting | `tags.baseline = 'moe'` | 165 |
| finding 10: attention, backward, the ε dial | `params.channel.mixer = 'rmsnorm_attention' and tags.direction = 'backward' and tags.scheme = 'disjoint_subset'` | 75 |
| one arm | `tags.arm = 'epsilon0.003-backward-mean'` | 15 |
| one trial seed | add `and tags.trial_seed = '3'` to any filter above | a fifteenth: 1–11 |

**Tips**

- **Filter mixers** with `params.channel.mixer`, or with the end of the arm
  name. There's no mixer tag.
- **`'epsilon0-%'` matches ε = 0 only.** It doesn't catch `epsilon0.003`.
  Likewise `'alpha1-%'` doesn't catch `alpha10`.
- **Finding 4 needs two filters,** since `OR` is rejected. Open them one after
  the other; shard runs carry no `epsilon` tag.
- **Group or colour** by the tag `epsilon` or `alpha` to see a dial, and by the
  param `channel.mixer` to separate mixers.
- **Don't judge an arm by its last epoch.** Finding 5 means `mean` and
  `rmsnorm_attention` end lower than they peaked. Their best epochs mostly fall
  around 10–30.
- **ε = 0 and α = 0.1 are noisy across trial seeds.** Bagging ranges over
  39–67% at ε = 0 and 37–80% at α = 0.1, depending on how the classes fell, so
  look at single trial seeds there. Each ε's class split is in the params
  `expert0.classes` to `expert2.classes`.

## Open

- **Comparison 2's axis** is read on `agreement_pre`, as fixed.
  - Two columns were added alongside, after launch but before reading: expert
    accuracy, and the share of images where exactly one expert is right
    (`b_comparisons.txt`).
  - The axis barely matters for the order of the settings. The exactly-one-right
    share orders them exactly as agreement does. Expert accuracy only swaps
    α = 0.1 with ε = 0.003, and the near-tie of ε = 0.3 with shard.
  - Whether to adopt a chance-corrected measure is still your call.
- **Never confirmed:** the shard sizes (40/30/30) and the random grouping of
  classes.
- **The study doc has no Results section yet.**
