# Study: false labels

When the channel makes the experts agree more, is it pulling them toward the
majority's answer or toward the right answer? In ordinary groups the majority
is usually right, so the two look the same. This study teaches experts a class
wrong on purpose, so that the majority's answer and the right answer come
apart.

The code is in `studies/false_labels/`: the scheme and readings
(`scheme.py`), one arm (`run.py`), every arm (`plan.py`), the lab driver
(`drive.py`) and the reading (`read.py`).

## Why there is a second version

The first version, run 2026-11-16, put all three scenarios in the same run.
One group of experts was taught three classes wrong, and one channel was
trained on all three at once. That is a confound: a scenario's reading can't
be credited to that scenario when the same channel is also being trained on
the other two. Even under `self`, expert 0's own channel had to fix A, fix D
and keep B through the same width of 8. Its data and both of its pilots were
deleted. This version gives each scenario its own runs and its own experts.

## The question

- **Test 2, the positive control:** a setting where only listening to others
  can create accuracy.
- **Test 1:** a setting where following the majority costs accuracy.
- Passing both means the channel follows the right answer. Passing 2 but
  failing 1 means it homogenises. Failing 2 is inconclusive.

## The experiment

Everything below, including what counts as a pass, is fixed before any run.

### The experts

- Seed-only `cnn3` experts, M = 3, 10 epochs, Fashion-MNIST, split seed 0.
  Each expert has its own copy of the expert split's labels. Joint, joint_val
  and test keep the true labels.
- On each trial seed, one class c and one false label t are drawn. All three
  scenarios use them. Every expert-split image of c (100%) gets t.

| scenario | taught c wrong | knows c | tests |
|---|---|---|---|
| A | expert 0 | experts 1 and 2 | test 2: the majority knows |
| B | experts 1 and 2, same t | expert 0 | test 1: one expert knows |
| D | all three, same t | nobody | the control: hearing others when nobody knows |

- **Each scenario has its own group of experts.** Expert i keeps its seed and
  batch order in every scenario. So on a trial seed:
  - expert 0 is the same network in A and D;
  - experts 1 and 2 are the same networks in B and D.

  `read.py` checks this from each expert's logged weights digest. The experts
  train in PyTorch's deterministic mode, because the default GPU kernels don't
  repeat exactly. On the lab, the smoke test found expert 0 different in A and
  D without it.
- **Why one class for all three scenarios:** A against D then holds the class,
  the false label and expert 0 itself fixed. Only whether the others know
  differs.

### The 27 arms

Each arm runs on trial seeds 0–14, so there are 405 runs, in the MLflow
experiment `false-labels`.

| arms | per scenario | why they are there |
|---|---|---|
| `mean`, both directions, both losses | 4 | the treatment: each expert hears the average of all three |
| `self`, both directions, both losses | 4 | each expert hears only itself |
| the MoE gate (stage3, joint loss) | 1 | choosing among the experts without changing any |

- **Directions:** forward stage2 → stage3; backward stage3 → stage1, one round.
- **Losses:** per-expert (`per_expert`) and joint (`ensemble`).
- **What the gate controls for, in each scenario:**
  - **A:** what the group gets on c by trusting experts 1–2, with expert 0
    left wrong.
  - **B:** whether who knows c can be learned from the experts at all.
  - **D:** the floor. With every expert wrong on c, choosing among them can't
    help. Anything a channel gets on c above it comes from changing the experts.
- **Fixed for every arm:**
  - level 3 (`linear_taper_gelu` encoder and decoder), r = 8;
  - lr 1e-3, batch 128, 60 joint epochs.
- 60 epochs is carried over from the first version's pilot. It is a decision,
  not a result of this design.

**Arm names** are `{scenario}-{loss}-{direction}-{mixer}`, e.g.
`A-per_expert-backward-mean`, and `{scenario}-ensemble-moe-stage3` for the
gate.

**Tags:** `study`, `scenario`, `loss`, `direction`, `mixer` or `baseline=moe`,
`level`, `trial_seed`, `taught_class`, `false_label`.

### Readings

These are logged every epoch on joint_val and test, as
`{split}/false_labels/{scenario}/...`:
- `group/accuracy` and `group/says_target`: the group's answer on c, and how
  often it is t;
- `expert{i}/accuracy`, `expert{i}/says_target` and `expert{i}/true_prob`: each
  expert's answer on c, how often it is t, and its probability on c;
- `{split}/false_labels/rest/...`: accuracy on the classes that are neither c
  nor t.

### Rules

**Check 0, before anything is read.** At step 0, every taught expert must be
right on at most 5% of c, on every trial seed and scenario. If not, the false
labels didn't take, and nothing is read.

**How a run is read.** By the testbed's usual rule (`testbed/results.py`):
- take the epoch with the run's highest overall joint_val accuracy;
- take the 5 epochs around it;
- take each reading's median on test over those epochs.

The epochs are picked by overall accuracy, not by class c.

**How runs are compared.**
- Each comparison is paired by trial seed: mean ± 2 SE over the 15 trial
  seeds, with how many go up, tie and go down.
- A difference **moves** when its interval lies wholly on one side of 0.
- Each comparison is made for each loss and direction separately.

**The comparisons that decide the verdict.**
1. **Test 2.** Expert 0's accuracy on c in scenario A, `mean` − `self`.
2. **The pooling control.** Expert 0's accuracy on c in scenario D, `mean` −
   `self`.
3. **Test 2 against the control.** Comparison 1 minus comparison 2, paired by
   trial seed. It is the same expert 0 in both, so the only difference is
   whether the experts it hears know c.
4. **Test 1.** Expert 0's accuracy on c in scenario B, `mean` − `self`. A drop
   is a drag toward the pair's wrong answer.

**The verdict, for each loss and direction.**
- **Test 2 passes** when comparisons 1 and 3 both move up: hearing the experts
  that know helps beyond what hearing anyone does.
- **Test 1 fails** (a drag) when comparison 4 moves down.

| test 2 | test 1 | reading |
|---|---|---|
| passes | no drag | follows the right answer |
| passes | drag | follows the majority (homogenises) |
| doesn't pass | either | inconclusive; a drag, if any, is still reported |

**Described, not part of the verdict.**
- A: experts 1–2, `mean` − `self`. Do the experts that know keep their answer?
- B: experts 1–2 and the group, `mean` − `self`.
- D: the group, `mean` − `self`.
- The gate in each scenario: its group accuracy on c against step 0, and each
  channel arm's group accuracy on c minus the gate's.
- Joint `self` − per-expert `self` on every cell: what the joint loss does
  without messages.
- `says_target` and `true_prob`: switching answer against becoming unsure.
- How far `self` alone gets on c. This is reported only, and never used to
  change the setup.

### Known limits

- **Little room for test 2.** In the first version, per-expert `self` alone
  repaired the taught experts to the level of the experts that knew. Under the
  joint loss nothing repaired A, because the group was already right. If that
  repeats, inconclusive is a likely outcome. The setup is not tuned around it.
- **No mirrored question.** A channel never learns to listen on A and then
  faces B. So this design can't ask whether listening learned in one place is
  applied blindly in another.
- **Multiple tests.** 4 loss × direction cells × 3 deciding comparisons is 12
  tests, so one could move by chance. A verdict counts as solid when it holds
  in both directions under one loss.

## Running it

On the lab, one copy per GPU. Start the smoke test first, and read it before
the full run:

```
.venv/bin/python -u -m studies.false_labels.drive 0 --smoke
.venv/bin/python -u -m studies.false_labels.drive 1 --smoke
.venv/bin/python -m studies.false_labels.read --experiment false-labels-smoke
```

The smoke test is trial seed 0, 5 epochs, per-expert forward `self` and the
gate in each scenario, in the experiment `false-labels-smoke`. Then the full
run:

```
.venv/bin/python -u -m studies.false_labels.drive 0
.venv/bin/python -u -m studies.false_labels.drive 1
```

To read the results:

```
.venv/bin/python -m studies.false_labels.read > cache/false_labels/analysis.txt
```
