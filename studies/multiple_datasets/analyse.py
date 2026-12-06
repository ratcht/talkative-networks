"""
Tables for the second digits-five experiment (docs/studies/digits-five-v2.md),
read from the team's MLflow server.

  uv run python -m studies.multiple_datasets.analyse [--cache runs.json]

Reads experiment `v3`, tags study=multiple-datasets-v2 and pass=1, with the
mlflow client and the login in ~/.mlflow/credentials. --cache keeps what was
read in a file and reads that file the next time.

Every trained run is one number per metric: the median over the 5 trained
epochs around the best joint_val epoch (testbed/results.py). Step 0 is the
run before any joint training. Values are accuracy points (x100), mean ± SE
over the 5 trial seeds. Every comparison of two arms is paired by seed: the
difference per seed, then mean ± SE, and in brackets the number of seeds
where the difference is above zero. "Averaged over" some axis averages the
arms of each seed first, so n stays 5.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median, stdev

from studies.multiple_datasets import EXPERTS, STUDY, TARGET
from studies.multiple_datasets import run as job
from testbed.results import PICKED_BY, epochs_around_best, median_around_best

EXPERIMENT = "v3"
SEEDS = (0, 1, 2, 3, 4)
SETTINGS = ("target", "source")
IMAGES = tuple(samples * len(EXPERTS) for samples in job.JOINT_SAMPLES)  # 8700, 1200
GROUPS = [(setting, images) for setting in SETTINGS for images in IMAGES]
LOSSES = {"ensemble": "joint loss", "per_expert": "individual loss"}
DIRECTIONS = tuple(job.EXCHANGE)  # fwd, bwd
MIXERS = job.MIXERS
TALKING = tuple(m for m in MIXERS if m != "self")
TAPERS = job.TAPERS
ARCHS = job.POOLED_ARCHS
READS = job.GATE_READS
WIDTHS = job.GATE_WIDTHS
EPOCHS = job.EPOCHS
ACC = "test/accuracy"
EXPERT_ACC = [f"test/expert_accuracy/expert{i}" for i in range(len(EXPERTS))]
KEYS = (ACC, PICKED_BY, *EXPERT_ACC)
T95 = 2.78  # two-sided 95% bound in SEs for n = 5
LOG = Path(__file__).parent / "run.log"


# ---- arm names, as run.py builds them ----


def channel_arm(setting: str, images: int, loss: str, direction: str, mixer: str, taper: int) -> str:
  return f"{setting}{images}-{loss}-{direction}-{mixer}-r{taper}"


def gate_arm(setting: str, images: int, read: str, width: int) -> str:
  return f"{setting}{images}-moe-{read}-w{width}"


def pooled_arm(arch: str, setting: str, images: int) -> str:
  return f"pooled-{arch}-{setting}{images}"


def channel_arms(setting: str, images: int, losses=LOSSES, directions=DIRECTIONS, mixers=MIXERS, tapers=TAPERS) -> list[str]:
  return [
    channel_arm(setting, images, loss, d, m, r)
    for loss in losses
    for d in directions
    for m in mixers
    for r in tapers
  ]


def gate_arms(setting: str, images: int, reads=READS, widths=WIDTHS) -> list[str]:
  return [gate_arm(setting, images, read, w) for read in reads for w in widths]


def expected_arms() -> list[str]:
  return [arm.split()[1] for arm in job.arms() + job.pooled_arms()]


# ---- loading ----


def read_server() -> list[dict]:
  import mlflow

  from testbed.tracking import SERVER_URI, use_server_ca

  use_server_ca()
  mlflow.set_tracking_uri(SERVER_URI)
  client = mlflow.MlflowClient()
  experiment = client.get_experiment_by_name(EXPERIMENT)
  if experiment is None:
    raise SystemExit(f"no experiment named {EXPERIMENT} on {SERVER_URI}")
  query = f"tags.study = '{STUDY}' and tags.pass = '{job.PASS}'"
  found, token = [], None
  while True:
    page = client.search_runs([experiment.experiment_id], query, max_results=1000, page_token=token)
    found += page
    token = page.token
    if not token:
      break

  def one(run) -> dict:
    metrics = {
      key: [(p.step, p.value) for p in client.get_metric_history(run.info.run_id, key)]
      for key in KEYS
      if key in run.data.metrics
    }
    return {
      "status": run.info.status,
      "tags": dict(run.data.tags),
      "params": dict(run.data.params),
      "metrics": metrics,
    }

  with ThreadPoolExecutor(16) as pool:
    return list(pool.map(one, found))


def load(cache: Path | None) -> tuple[dict[tuple[str, int], dict], list[str]]:
  """{(arm, seed): {"params", "tags", "status", "history"}} and what was wrong while
  building it; history[step][key] is a metric's value."""
  if cache and cache.exists():
    rows = json.loads(cache.read_text())
  else:
    rows = read_server()
    if cache:
      cache.write_text(json.dumps(rows))
  runs, problems = {}, []
  for row in rows:
    name = (row["tags"]["arm"], int(row["tags"]["trial_seed"]))
    steps: dict[int, dict[str, float]] = {}
    for key, points in row["metrics"].items():
      for step, value in points:
        if key in steps.setdefault(step, {}):
          problems.append(f"{name}: {key} logged twice at step {step}")
        steps[step][key] = value
    if sorted(steps) != list(range(len(steps))):
      problems.append(f"{name}: steps {sorted(steps)}")
    if name in runs:
      problems.append(f"{name}: more than one run")
    row["history"] = [steps[step] for step in sorted(steps)]
    runs[name] = row
  return runs, problems


# ---- checks ----


def check_log() -> list[str]:
  if not LOG.exists():
    return [f"{LOG} is missing"]
  lines = LOG.read_text().splitlines()
  failed = [line for line in lines if line.startswith("FAILED")]
  listed = [line for line in lines if "failed arms:" in line]
  summaries = sum("trial seeds:" in line and "mean over" in line for line in lines)
  print(
    f"run.log: {len(failed)} lines starting with FAILED, {len(listed)} 'failed arms:' lists, "
    f"{summaries} per-arm summary lines."
  )
  return failed + listed


def check_runs(runs: dict) -> list[str]:
  problems = []
  expected = expected_arms()
  seeds = Counter(arm for arm, _ in runs)
  missing = [arm for arm in expected if arm not in seeds]
  extra = [arm for arm in seeds if arm not in expected]
  incomplete = [arm for arm in expected if arm in seeds and {s for a, s in runs if a == arm} != set(SEEDS)]
  unfinished = [f"{arm} seed {seed}" for (arm, seed), run in runs.items() if run["status"] != "FINISHED"]
  print(
    f"runs: {len(runs)} over {len(seeds)} arms; run.py builds {len(expected)} arms. "
    f"Missing arms: {missing or 'none'}. Arms not in run.py: {extra or 'none'}. "
    f"Arms without exactly seeds 0 to 4: {incomplete or 'none'}. Not FINISHED: {unfinished or 'none'}."
  )
  if len(runs) != len(expected) * len(SEEDS) or missing or extra or incomplete or unfinished:
    problems.append("the set of runs is not 182 arms × 5 seeds, all FINISHED")

  for (arm, seed), run in runs.items():
    params = run["params"]
    trained = params["weights.trained"] != "0"
    if params["joint.epochs"] != str(EPOCHS) or params["data.expert_samples"] != str(job.EXPERT_SAMPLES):
      problems.append(f"{arm} seed {seed}: epochs {params['joint.epochs']}, cap {params['data.expert_samples']}")
    if len(run["history"]) != (EPOCHS + 1 if trained else 1):
      problems.append(f"{arm} seed {seed}: {len(run['history'])} steps, trained weights {params['weights.trained']}")
    # only the experts alone and the first-phase-only pooled models train nothing
    if trained == (arm.startswith("experts-on-") or arm in [f"pooled-{arch}" for arch in ARCHS]):
      problems.append(f"{arm} seed {seed}: trained weights {params['weights.trained']}")
  return problems


def weights(runs: dict, arm: str, which: str = "trained") -> int:
  counts = {int(runs[arm, s]["params"][f"weights.{which}"]) for s in SEEDS}
  assert len(counts) == 1, (arm, counts)
  return counts.pop()


def check_weights(runs: dict) -> None:
  large = weights(runs, "pooled-cnn3_large", "experts")
  small = weights(runs, "pooled-cnn3", "experts")
  rows = []
  for d in DIRECTIONS:
    arm = channel_arm("target", IMAGES[0], "ensemble", d, "self", 8)
    experts, channel = weights(runs, arm, "experts"), weights(runs, arm)
    rows.append([d, f"{experts:,}", f"{channel:,}", f"{experts + channel:,}", f"{large:,}", f"{large - experts - channel:+,}", f"{small:,}"])
  print("weight counts, from the params weights.experts and weights.trained\n")
  table(
    ["direction", "three experts", "channel at taper 8", "experts + channel", "`cnn3_large` pooled model", "pooled − (experts + channel)", "`cnn3` pooled model"],
    rows,
  )


def check_step0(runs: dict) -> list[str]:
  """Step 0 must agree, within a seed, across the gate and channel arms of one
  setting and image count."""
  problems, across = [], []
  for seed in SEEDS:
    per_group = {}
    for setting, images in GROUPS:
      arms = gate_arms(setting, images) + channel_arms(setting, images)
      values = {(runs[arm, seed]["history"][0][ACC], runs[arm, seed]["history"][0][PICKED_BY]) for arm in arms}
      if len(values) != 1:
        problems.append(f"seed {seed}, {setting} {images}: {len(values)} step-0 values among {len(arms)} arms")
      per_group[setting, images] = values
    across.append(len(set().union(*per_group.values())))
  print(
    "step 0: within a seed, test and joint_val accuracy are identical across the 6 gate and 36 channel arms "
    f"of every setting and image count: {'yes' if not problems else 'NO'}. "
    f"Distinct step-0 values per seed across all four groups: {across}.\n"
  )
  return problems


def check_digests(runs: dict) -> None:
  """Which arms share expert weights (pool.digest), per seed."""
  print("pool.digest (the experts' weights) per seed\n")
  kinds = {
    "`experts-on-*` arms": [a for a in expected_arms() if a.startswith("experts-on")],
    "gate and channel arms": [a for g in GROUPS for a in gate_arms(*g) + channel_arms(*g)],
    "`cnn3` pooled arms": [a for a in expected_arms() if a.startswith("pooled-cnn3") and "large" not in a],
    "`cnn3_large` pooled arms": [a for a in expected_arms() if a.startswith("pooled-cnn3_large")],
  }
  rows = []
  for label, arms in kinds.items():
    row = [label, str(len(arms))]
    for seed in SEEDS:
      digests = sorted({runs[arm, seed]["params"]["pool.digest"] for arm in arms})
      row.append(" ".join(d[:8] for d in digests))
    rows.append(row)
  table(["arms", "count", *[f"seed {s}" for s in SEEDS]], rows)


# ---- one number per run ----


def score(runs: dict, arm: str, seed: int, metric: str = ACC) -> float:
  return 100 * median_around_best(runs[arm, seed]["history"], metric)


def step0(runs: dict, arm: str, seed: int, metric: str = ACC) -> float:
  return 100 * runs[arm, seed]["history"][0][metric]


def by_seed(runs: dict, arm: str, metric: str = ACC) -> list[float]:
  return [score(runs, arm, seed, metric) for seed in SEEDS]


def before(runs: dict, arm: str, metric: str = ACC) -> list[float]:
  return [step0(runs, arm, seed, metric) for seed in SEEDS]


def averaged(runs: dict, arms: list[str], metric: str = ACC) -> list[float]:
  """Per seed, the average over `arms`."""
  return [mean(score(runs, arm, seed, metric) for arm in arms) for seed in SEEDS]


def best_by_joint_val(runs: dict, arms: list[str]) -> str:
  """The arm with the highest joint_val accuracy, mean over seeds, each run read at its picked epochs."""
  return max(arms, key=lambda arm: mean(by_seed(runs, arm, PICKED_BY)))


# ---- statistics and printing ----


def se(values: list[float]) -> float:
  return stdev(values) / len(values) ** 0.5


def pm(values: list[float]) -> str:
  return f"{mean(values):.2f} ± {se(values):.2f}"


def diff(a: list[float], b: list[float]) -> list[float]:
  return [x - y for x, y in zip(a, b)]


def paired(a: list[float], b: list[float]) -> str:
  """a − b per seed: mean ± SE, and the number of seeds where a is ahead."""
  d = diff(a, b)
  return f"{mean(d):+.2f} ± {se(d):.2f} [{sum(v > 0 for v in d)}/{len(d)}]".replace("-", "−")


def beyond(a: list[float], b: list[float], bound: float = T95) -> int:
  """+1 or −1 if a − b is further than `bound` SEs from zero, else 0."""
  d = diff(a, b)
  if abs(mean(d)) <= bound * se(d):
    return 0
  return 1 if mean(d) > 0 else -1


def tally(pairs: list[tuple[list[float], list[float]]]) -> str:
  signs = [mean(diff(a, b)) > 0 for a, b in pairs]
  marks = [beyond(a, b) for a, b in pairs]
  return (
    f"{len(pairs)} differences: {sum(signs)} above zero, {len(signs) - sum(signs)} below; "
    f"beyond {T95} SE: {marks.count(1)} above, {marks.count(-1)} below."
  )


def table(header: list[str], rows: list[list[str]]) -> None:
  print("| " + " | ".join(header) + " |")
  print("|" + "---|" * len(header))
  for row in rows:
    print("| " + " | ".join(row) + " |")
  print()


def tick(name: str) -> str:
  return f"`{name}`"


# ---- 1. the experts alone ----


def experts_alone(runs: dict) -> None:
  print("## 1. The experts alone\n")
  tests = (TARGET, *EXPERTS)
  print("the experts of the `experts-on-*` arms, on each test set (step 0)\n")
  rows = [
    [f"{name} expert"] + [pm(before(runs, f"experts-on-{t}", EXPERT_ACC[i])) for t in tests]
    for i, name in enumerate(EXPERTS)
  ]
  rows.append(["bagging"] + [pm(before(runs, f"experts-on-{t}")) for t in tests])
  table(["model", *tests], rows)

  print("on mnist_m: the experts of the gate and channel arms (step 0 of those arms), and the pooled models before their second phase\n")
  any_arm = channel_arm("target", IMAGES[0], "ensemble", "fwd", "self", 8)
  bagging = before(runs, any_arm)
  old = before(runs, f"experts-on-{TARGET}")
  rows = []
  for i, name in enumerate(EXPERTS):
    used = before(runs, any_arm, EXPERT_ACC[i])
    rows.append([f"{name} expert", pm(used), paired(used, bagging), paired(used, before(runs, f"experts-on-{TARGET}", EXPERT_ACC[i]))])
  rows.append(["bagging", pm(bagging), "", paired(bagging, old)])
  for arch in ARCHS:
    pooled = before(runs, f"pooled-{arch}")
    rows.append([f"pooled {tick(arch)}, first phase only", pm(pooled), paired(pooled, bagging), ""])
  table(["model", "accuracy on mnist_m", "minus bagging", "minus the same model in the `experts-on-mnist_m` arm"], rows)
  print(
    "pooled `cnn3_large` − pooled `cnn3`, first phase only: "
    + paired(before(runs, "pooled-cnn3_large"), before(runs, "pooled-cnn3"))
    + "\n"
  )

  print("per seed, on mnist_m\n")
  table(
    ["seed", *[f"{n} expert" for n in EXPERTS], "bagging", "bagging, `experts-on-mnist_m` arm", *[f"pooled {tick(a)}" for a in ARCHS]],
    [
      [str(s)]
      + [f"{step0(runs, any_arm, s, k):.2f}" for k in EXPERT_ACC]
      + [f"{bagging[s]:.2f}", f"{old[s]:.2f}"]
      + [f"{step0(runs, f'pooled-{a}', s):.2f}" for a in ARCHS]
      for s in SEEDS
    ],
  )
  same = all(
    step0(runs, pooled_arm(a, *g), s) == step0(runs, f"pooled-{a}", s) for a in ARCHS for g in GROUPS for s in SEEDS
  )
  print(f"step 0 of every second-phase pooled run equals the first-phase-only run of its seed and architecture: {'yes' if same else 'NO'}\n")


# ---- 2. communication against the self mixer ----


def cells():
  for setting, images in GROUPS:
    for loss in LOSSES:
      for d in DIRECTIONS:
        for r in TAPERS:
          yield setting, images, loss, d, r


def against_self(runs: dict) -> None:
  print("## 2. Communication against the `self` mixer\n")
  print("test accuracy on mnist_m of every channel arm\n")
  rows = []
  for setting, images, loss, d, r in cells():
    rows.append(
      [setting, f"{images:,}", LOSSES[loss], d, str(r)]
      + [pm(by_seed(runs, channel_arm(setting, images, loss, d, m, r))) for m in MIXERS]
    )
  table(["setting", "images", "loss", "direction", "taper", *map(tick, MIXERS)], rows)

  print("lead over the `self` mixer, per cell; in brackets the seeds where the mixer is ahead\n")
  rows, pairs = [], {m: [] for m in TALKING}
  for setting, images, loss, d, r in cells():
    own = by_seed(runs, channel_arm(setting, images, loss, d, "self", r))
    row = [setting, f"{images:,}", LOSSES[loss], d, str(r)]
    for m in TALKING:
      a = by_seed(runs, channel_arm(setting, images, loss, d, m, r))
      pairs[m].append((a, own))
      row.append(paired(a, own))
    rows.append(row)
  table(["setting", "images", "loss", "direction", "taper", *[f"{tick(m)} − `self`" for m in TALKING]], rows)
  for m in TALKING:
    print(f"{m}: {tally(pairs[m])}")
    for images in IMAGES:
      sub = [p for p, c in zip(pairs[m], cells()) if c[1] == images]
      print(f"  {images} images: {tally(sub)}")
    sweeps = [sum(v > 0 for v in diff(a, b)) for a, b in pairs[m]]
    print(f"  cells where it is ahead on all 5 seeds: {sweeps.count(5)}; behind on all 5: {sweeps.count(0)}")
  print()

  def lead(setting, images, m, tapers=TAPERS, losses=LOSSES, directions=DIRECTIONS):
    a = averaged(runs, channel_arms(setting, images, losses, directions, (m,), tapers))
    b = averaged(runs, channel_arms(setting, images, losses, directions, ("self",), tapers))
    return a, b

  print("lead over the `self` mixer at each taper, averaged over loss and direction\n")
  rows = []
  for setting, images in GROUPS:
    for m in TALKING:
      rows.append([setting, f"{images:,}", tick(m)] + [paired(*lead(setting, images, m, (r,))) for r in TAPERS])
  table(["setting", "images", "mixer", *[f"taper {r}" for r in TAPERS]], rows)

  print("change of that lead with the taper (lead at the lower taper minus lead at taper 8)\n")
  rows = []
  for setting, images in GROUPS:
    for m in TALKING:
      at8 = diff(*lead(setting, images, m, (8,)))
      rows.append([setting, f"{images:,}", tick(m)] + [paired(diff(*lead(setting, images, m, (r,))), at8) for r in (4, 2)])
  for m in TALKING:
    at8 = [mean(v) for v in zip(*[diff(*lead(*g, m, (8,))) for g in GROUPS])]
    rows.append(["both", "both", tick(m)] + [
      paired([mean(v) for v in zip(*[diff(*lead(*g, m, (r,))) for g in GROUPS])], at8) for r in (4, 2)
    ])
  table(["setting", "images", "mixer", "taper 4 − taper 8", "taper 2 − taper 8"], rows)

  print("lead over the `self` mixer at each image count, averaged over loss, direction and taper, and its change\n")
  rows = []
  for setting in SETTINGS:
    for m in TALKING:
      large, small = diff(*lead(setting, IMAGES[0], m)), diff(*lead(setting, IMAGES[1], m))
      zero = [0.0] * len(SEEDS)
      rows.append([setting, tick(m), paired(large, zero), paired(small, zero), paired(small, large)])
  table(["setting", "mixer", f"{IMAGES[0]:,} images", f"{IMAGES[1]:,} images", f"{IMAGES[1]:,} − {IMAGES[0]:,}"], rows)

  print("the same change with the image count, at each taper\n")
  rows = []
  for setting in SETTINGS:
    for m in TALKING:
      rows.append([setting, tick(m)] + [
        paired(diff(*lead(setting, IMAGES[1], m, (r,))), diff(*lead(setting, IMAGES[0], m, (r,)))) for r in TAPERS
      ])
  table(["setting", "mixer", *[f"taper {r}" for r in TAPERS]], rows)

  print("lead over the `self` mixer under each loss, averaged over direction and taper\n")
  rows = []
  for setting, images in GROUPS:
    for m in TALKING:
      rows.append([setting, f"{images:,}", tick(m)] + [paired(*lead(setting, images, m, losses=(loss,))) for loss in LOSSES])
  table(["setting", "images", "mixer", *LOSSES.values()], rows)


# ---- 3. the taper ----


def taper(runs: dict) -> None:
  print("## 3. The taper\n")
  print("trained weights of the channel (weights.trained)\n")
  rows = []
  at8 = weights(runs, channel_arm(*GROUPS[0], "ensemble", "fwd", "self", 8))
  for r in TAPERS:
    row = [str(r)]
    for d in DIRECTIONS:
      for m in MIXERS:
        counts = {weights(runs, channel_arm(*g, loss, d, m, r)) for g in GROUPS for loss in LOSSES}
        assert len(counts) == 1
        row.append(f"{counts.pop():,}")
    row.append(f"{weights(runs, channel_arm(*GROUPS[0], 'ensemble', 'fwd', 'self', r)) / at8:.3f}")
    rows.append(row)
  table(["taper", *[f"{d}, {tick(m)}" for d in DIRECTIONS for m in MIXERS], "share of the count at taper 8"], rows)

  print("accuracy at each taper, averaged over loss and direction\n")
  rows, pairs = [], []
  for setting, images in GROUPS:
    for m in MIXERS:
      at = {r: averaged(runs, channel_arms(setting, images, mixers=(m,), tapers=(r,))) for r in TAPERS}
      pairs += [(at[4], at[8]), (at[2], at[8])]
      rows.append(
        [setting, f"{images:,}", tick(m)] + [pm(at[r]) for r in TAPERS] + [paired(at[4], at[8]), paired(at[2], at[8]), paired(at[2], at[4])]
      )
  table(["setting", "images", "mixer", *[f"taper {r}" for r in TAPERS], "taper 4 − taper 8", "taper 2 − taper 8", "taper 2 − taper 4"], rows)

  print("taper 2 − taper 8 per cell (same setting, images, loss, direction and mixer)\n")
  for images in IMAGES:
    cell_pairs = [
      (by_seed(runs, channel_arm(setting, images, loss, d, m, 2)), by_seed(runs, channel_arm(setting, images, loss, d, m, 8)))
      for setting in SETTINGS for loss in LOSSES for d in DIRECTIONS for m in MIXERS
    ]
    print(f"{images} images: {tally(cell_pairs)}")
  print()

  print("taper 2 − taper 8 under each loss and direction, averaged over the three mixers\n")
  rows = []
  for setting, images in GROUPS:
    row = [setting, f"{images:,}"]
    for loss in LOSSES:
      for d in DIRECTIONS:
        row.append(paired(
          averaged(runs, channel_arms(setting, images, (loss,), (d,), MIXERS, (2,))),
          averaged(runs, channel_arms(setting, images, (loss,), (d,), MIXERS, (8,))),
        ))
    rows.append(row)
  table(["setting", "images", *[f"{name}, {d}" for name in LOSSES.values() for d in DIRECTIONS]], rows)


# ---- 4. the pooled models ----


def pooled_models(runs: dict) -> None:
  print("## 4. The channel against the pooled models trained on the same images\n")
  print("the pooled models, before and after their second phase\n")
  rows = []
  for setting, images in GROUPS:
    for arch in ARCHS:
      arm = pooled_arm(arch, setting, images)
      rows.append(
        [setting, f"{images:,}", tick(arch), f"{weights(runs, arm):,}", pm(before(runs, arm)), pm(by_seed(runs, arm)), paired(by_seed(runs, arm), before(runs, arm))]
      )
  table(["setting", "images", "architecture", "trained weights", "before the second phase", "after the second phase", "after − before"], rows)

  print("`cnn3_large` − `cnn3`, after the second phase\n")
  table(
    ["setting", "images", "`cnn3_large` − `cnn3`"],
    [
      [setting, f"{images:,}", paired(by_seed(runs, pooled_arm("cnn3_large", setting, images)), by_seed(runs, pooled_arm("cnn3", setting, images)))]
      for setting, images in GROUPS
    ],
  )

  print("the 36 channel arms of each setting and image count against each pooled model after its second phase\n")
  rows = []
  for setting, images in GROUPS:
    arms = channel_arms(setting, images)
    means = {arm: mean(by_seed(runs, arm)) for arm in arms}
    low, high = min(arms, key=means.get), max(arms, key=means.get)
    for arch in ARCHS:
      pooled = by_seed(runs, pooled_arm(arch, setting, images))
      marks = [beyond(by_seed(runs, arm), pooled) for arm in arms]
      above = sum(mean(diff(by_seed(runs, arm), pooled)) > 0 for arm in arms)
      rows.append(
        [setting, f"{images:,}", tick(arch), pm(pooled), paired(by_seed(runs, low), pooled), paired(by_seed(runs, high), pooled),
         str(above), str(marks.count(1)), str(marks.count(-1))]
      )
  table(
    ["setting", "images", "pooled model", "pooled accuracy", "least accurate channel arm − pooled", "most accurate channel arm − pooled",
     "channel arms above pooled", f"above beyond {T95} SE", f"below beyond {T95} SE"],
    rows,
  )

  print("the channel arm with the highest joint_val accuracy in each setting and image count\n")
  rows = []
  for setting, images in GROUPS:
    best = best_by_joint_val(runs, channel_arms(setting, images))
    rows.append(
      [setting, f"{images:,}", tick(best), pm(by_seed(runs, best, PICKED_BY)), pm(by_seed(runs, best)), paired(by_seed(runs, best), before(runs, best))]
      + [paired(by_seed(runs, best), by_seed(runs, pooled_arm(arch, setting, images))) for arch in ARCHS]
      + [paired(by_seed(runs, best), before(runs, f"pooled-{arch}")) for arch in ARCHS]
    )
  table(
    ["setting", "images", "channel arm", "joint_val accuracy", "test accuracy", "minus bagging",
     *[f"minus pooled {tick(a)} after its second phase" for a in ARCHS], *[f"minus pooled {tick(a)}, first phase only" for a in ARCHS]],
    rows,
  )

  print("channel − pooled `cnn3_large` after its second phase, taper 8, averaged over direction\n")
  for arch in ARCHS[::-1]:
    if arch != "cnn3_large":
      print("channel − pooled `cnn3` after its second phase, taper 8, averaged over direction\n")
    rows = []
    for setting, images in GROUPS:
      pooled = by_seed(runs, pooled_arm(arch, setting, images))
      for loss in LOSSES:
        rows.append(
          [setting, f"{images:,}", LOSSES[loss]]
          + [paired(averaged(runs, channel_arms(setting, images, (loss,), DIRECTIONS, (m,), (8,))), pooled) for m in MIXERS]
        )
    table(["setting", "images", "loss", *map(tick, MIXERS)], rows)


# ---- 5. the gate ----


def gate(runs: dict) -> None:
  print("## 5. The channel against the gate\n")
  print("all six gates per setting and image count\n")
  rows = []
  for setting, images in GROUPS:
    any_arm = gate_arm(setting, images, READS[0], WIDTHS[0])
    bagging = before(runs, any_arm)
    best = best_by_joint_val(runs, gate_arms(setting, images))
    for read in READS:
      for w in WIDTHS:
        arm = gate_arm(setting, images, read, w)
        rows.append(
          [setting, f"{images:,}", read, str(w), f"{weights(runs, arm):,}", pm(by_seed(runs, arm, PICKED_BY)), pm(by_seed(runs, arm)),
           paired(by_seed(runs, arm), bagging), "yes" if arm == best else ""]
        )
  table(["setting", "images", "read point", "width", "trained weights", "joint_val accuracy", "test accuracy", "minus bagging", "highest joint_val"], rows)

  print("read point and width, paired\n")
  rows = []
  for setting, images in GROUPS:
    at = {read: averaged(runs, gate_arms(setting, images, (read,))) for read in READS}
    wide = {w: averaged(runs, gate_arms(setting, images, widths=(w,))) for w in WIDTHS}
    rows.append(
      [setting, f"{images:,}", paired(at["stage2"], at["stage1"]), paired(at["stage3"], at["stage2"]), paired(at["stage3"], at["stage1"]), paired(wide[32], wide[8])]
    )
  table(["setting", "images", "`stage2` − `stage1`", "`stage3` − `stage2`", "`stage3` − `stage1`", "width 32 − width 8"], rows)

  print("width 32 − width 8 at each read point\n")
  table(
    ["setting", "images", *map(tick, READS)],
    [
      [setting, f"{images:,}"]
      + [paired(by_seed(runs, gate_arm(setting, images, read, 32)), by_seed(runs, gate_arm(setting, images, read, 8))) for read in READS]
      for setting, images in GROUPS
    ],
  )

  print("the 36 channel arms against the gate with the highest joint_val accuracy\n")
  rows = []
  for setting, images in GROUPS:
    best_gate = best_by_joint_val(runs, gate_arms(setting, images))
    g = by_seed(runs, best_gate)
    arms = channel_arms(setting, images)
    means = {arm: mean(by_seed(runs, arm)) for arm in arms}
    low, high = min(arms, key=means.get), max(arms, key=means.get)
    best_channel = best_by_joint_val(runs, arms)
    marks = [beyond(by_seed(runs, arm), g) for arm in arms]
    above = sum(mean(diff(by_seed(runs, arm), g)) > 0 for arm in arms)
    rows.append(
      [setting, f"{images:,}", tick(best_gate), pm(g), paired(by_seed(runs, low), g), paired(by_seed(runs, high), g),
       paired(by_seed(runs, best_channel), g), str(above), str(marks.count(1)), str(marks.count(-1))]
    )
  table(
    ["setting", "images", "gate", "gate accuracy", "least accurate channel arm − gate", "most accurate channel arm − gate",
     "channel arm with the highest joint_val − gate", "channel arms above the gate", f"above beyond {T95} SE", f"below beyond {T95} SE"],
    rows,
  )

  print("the gate with the highest joint_val accuracy against the pooled models after their second phase\n")
  table(
    ["setting", "images", *[f"gate − pooled {tick(a)}" for a in ARCHS]],
    [
      [setting, f"{images:,}"]
      + [paired(by_seed(runs, best_by_joint_val(runs, gate_arms(setting, images))), by_seed(runs, pooled_arm(a, setting, images))) for a in ARCHS]
      for setting, images in GROUPS
    ],
  )


# ---- 6. the loss ----


def loss(runs: dict) -> None:
  print("## 6. Joint loss against individual loss\n")
  print("averaged over direction and taper\n")
  rows = []
  for setting, images in GROUPS:
    for m in MIXERS:
      joint = averaged(runs, channel_arms(setting, images, ("ensemble",), mixers=(m,)))
      individual = averaged(runs, channel_arms(setting, images, ("per_expert",), mixers=(m,)))
      rows.append([setting, f"{images:,}", tick(m), pm(joint), pm(individual), paired(individual, joint)])
  table(["setting", "images", "mixer", "joint loss", "individual loss", "individual loss − joint loss"], rows)

  print("individual loss − joint loss at each direction and taper, averaged over the three mixers\n")
  rows = []
  for setting, images in GROUPS:
    for d in DIRECTIONS:
      rows.append([setting, f"{images:,}", d] + [
        paired(
          averaged(runs, channel_arms(setting, images, ("per_expert",), (d,), MIXERS, (r,))),
          averaged(runs, channel_arms(setting, images, ("ensemble",), (d,), MIXERS, (r,))),
        )
        for r in TAPERS
      ])
  table(["setting", "images", "direction", *[f"taper {r}" for r in TAPERS]], rows)

  print("per cell (same setting, images, direction, mixer and taper)\n")
  for setting, images in GROUPS:
    pairs = [
      (by_seed(runs, channel_arm(setting, images, "per_expert", d, m, r)), by_seed(runs, channel_arm(setting, images, "ensemble", d, m, r)))
      for d in DIRECTIONS for m in MIXERS for r in TAPERS
    ]
    print(f"{setting} {images}: {tally(pairs)}")
  print()


# ---- 7. did training finish ----


def best_epoch(history: list[dict]) -> int:
  return max(range(1, len(history)), key=lambda step: history[step][PICKED_BY])


def finished(runs: dict) -> None:
  print("## 7. Was joint_val accuracy still rising at epoch 30\n")

  def kinds(setting: str, images: int) -> dict[str, list[str]]:
    return {
      "channel, joint loss": channel_arms(setting, images, ("ensemble",)),
      "channel, individual loss": channel_arms(setting, images, ("per_expert",)),
      "gate": gate_arms(setting, images),
      "pooled `cnn3`": [pooled_arm("cnn3", setting, images)],
      "pooled `cnn3_large`": [pooled_arm("cnn3_large", setting, images)],
    }

  def late_rise(arms: list[str], key: str) -> list[float]:
    """Per seed: mean accuracy over epochs 26 to 30 minus over epochs 21 to 25, averaged over the arms."""
    out = []
    for s in SEEDS:
      rises = []
      for arm in arms:
        h = runs[arm, s]["history"]
        rises.append(100 * (mean(h[e][key] for e in range(26, 31)) - mean(h[e][key] for e in range(21, 26))))
      out.append(mean(rises))
    return out

  zero = [0.0] * len(SEEDS)
  rows = []
  for setting, images in GROUPS:
    for label, arms in kinds(setting, images).items():
      bests = [best_epoch(runs[arm, s]["history"]) for arm in arms for s in SEEDS]
      window = sum(epochs_around_best(runs[arm, s]["history"])[-1] == EPOCHS for arm in arms for s in SEEDS)
      rows.append(
        [setting, f"{images:,}", label, str(len(bests)), str(sum(b == EPOCHS for b in bests)), str(window), str(sum(b <= 5 for b in bests)),
         f"{median(bests):g}", paired(late_rise(arms, PICKED_BY), zero), paired(late_rise(arms, ACC), zero)]
      )
  table(
    ["setting", "images", "arms", "runs", "best joint_val epoch is 30", "5-epoch window reaches 30", "best joint_val epoch ≤ 5", "median best epoch",
     "joint_val, epochs 26–30 minus 21–25", "test, epochs 26–30 minus 21–25"],
    rows,
  )

  epochs = (0, 1, 2, 5, 10, 15, 20, 25, 30)
  for key, name in ((PICKED_BY, "joint_val"), (ACC, "test")):
    print(f"{name} accuracy by epoch, mean over seeds and arms\n")
    rows = []
    for setting, images in GROUPS:
      for label, arms in kinds(setting, images).items():
        rows.append(
          [setting, f"{images:,}", label]
          + [f"{mean(100 * runs[arm, s]['history'][e][key] for arm in arms for s in SEEDS):.1f}" for e in epochs]
        )
    table(["setting", "images", "arms", *[f"epoch {e}" for e in epochs]], rows)

  print("picked score minus the last epoch's test accuracy\n")
  rows = []
  for setting, images in GROUPS:
    for label, arms in kinds(setting, images).items():
      picked = averaged(runs, arms)
      last = [mean(100 * runs[arm, s]["history"][-1][ACC] for arm in arms) for s in SEEDS]
      rows.append([setting, f"{images:,}", label, paired(picked, last)])
  table(["setting", "images", "arms", "picked − last epoch"], rows)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--cache", type=Path, help="keep the runs in this file, and read it if it exists")
  args = parser.parse_args()

  print("## 0. Checks\n")
  problems = check_log()
  runs, loading = load(args.cache)
  problems += loading + check_runs(runs)
  if problems:
    print("\nSTOP, the runs are not what was expected:")
    for problem in problems:
      print(" ", problem)
    raise SystemExit(1)
  print(f"every run: {EPOCHS} joint epochs, an expert cap of {job.EXPERT_SAMPLES}, {EPOCHS + 1} steps if it trains weights and 1 if not.")
  fixed = ("experts.budget.epochs", "experts.budget.lr", "joint.lr", "joint.batch_size", "data.split_seed", "channel.key_dim", "channel.value_dim", "rounds")
  values = {key: sorted({run["params"][key] for run in runs.values() if key in run["params"]}) for key in fixed}
  print("params with one value wherever they are logged: " + ", ".join(f"{key} {' '.join(v)}" for key, v in values.items()) + "\n")
  check_weights(runs)
  problems = check_step0(runs)
  check_digests(runs)
  if problems:
    print("STOP:")
    for problem in problems:
      print(" ", problem)
    raise SystemExit(1)

  experts_alone(runs)
  against_self(runs)
  taper(runs)
  pooled_models(runs)
  gate(runs)
  loss(runs)
  finished(runs)


if __name__ == "__main__":
  main()
