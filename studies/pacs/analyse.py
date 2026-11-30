"""
Tables for the PACS study (docs/studies/pacs.md), read from the team's MLflow
server.

  uv run python -m studies.pacs.analyse [--cache runs.json]

Reads experiment `v3`, tags study=pacs and pass=1, with the mlflow client and
the login in ~/.mlflow/credentials. --cache keeps what was read in a file and
reads that file the next time. The class counts of the test sets are read
from the dataset in data/.

The experts-alone runs have only step 0: test/accuracy there is bagging, and
test/expert_accuracy/expert{i} is expert i alone. A classifier run is one
number: the median of test accuracy over the 5 trained epochs around its best
joint_val epoch (testbed/results.py). Values are accuracy points (x100),
mean ± SE over the 5 trial seeds. Every comparison is paired by seed: the
difference per seed, then mean ± SE, and in brackets the number of seeds
where the difference is above zero. "Averaged over" targets or domains
averages within each seed first, so n stays 5.

The ensemble job (the runs with a `size` tag) is read the same way: a channel,
gate or pooled phase 2 run at its 5 epochs around the best joint_val epoch,
and step 0 of a channel or gate run as bagging. Its tables cover the pairs of
image size and target whose arms are all on the server, so the command can be
run while the job is still going.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median, stdev

from studies.pacs import DOMAINS, STUDY
from studies.pacs import run as job
from testbed.results import PICKED_BY, epochs_around_best, median_around_best

EXPERIMENT = "v3"
SEEDS = (0, 1, 2, 3, 4)
ARCHS = job.ARCHS
EXPERT_EPOCHS = job.EXPERT_EPOCHS
READOUT_ARCHS = job.READOUT_ARCHS
READOUT_EPOCHS = job.FULL_EPOCHS
SIZES = tuple(job.SIZES)
IMAGES = tuple(str(n or "all") for n in job.JOINT_SAMPLES)
MIXERS = job.MIXERS
OTHERS = MIXERS[:1] + MIXERS[2:]  # the mixers compared with `self`
MATCHED = ((4, 8), (1, 2))  # taper and gate width with about the same trained weights
HEADS = ("linear", "mlp")
SINGLES = ("0", "1", "2")
READS = (*SINGLES, "all")
ACC = "test/accuracy"
EXPERT_ACC = [f"test/expert_accuracy/expert{i}" for i in range(3)]
EXPERT_VAL = [f"joint_val/expert_accuracy/expert{i}" for i in range(3)]
KEYS = (ACC, PICKED_BY, "joint/accuracy", *EXPERT_ACC, *EXPERT_VAL)
T95 = 2.78  # two-sided 95% bound in SEs for n = 5
CHANCE = 100 / 7
ROOT = Path(__file__).resolve().parent.parent.parent
LOGS = {"experts": ROOT / "pacs.log", "readout": ROOT / "readout.log", "ensemble": ROOT / "ensemble.log"}


def sources(target: str) -> list[str]:
  """The experts' domains, in expert order."""
  return [d for d in DOMAINS if d != target]


def show(domain: str) -> str:
  return domain.removeprefix("pacs_").replace("_", " ")


def expert_arm(target: str, arch: str, epochs: int, test: str) -> str:
  return f"{target}-{arch}-e{epochs}-experts-on-{test}"


def readout_arm(target: str, arch: str, test: str) -> str:
  return f"{target}-{arch}-readout-on-{test}"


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
  # a run started while the pages are read can come back on two of them
  found = list({run.info.run_id: run for run in found}.values())

  def one(run) -> dict:
    metrics = {
      key: [(p.step, p.value) for p in client.get_metric_history(run.info.run_id, key)]
      for key in KEYS
      if key in run.data.metrics
    }
    return {"status": run.info.status, "tags": dict(run.data.tags), "params": dict(run.data.params), "metrics": metrics}

  with ThreadPoolExecutor(16) as pool:
    return list(pool.map(one, found))


def load(cache: Path | None) -> list[dict]:
  """Every run, with history[step][key] added."""
  if cache and cache.exists():
    rows = json.loads(cache.read_text())
  else:
    rows = read_server()
    if cache:
      cache.write_text(json.dumps(rows))
  for row in rows:
    steps: dict[int, dict[str, float]] = {}
    for key, points in row["metrics"].items():
      for step, value in points:
        assert key not in steps.setdefault(step, {}), (row["tags"]["arm"], key, step)
        steps[step][key] = value
    assert sorted(steps) == list(range(len(steps))), row["tags"]["arm"]
    row["history"] = [steps[step] for step in sorted(steps)]
  return rows


def class_counts() -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]], dict[str, dict[str, int]]]:
  """Images per class in each domain, in its test set, and in the test set with
  the expert and joint images added (--test-unused), split as testbed.data.load does."""
  import numpy as np
  from datasets import load_dataset

  from testbed.data.load import DATASETS
  from testbed.data.split import stratified_split

  whole, out, unused = {}, {}, {}
  for domain in DOMAINS:
    entry = DATASETS[domain]
    labels = load_dataset(entry["path"], cache_dir=str(ROOT / "data"))["train"].select_columns(["domain", "label"])
    labels = labels.filter(lambda d: d == entry["domain"], input_columns="domain")
    split = labels.train_test_split(entry["test_frac"], stratify_by_column="label", seed=0)
    test, train = split["test"]["label"], np.array(split["train"]["label"])
    parts = stratified_split(train, (0.5, 0.4, 0.1), 0)
    rest = [*test, *train[parts["expert"]].tolist(), *train[parts["joint"]].tolist()]
    names = labels.features["label"].names
    for into, part in ((whole, labels["label"]), (out, test), (unused, rest)):
      counts = Counter(part)
      into[domain] = {names[i]: counts[i] for i in range(len(names))}
  return whole, out, unused


# ---- checks ----


def check_logs() -> list[str]:
  problems = []
  for name, path in LOGS.items():
    if not path.exists():
      problems.append(f"{path} is missing")
      continue
    lines = path.read_text(errors="replace").splitlines()
    failed = [line for line in lines if line.startswith("FAILED") or "failed arms:" in line]
    errors = sum("Traceback" in line for line in lines)
    trials = sum("] trial seed " in line for line in lines)
    print(f"{path.name}: {len(failed)} lines naming a failed arm, {errors} tracebacks, {trials} per-run result lines.")
    problems += failed
  return problems


def index(rows: list[dict]) -> tuple[dict, dict, list[str]]:
  """The experts-alone runs by (arm, seed) and the classifier runs by (arm, head, reads, seed)."""
  problems = []
  experts, readouts = {}, {}
  expected_experts = [arm.split()[1] for arm in job.arms()]
  expected_readouts = [arm.split()[1] for arm in job.readout_arms()]
  for row in rows:
    tags = row["tags"]
    seed = int(tags["trial_seed"])
    if row["status"] != "FINISHED":
      problems.append(f"{tags['arm']} seed {seed}: {row['status']}")
    if "head" in tags:
      key, into = (tags["arm"], tags["head"], tags["reads"], seed), readouts
    else:
      key, into = (tags["arm"], seed), experts
    if key in into:
      problems.append(f"{key}: more than one run")
    into[key] = row
  want = {(arm, s) for arm in expected_experts for s in SEEDS}
  missing, extra = want - set(experts), set(experts) - want
  print(
    f"experts alone: {len(experts)} runs over {len({a for a, _ in experts})} arms; the runner builds {len(expected_experts)} arms. "
    f"Missing (arm, seed): {len(missing)}. Not in the runner: {len(extra)}."
  )
  problems += [f"missing {k}" for k in sorted(missing)] + [f"unexpected {k}" for k in sorted(extra)]
  want = {(arm, h, r, s) for arm in expected_readouts for h in HEADS for r in READS for s in SEEDS}
  missing, extra = want - set(readouts), set(readouts) - want
  print(
    f"classifier: {len(readouts)} runs over {len({k[0] for k in readouts})} arms and {len({k[:3] for k in readouts})} combinations of arm, head and reads; "
    f"the runner builds {len(expected_readouts)} arms. Missing (arm, head, reads, seed): {len(missing)}. Not in the runner: {len(extra)}."
  )
  problems += [f"missing {k}" for k in sorted(missing)] + [f"unexpected {k}" for k in sorted(extra)]

  for (arm, seed), row in experts.items():
    if len(row["history"]) != 1 or row["params"]["weights.trained"] != "0":
      problems.append(f"{arm} seed {seed}: {len(row['history'])} steps")
    target = row["tags"]["target"]
    if [row["params"][f"expert{i}.dataset"] for i in range(3)] != sources(target):
      problems.append(f"{arm}: expert domains are not {sources(target)}")
    if arm != expert_arm(target, row["tags"]["arch"], int(row["params"]["experts.budget.epochs"]), row["params"]["data.test"][2:-2]):
      problems.append(f"{arm}: tags and params disagree with the arm name")
  for (arm, head, reads, seed), row in readouts.items():
    params = row["params"]
    if len(row["history"]) != job.EPOCHS + 1 or params["experts.budget.epochs"] != str(READOUT_EPOCHS):
      problems.append(f"{arm} {head} {reads} seed {seed}: {len(row['history'])} steps, expert epochs {params['experts.budget.epochs']}")
    if arm != readout_arm(row["tags"]["target"], row["tags"]["arch"], params["data.test"][2:-2]):
      problems.append(f"{arm}: tags and params disagree with the arm name")
    if params["pool.group"] != ("[0, 1, 2]" if reads == "all" else f"[{reads}]"):
      problems.append(f"{arm} {head} {reads}: reads experts {params['pool.group']}")
  print(f"steps: 1 in every experts-alone run, {job.EPOCHS + 1} in every classifier run: {'yes' if not problems else 'see below'}.")
  fixed = ("experts.budget.lr", "experts.budget.batch_size", "joint.lr", "joint.batch_size", "joint.loss", "data.split_seed")
  for label, runs in (("experts alone", experts), ("classifier", readouts)):
    values = {key: sorted({row["params"][key] for row in runs.values() if key in row["params"]}) for key in fixed}
    print(f"{label}, params with one value: " + ", ".join(f"{key} {' '.join(v)}" for key, v in values.items() if len(v) == 1))
  per_expert = {arch: sorted({int(row["params"]["weights.experts"]) // 3 for row in experts.values() if row["tags"]["arch"] == arch}) for arch in ARCHS}
  print("weights of one expert (weights.experts / 3): " + ", ".join(f"{arch} {' '.join(f'{n:,}' for n in v)}" for arch, v in per_expert.items()))
  return experts, readouts, problems


def check_digests(experts: dict, readouts: dict) -> list[str]:
  """One set of expert weights per target, architecture, expert epochs and seed, in both jobs."""
  digests: dict[tuple, set[str]] = {}
  for (arm, seed), row in experts.items():
    key = (row["tags"]["target"], row["tags"]["arch"], row["params"]["experts.budget.epochs"], seed)
    digests.setdefault(key, set()).add(row["params"]["pool.digest"])
  first = {key: set(value) for key, value in digests.items()}
  for (arm, head, reads, seed), row in readouts.items():
    key = (row["tags"]["target"], row["tags"]["arch"], row["params"]["experts.budget.epochs"], seed)
    digests.setdefault(key, set()).add(row["params"]["pool.digest"])
  several = [key for key, value in digests.items() if len(value) != 1]
  shared = sum(key in first for key in digests)
  print(
    f"pool.digest: {len(digests)} combinations of target, architecture, expert epochs and seed; "
    f"{len(several)} have more than one digest across test sets and the two jobs.\n"
  )
  assert shared == len(first)
  return [f"{key}: {len(digests[key])} expert digests" for key in several]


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


def minus(values: list[float], constant: float) -> str:
  return paired(values, [constant] * len(values))


def beyond(a: list[float], b: list[float], bound: float = T95) -> int:
  """+1 or −1 if a − b is further than `bound` SEs (2.78 unless given) from zero, else 0."""
  d = diff(a, b)
  if se(d) == 0:
    return 0 if mean(d) == 0 else (1 if mean(d) > 0 else -1)
  if abs(mean(d)) <= bound * se(d):
    return 0
  return 1 if mean(d) > 0 else -1


def tally(pairs: list[tuple[list[float], list[float]]]) -> str:
  signs = [mean(diff(a, b)) > 0 for a, b in pairs]
  marks = [beyond(a, b) for a, b in pairs]
  return (
    f"{len(pairs)} differences: {sum(signs)} above zero, {len(signs) - sum(signs)} at or below; "
    f"beyond {T95} SE: {marks.count(1)} above, {marks.count(-1)} below."
  )


def averaged(lists: list[list[float]]) -> list[float]:
  """Per seed, the average over several per-seed lists."""
  return [mean(values) for values in zip(*lists)]


def table(header: list[str], rows: list[list[str]]) -> None:
  print("| " + " | ".join(header) + " |")
  print("|" + "---|" * len(header))
  for row in rows:
    print("| " + " | ".join(row) + " |")
  print()


def tick(name: str) -> str:
  return f"`{name}`"


# ---- the experts alone ----


class Experts:
  def __init__(self, runs: dict):
    self.runs = runs

  def value(self, target: str, arch: str, epochs: int, test: str, metric: str = ACC) -> list[float]:
    return [100 * self.runs[expert_arm(target, arch, epochs, test), s]["history"][0][metric] for s in SEEDS]

  def bagging(self, target: str, arch: str, epochs: int, test: str) -> list[float]:
    return self.value(target, arch, epochs, test)

  def expert(self, target: str, arch: str, epochs: int, test: str, i: int, split: str = "test") -> list[float]:
    return self.value(target, arch, epochs, test, (EXPERT_ACC if split == "test" else EXPERT_VAL)[i])

  def of_domain(self, domain: str, arch: str, epochs: int, test: str) -> list[float]:
    """The expert trained on `domain`, on `test`'s test set, averaged over the targets it is an expert for."""
    return averaged([
      self.expert(target, arch, epochs, test, sources(target).index(domain)) for target in DOMAINS if target != domain
    ])

  def in_domain(self, arch: str, epochs: int) -> list[float]:
    return averaged([self.of_domain(d, arch, epochs, d) for d in DOMAINS])

  def out_of_domain(self, arch: str, epochs: int) -> list[float]:
    return averaged([self.of_domain(d, arch, epochs, t) for d in DOMAINS for t in DOMAINS if t != d])

  def picked(self, target: str, arch: str, epochs: int) -> list[int]:
    """Per seed, the expert with the highest accuracy on the target's joint_val images."""
    val = [self.expert(target, arch, epochs, target, i, "joint_val") for i in range(3)]
    return [max(range(3), key=lambda i: val[i][s]) for s in SEEDS]

  def picked_on_target(self, target: str, arch: str, epochs: int) -> list[float]:
    on_test = [self.expert(target, arch, epochs, target, i) for i in range(3)]
    return [on_test[i][s] for s, i in zip(SEEDS, self.picked(target, arch, epochs))]

  def target_bagging(self, arch: str, epochs: int) -> list[float]:
    return averaged([self.bagging(t, arch, epochs, t) for t in DOMAINS])


def test_sets(whole: dict, counts: dict, unused: dict) -> dict[str, float]:
  print("## 1. The domains and their test sets\n")
  print("images per class in each domain\n")
  table(
    ["domain", *next(iter(whole.values())), "total"],
    [[show(d), *[f"{v:,}" for v in c.values()], f"{sum(c.values()):,}"] for d, c in whole.items()],
  )
  print("images per class in each test set\n")
  rows, majority = [], {}
  for domain in DOMAINS:
    c = counts[domain]
    top = max(c, key=c.get)
    majority[domain] = 100 * c[top] / sum(c.values())
    rows.append([show(domain), *[str(v) for v in c.values()], str(sum(c.values())), top, f"{majority[domain]:.2f}", f"{CHANCE:.2f}"])
  table(["domain", *next(iter(counts.values())), "total", "majority class", "majority-class rate", "chance"], rows)
  return majority


def experts_alone(e: Experts, majority: dict[str, float]) -> None:
  print("## 2. The experts alone\n")
  print("each expert on its own domain's test set, averaged over the three targets it is an expert for\n")
  rows = []
  for d in DOMAINS:
    for epochs in EXPERT_EPOCHS:
      rows.append([show(d), str(epochs), f"{majority[d]:.2f}"] + [pm(e.of_domain(d, arch, epochs, d)) for arch in ARCHS])
  table(["expert and test domain", "expert epochs", "majority-class rate", *map(tick, ARCHS)], rows)

  print("the same, minus the majority-class rate of the test set\n")
  rows = []
  for d in DOMAINS:
    for epochs in EXPERT_EPOCHS:
      rows.append([show(d), str(epochs)] + [minus(e.of_domain(d, arch, epochs, d), majority[d]) for arch in ARCHS])
  table(["expert and test domain", "expert epochs", *map(tick, ARCHS)], rows)

  for epochs in EXPERT_EPOCHS[::-1]:
    print(f"each expert on each domain's test set, {epochs} expert epochs\n")
    rows = []
    for arch in ARCHS:
      for d in DOMAINS:
        rows.append([tick(arch), show(d)] + [pm(e.of_domain(d, arch, epochs, t)) for t in DOMAINS])
    rows.append(["", "majority-class rate"] + [f"{majority[t]:.2f}" for t in DOMAINS])
    table(["architecture", "expert's domain", *[f"on {show(t)}" for t in DOMAINS]], rows)

  print("out of domain, minus the majority-class rate of the test set, 100 expert epochs\n")
  rows = []
  for arch in ARCHS:
    for d in DOMAINS:
      rows.append([tick(arch), show(d)] + ["" if t == d else minus(e.of_domain(d, arch, 100, t), majority[t]) for t in DOMAINS])
  table(["architecture", "expert's domain", *[f"on {show(t)}" for t in DOMAINS]], rows)
  for epochs in EXPERT_EPOCHS:
    pairs = [(e.of_domain(d, arch, epochs, t), [majority[t]] * 5) for arch in ARCHS for d in DOMAINS for t in DOMAINS if t != d]
    print(f"expert out of domain minus the majority-class rate, {epochs} expert epochs: {tally(pairs)}")
  print()

  print("in domain and out of domain, averaged over the four expert domains and, out of domain, the three other test sets\n")
  rows = []
  for epochs in EXPERT_EPOCHS:
    for arch in ARCHS:
      rows.append([str(epochs), tick(arch), pm(e.in_domain(arch, epochs)), pm(e.out_of_domain(arch, epochs)), paired(e.in_domain(arch, epochs), e.out_of_domain(arch, epochs))])
  table(["expert epochs", "architecture", "in domain", "out of domain", "in domain − out of domain"], rows)

  print("the experts' domains for each target\n")
  table(["target", "expert 0", "expert 1", "expert 2"], [[show(t), *map(show, sources(t))] for t in DOMAINS])

  for epochs in EXPERT_EPOCHS[::-1]:
    print(f"on the held-out target's test set, {epochs} expert epochs\n")
    rows = []
    for t in DOMAINS:
      for arch in ARCHS:
        bag = e.bagging(t, arch, epochs, t)
        picked = e.picked_on_target(t, arch, epochs)
        rows.append(
          [show(t), tick(arch), f"{majority[t]:.2f}"]
          + [pm(e.expert(t, arch, epochs, t, i)) for i in range(3)]
          + [pm(picked), pm(bag), paired(bag, picked), minus(bag, majority[t])]
        )
    table(
      ["target", "architecture", "majority-class rate", "expert 0", "expert 1", "expert 2", "expert picked by joint_val", "bagging", "bagging − picked expert", "bagging − majority-class rate"],
      rows,
    )
    cells = [(t, arch) for t in DOMAINS for arch in ARCHS]
    print(f"bagging − picked expert, per target and architecture, {epochs} expert epochs: " + tally([(e.bagging(t, a, epochs, t), e.picked_on_target(t, a, epochs)) for t, a in cells]))
    print(f"bagging − majority-class rate, per target and architecture, {epochs} expert epochs: " + tally([(e.bagging(t, a, epochs, t), [majority[t]] * 5) for t, a in cells]) + "\n")
    print(f"which expert is picked by joint_val accuracy on the target, {epochs} expert epochs, seeds 0 to 4\n")
    table(
      ["target", *map(tick, ARCHS)],
      [[show(t)] + [" ".join(str(i) for i in e.picked(t, arch, epochs)) for arch in ARCHS] for t in DOMAINS],
    )

  print("100 expert epochs minus 30\n")
  rows = []
  for arch in ARCHS:
    rows.append(
      [tick(arch), paired(e.in_domain(arch, 100), e.in_domain(arch, 30)), paired(e.out_of_domain(arch, 100), e.out_of_domain(arch, 30)),
       paired(e.target_bagging(arch, 100), e.target_bagging(arch, 30))]
    )
  table(["architecture", "in domain", "out of domain", "bagging on the held-out target"], rows)

  print("100 expert epochs minus 30, each expert on its own domain\n")
  table(
    ["expert and test domain", *map(tick, ARCHS)],
    [[show(d)] + [paired(e.of_domain(d, arch, 100, d), e.of_domain(d, arch, 30, d)) for arch in ARCHS] for d in DOMAINS],
  )

  print("each width minus `stream16`\n")
  rows = []
  for epochs in EXPERT_EPOCHS:
    for arch in ARCHS[1:]:
      rows.append(
        [str(epochs), tick(arch), paired(e.in_domain(arch, epochs), e.in_domain("stream16", epochs)),
         paired(e.out_of_domain(arch, epochs), e.out_of_domain("stream16", epochs)),
         paired(e.target_bagging(arch, epochs), e.target_bagging("stream16", epochs))]
      )
  table(["expert epochs", "architecture", "in domain", "out of domain", "bagging on the held-out target"], rows)

  print("each width minus the next narrower one\n")
  rows = []
  for epochs in EXPERT_EPOCHS:
    for narrow, wide in zip(ARCHS, ARCHS[1:]):
      rows.append(
        [str(epochs), f"{tick(wide)} − {tick(narrow)}", paired(e.in_domain(wide, epochs), e.in_domain(narrow, epochs)),
         paired(e.out_of_domain(wide, epochs), e.out_of_domain(narrow, epochs)),
         paired(e.target_bagging(wide, epochs), e.target_bagging(narrow, epochs))]
      )
  table(["expert epochs", "architectures", "in domain", "out of domain", "bagging on the held-out target"], rows)

  print("`stream128` minus `stream16`, each expert on its own domain\n")
  table(
    ["expert and test domain", *[f"{n} expert epochs" for n in EXPERT_EPOCHS]],
    [[show(d)] + [paired(e.of_domain(d, "stream128", n, d), e.of_domain(d, "stream16", n, d)) for n in EXPERT_EPOCHS] for d in DOMAINS],
  )

  print("bagging on the held-out target, averaged over the four targets\n")
  table(
    ["expert epochs", *map(tick, ARCHS)],
    [[str(n)] + [pm(e.target_bagging(arch, n)) for arch in ARCHS] for n in EXPERT_EPOCHS],
  )

  print("on a source domain's test set: bagging and the in-domain expert, averaged over the three targets with that source\n")
  rows, pairs = [], {n: [] for n in EXPERT_EPOCHS}
  for d in DOMAINS:
    for epochs in EXPERT_EPOCHS:
      row = [show(d), str(epochs)]
      for arch in ARCHS:
        bag = averaged([e.bagging(t, arch, epochs, d) for t in DOMAINS if t != d])
        own = e.of_domain(d, arch, epochs, d)
        row += [pm(bag), paired(bag, own)]
        pairs[epochs] += [
          (e.bagging(t, arch, epochs, d), e.expert(t, arch, epochs, d, sources(t).index(d))) for t in DOMAINS if t != d
        ]
      rows.append(row)
  table(
    ["test domain", "expert epochs", *[f"{tick(arch)} {what}" for arch in ARCHS for what in ("bagging", "bagging − in-domain expert")]],
    rows,
  )
  for epochs in EXPERT_EPOCHS:
    print(f"bagging − in-domain expert per target, source test set and architecture, {epochs} expert epochs: {tally(pairs[epochs])}")
  print()


# ---- the classifier on the experts' streams ----


class Readouts:
  def __init__(self, runs: dict):
    self.runs = runs

  def history(self, target: str, arch: str, test: str, head: str, reads: str, seed: int) -> list[dict]:
    return self.runs[readout_arm(target, arch, test), head, reads, seed]["history"]

  def score(self, target: str, arch: str, test: str, head: str, reads: str, metric: str = ACC) -> list[float]:
    return [100 * median_around_best(self.history(target, arch, test, head, reads, s), metric) for s in SEEDS]

  def picked(self, target: str, arch: str, head: str) -> list[str]:
    """Per seed, the single expert whose classifier has the highest joint_val accuracy on the target."""
    val = {r: self.score(target, arch, target, head, r, PICKED_BY) for r in SINGLES}
    return [max(SINGLES, key=lambda r: val[r][s]) for s in SEEDS]

  def picked_single(self, target: str, arch: str, head: str) -> list[float]:
    on_test = {r: self.score(target, arch, target, head, r) for r in SINGLES}
    return [on_test[r][s] for s, r in zip(SEEDS, self.picked(target, arch, head))]

  def in_domain(self, target: str, arch: str, test: str, head: str) -> list[float]:
    return self.score(target, arch, test, head, str(sources(target).index(test)))

  def out_of_domain(self, target: str, arch: str, test: str, head: str) -> list[float]:
    own = str(sources(target).index(test))
    return averaged([self.score(target, arch, test, head, r) for r in SINGLES if r != own])

  # averaged over the three targets that have `test` as a source
  def source_all(self, arch: str, test: str, head: str) -> list[float]:
    return averaged([self.score(t, arch, test, head, "all") for t in DOMAINS if t != test])

  def source_single(self, arch: str, test: str, head: str) -> list[float]:
    return averaged([self.in_domain(t, arch, test, head) for t in DOMAINS if t != test])

  def target_gain(self, arch: str, head: str, targets=DOMAINS) -> list[float]:
    """All three minus the single picked by joint_val, on the held-out target, averaged over targets."""
    return averaged([diff(self.score(t, arch, t, head, "all"), self.picked_single(t, arch, head)) for t in targets])

  def source_gain(self, arch: str, head: str, tests=DOMAINS) -> list[float]:
    """All three minus the in-domain single, on source test sets, averaged over the pairs of target and source."""
    return averaged([
      diff(self.score(t, arch, d, head, "all"), self.in_domain(t, arch, d, head)) for d in tests for t in DOMAINS if t != d
    ])


ZERO = [0.0] * len(SEEDS)


def classifier(r: Readouts, e: Experts, majority: dict[str, float]) -> None:
  print("## 3. The classifier on the experts' streams\n")
  print("trained weights of the classifier (weights.trained)\n")
  rows = []
  for arch in READOUT_ARCHS:
    for head in HEADS:
      counts = [
        {int(row["params"]["weights.trained"]) for (arm, h, reads, s), row in r.runs.items() if h == head and row["tags"]["arch"] == arch and (reads == "all") == many}
        for many in (False, True)
      ]
      assert all(len(c) == 1 for c in counts)
      rows.append([tick(arch), head, *[f"{c.pop():,}" for c in counts]])
  table(["architecture", "classifier", "one expert", "all three"], rows)

  print("on the held-out target's test set\n")
  rows, pairs = [], []
  for t in DOMAINS:
    for arch in READOUT_ARCHS:
      for head in HEADS:
        everyone, single = r.score(t, arch, t, head, "all"), r.picked_single(t, arch, head)
        pairs.append((everyone, single))
        rows.append(
          [show(t), tick(arch), head, f"{majority[t]:.2f}"]
          + [pm(r.score(t, arch, t, head, reads)) for reads in SINGLES]
          + [pm(single), pm(everyone), paired(everyone, single), minus(everyone, majority[t])]
        )
  table(
    ["target", "architecture", "classifier", "majority-class rate", "expert 0", "expert 1", "expert 2", "single picked by joint_val", "all three", "all three − picked single", "all three − majority-class rate"],
    rows,
  )
  print(f"all three − picked single, per target, architecture and classifier: {tally(pairs)}\n")

  print("all three minus each single expert, on the held-out target's test set\n")
  rows, pairs = [], []
  for t in DOMAINS:
    for arch in READOUT_ARCHS:
      for head in HEADS:
        everyone = r.score(t, arch, t, head, "all")
        singles = [r.score(t, arch, t, head, reads) for reads in SINGLES]
        pairs += [(everyone, s) for s in singles]
        rows.append([show(t), tick(arch), head] + [paired(everyone, s) for s in singles] + [paired(everyone, averaged(singles))])
  table(["target", "architecture", "classifier", "− expert 0", "− expert 1", "− expert 2", "− mean of the three singles"], rows)
  print(f"all three − a single expert, per target, architecture, classifier and expert: {tally(pairs)}\n")

  print("which single is picked by joint_val accuracy on the target, seeds 0 to 4\n")
  table(
    ["target", *[f"{tick(arch)}, {head}" for arch in READOUT_ARCHS for head in HEADS]],
    [[show(t)] + [" ".join(r.picked(t, arch, head)) for arch in READOUT_ARCHS for head in HEADS] for t in DOMAINS],
  )

  print("on the held-out target, averaged over the four targets\n")
  rows = []
  for arch in READOUT_ARCHS:
    for head in HEADS:
      single = averaged([r.picked_single(t, arch, head) for t in DOMAINS])
      everyone = averaged([r.score(t, arch, t, head, "all") for t in DOMAINS])
      rows.append([tick(arch), head, pm(single), pm(everyone), paired(everyone, single)])
  table(["architecture", "classifier", "single picked by joint_val", "all three", "all three − picked single"], rows)

  print("on a source domain's test set, averaged over the three targets with that source\n")
  rows = []
  for d in DOMAINS:
    for arch in READOUT_ARCHS:
      for head in HEADS:
        single, everyone = r.source_single(arch, d, head), r.source_all(arch, d, head)
        others = averaged([r.out_of_domain(t, arch, d, head) for t in DOMAINS if t != d])
        rows.append([show(d), tick(arch), head, f"{majority[d]:.2f}", pm(others), pm(single), pm(everyone), paired(everyone, single), paired(everyone, others)])
  table(
    ["test domain", "architecture", "classifier", "majority-class rate", "an out-of-domain expert", "the in-domain expert", "all three", "all three − in-domain expert", "all three − an out-of-domain expert"],
    rows,
  )

  print("all three − the in-domain expert, for each target and source test set\n")
  rows, pairs = [], {arch: [] for arch in READOUT_ARCHS}
  for t in DOMAINS:
    for d in sources(t):
      row = [show(t), show(d)]
      for arch in READOUT_ARCHS:
        for head in HEADS:
          a, b = r.score(t, arch, d, head, "all"), r.in_domain(t, arch, d, head)
          pairs[arch].append((a, b))
          row.append(paired(a, b))
      rows.append(row)
  table(["target", "test domain", *[f"{tick(arch)}, {head}" for arch in READOUT_ARCHS for head in HEADS]], rows)
  for arch in READOUT_ARCHS:
    print(f"{arch}: {tally(pairs[arch])}")
  print()

  print("on source test sets, averaged over the twelve pairs of target and source\n")
  rows = []
  for arch in READOUT_ARCHS:
    for head in HEADS:
      single = averaged([r.in_domain(t, arch, d, head) for d in DOMAINS for t in DOMAINS if t != d])
      everyone = averaged([r.score(t, arch, d, head, "all") for d in DOMAINS for t in DOMAINS if t != d])
      rows.append([tick(arch), head, pm(single), pm(everyone), paired(everyone, single)])
  table(["architecture", "classifier", "the in-domain expert", "all three", "all three − in-domain expert"], rows)

  print("the advantage of all three at each width, and `stream16` minus `stream64`\n")
  rows = []
  for head in HEADS:
    scopes = {"held-out target, four targets": lambda arch: r.target_gain(arch, head)}
    scopes |= {f"held-out target {show(t)}": (lambda arch, t=t: r.target_gain(arch, head, (t,))) for t in DOMAINS}
    scopes |= {"source test sets, twelve pairs": lambda arch: r.source_gain(arch, head)}
    scopes |= {f"source test set {show(d)}": (lambda arch, d=d: r.source_gain(arch, head, (d,))) for d in DOMAINS}
    for label, gain in scopes.items():
      narrow, wide = gain("stream16"), gain("stream64")
      rows.append([head, label, paired(narrow, ZERO), paired(wide, ZERO), paired(narrow, wide)])
  table(["classifier", "test sets", "advantage at `stream16`", "advantage at `stream64`", "`stream16` − `stream64`"], rows)

  print("the classifier against the same experts' bagging (experts alone, 100 expert epochs), on the held-out target\n")
  rows = []
  for t in DOMAINS:
    for arch in READOUT_ARCHS:
      bag = e.bagging(t, arch, READOUT_EPOCHS, t)
      own = e.picked_on_target(t, arch, READOUT_EPOCHS)
      row = [show(t), tick(arch), pm(own), pm(bag)]
      for head in HEADS:
        row += [paired(r.picked_single(t, arch, head), bag), paired(r.score(t, arch, t, head, "all"), bag)]
      rows.append(row)
  for arch in READOUT_ARCHS:
    bag = averaged([e.bagging(t, arch, READOUT_EPOCHS, t) for t in DOMAINS])
    own = averaged([e.picked_on_target(t, arch, READOUT_EPOCHS) for t in DOMAINS])
    row = ["four targets", tick(arch), pm(own), pm(bag)]
    for head in HEADS:
      row += [
        paired(averaged([r.picked_single(t, arch, head) for t in DOMAINS]), bag),
        paired(averaged([r.score(t, arch, t, head, "all") for t in DOMAINS]), bag),
      ]
    rows.append(row)
  table(
    ["target", "architecture", "expert picked by joint_val, own answer", "bagging",
     *[f"{head}, {what} − bagging" for head in HEADS for what in ("picked single", "all three")]],
    rows,
  )

  print("the classifier against the same experts' bagging and in-domain expert, on a source domain's test set, averaged over the three targets with that source\n")
  rows = []
  for d in (*DOMAINS, None):
    for arch in READOUT_ARCHS:
      tests = DOMAINS if d is None else (d,)
      cells = [(t, x) for x in tests for t in DOMAINS if t != x]
      bag = averaged([e.bagging(t, arch, READOUT_EPOCHS, x) for t, x in cells])
      own = averaged([e.expert(t, arch, READOUT_EPOCHS, x, sources(t).index(x)) for t, x in cells])
      row = ["four domains" if d is None else show(d), tick(arch), pm(own), pm(bag)]
      for head in HEADS:
        single = averaged([r.in_domain(t, arch, x, head) for t, x in cells])
        everyone = averaged([r.score(t, arch, x, head, "all") for t, x in cells])
        row += [paired(single, own), paired(everyone, own), paired(everyone, bag)]
      rows.append(row)
  table(
    ["test domain", "architecture", "in-domain expert, own answer", "bagging",
     *[f"{head}, {what}" for head in HEADS for what in ("in-domain single − own answer", "all three − own answer", "all three − bagging")]],
    rows,
  )

  print("MLP minus linear\n")
  rows = []
  for arch in READOUT_ARCHS:
    pairs = [(t, d) for d in DOMAINS for t in DOMAINS if t != d]
    rows.append([
      tick(arch),
      paired(averaged([r.picked_single(t, arch, "mlp") for t in DOMAINS]), averaged([r.picked_single(t, arch, "linear") for t in DOMAINS])),
      paired(averaged([r.score(t, arch, t, "mlp", "all") for t in DOMAINS]), averaged([r.score(t, arch, t, "linear", "all") for t in DOMAINS])),
      paired(averaged([r.in_domain(t, arch, d, "mlp") for t, d in pairs]), averaged([r.in_domain(t, arch, d, "linear") for t, d in pairs])),
      paired(averaged([r.score(t, arch, d, "mlp", "all") for t, d in pairs]), averaged([r.score(t, arch, d, "linear", "all") for t, d in pairs])),
    ])
  table(["architecture", "held-out target, picked single", "held-out target, all three", "source test sets, in-domain expert", "source test sets, all three"], rows)

  print("where the classifier runs are read, and their accuracy on the images they train on at epoch 30\n")
  rows = []
  for scope in ("held-out target", "source test sets"):
    for arch in READOUT_ARCHS:
      for head in HEADS:
        for many in (False, True):
          cells = [(t, x) for x in DOMAINS for t in DOMAINS if (t == x) == (scope == "held-out target")]
          kinds = ("all",) if many else SINGLES
          histories = [r.history(t, arch, x, head, reads, s) for t, x in cells for reads in kinds for s in SEEDS]
          bests = [max(range(1, len(h)), key=lambda step: h[step][PICKED_BY]) for h in histories]
          reach = sum(epochs_around_best(h)[-1] == job.EPOCHS for h in histories)
          picked = [mean(100 * median_around_best(r.history(t, arch, x, head, reads, s)) for t, x in cells for reads in kinds) for s in SEEDS]
          last = [mean(100 * r.history(t, arch, x, head, reads, s)[-1][ACC] for t, x in cells for reads in kinds) for s in SEEDS]
          fit = [mean(100 * r.history(t, arch, x, head, reads, s)[-1]["joint/accuracy"] for t, x in cells for reads in kinds) for s in SEEDS]
          rise = [
            mean(
              100 * (mean(h[n][PICKED_BY] for n in range(26, 31)) - mean(h[n][PICKED_BY] for n in range(21, 26)))
              for h in (r.history(t, arch, x, head, reads, s) for t, x in cells for reads in kinds)
            )
            for s in SEEDS
          ]
          rows.append(
            [scope, tick(arch), head, "all three" if many else "one expert", str(len(histories)), f"{median(bests):g}", str(sum(b <= 5 for b in bests)),
             str(reach), paired(rise, ZERO), paired(picked, last), pm(fit)]
          )
  table(
    ["test sets", "architecture", "classifier", "reads", "runs", "median best joint_val epoch", "best epoch ≤ 5", "5-epoch window reaches 30",
     "joint_val, epochs 26 to 30 minus 21 to 25", "picked − last epoch, test", "accuracy on the joint images, epoch 30"],
    rows,
  )


# ---- the ensemble: pooled models, gate and channel ----


def index_ensemble(rows: list[dict]) -> tuple[dict, list[tuple[int, str]], list[str]]:
  """The finished runs by (arm, seed), and the pairs of size and target with every arm."""
  problems, runs, unfinished = [], {}, []
  expected = [arm.split()[1] for _, arm in job.ensemble_arms()]
  for row in rows:
    key = (row["tags"]["arm"], int(row["tags"]["trial_seed"]))
    if row["status"] != "FINISHED":
      unfinished.append(f"{key[0]} seed {key[1]}: {row['status']}")
    elif key in runs:
      problems.append(f"{key}: more than one run")
    else:
      runs[key] = row
  problems += [f"unexpected {key}" for key in sorted(set(runs) - {(arm, s) for arm in expected for s in SEEDS})]
  whole = [arm for arm in expected if all((arm, s) in runs for s in SEEDS)]
  print(
    f"ensemble: {len(runs)} finished runs over {len({a for a, _ in runs})} arms; the runner builds {len(expected)} arms and {len(expected) * len(SEEDS)} runs. "
    f"Arms with 5 finished runs: {len(whole)}. Runs not finished: {len(unfinished)}."
  )
  for line in unfinished:
    print(" ", line)
  print("\narms with 5 finished runs, of the arms the runner builds\n")
  done, table_rows = [], []
  for size in SIZES:
    for target in DOMAINS:
      arms = [arm for arm in expected if arm.startswith(f"{target}-{size}-")]
      have = sum(arm in whole for arm in arms)
      table_rows.append([str(size), show(target), str(have), str(len(arms))])
      if have == len(arms):
        done.append((size, target))
  table(["size", "target", "arms with 5 runs", "arms"], table_rows)

  for (arm, seed), row in runs.items():
    params, tags = row["params"], row["tags"]
    alone = "experts-on" in arm or arm == f"{tags['target']}-{tags['size']}-pooled-{tags['arch']}"
    if len(row["history"]) != (1 if alone else job.EPOCHS + 1) or params["experts.budget.epochs"] != str(job.FULL_EPOCHS):
      problems.append(f"{arm} seed {seed}: {len(row['history'])} steps, expert epochs {params['experts.budget.epochs']}")
    if tags["arch"] != params["experts.arch"] or params["data.joint_samples"] != {"200": "200"}.get(tags.get("images"), "None"):
      problems.append(f"{arm}: tags and params disagree")
    if "mixer" in tags and (tags["mixer"], tags["taper"], tags["loss"]) != (params["channel.mixer"], params["channel.width"], params["joint.loss"]):
      problems.append(f"{arm}: tags and params disagree")
  return runs, done, problems


class Ensemble:
  def __init__(self, runs: dict, done: list[tuple[int, str]]):
    self.runs, self.done = runs, done

  def scopes(self, size: int) -> list[tuple[str, tuple[str, ...]]]:
    """Each target whose arms are all there and, when all four are, their average."""
    out = [(show(t), (t,)) for t in DOMAINS if (size, t) in self.done]
    return out + [("four targets", DOMAINS)] * (len(out) == len(DOMAINS))

  def rows(self, size: int, target: str, rest: str) -> list[dict]:
    return [self.runs[f"{target}-{size}-{rest}", s] for s in SEEDS]

  def score(self, size: int, target: str, rest: str, metric: str = ACC) -> list[float]:
    return [100 * median_around_best(row["history"], metric) for row in self.rows(size, target, rest)]

  def start(self, size: int, target: str, rest: str, metric: str = ACC) -> list[float]:
    return [100 * row["history"][0][metric] for row in self.rows(size, target, rest)]

  def on(self, size: int, target: str, test: str) -> str:
    return f"experts-on-{test if test == target else test.replace('pacs', job.SIZES[size])}"

  def bagging(self, size: int, target: str, test: str | None = None) -> list[float]:
    return self.start(size, target, self.on(size, target, test or target))

  def expert(self, size: int, target: str, test: str, i: int, split: str = "test") -> list[float]:
    return self.start(size, target, self.on(size, target, test), (EXPERT_ACC if split == "test" else EXPERT_VAL)[i])

  def picked_expert(self, size: int, target: str) -> list[float]:
    """Per seed, the expert with the highest accuracy on the target's joint_val images, on the target."""
    val = [self.expert(size, target, target, i, "joint_val") for i in range(3)]
    test = [self.expert(size, target, target, i) for i in range(3)]
    return [test[max(range(3), key=lambda i: val[i][s])][s] for s in SEEDS]

  def picked(self, size: int, target: str, rests: list[str]) -> str:
    """Of several arms, the one with the highest joint_val score, averaged over seeds."""
    return max(rests, key=lambda rest: mean(self.score(size, target, rest, PICKED_BY)))

  def best(self, size: int, targets: tuple[str, ...], rests: list[str]) -> list[float]:
    return averaged([self.score(size, t, self.picked(size, t, rests)) for t in targets])

  def over(self, size: int, targets: tuple[str, ...], value) -> list[float]:
    return averaged([value(size, t) for t in targets])

  def mean_of(self, size: int, targets: tuple[str, ...], rests: list[str]) -> list[float]:
    return averaged([self.score(size, t, rest) for t in targets for rest in rests])


def channel(images: str, loss: str, direction: str, mixer: str, taper: int) -> str:
  return f"{images}-{loss}-{direction}-{mixer}-r{taper}"


def gate(images: str, read: str, width: int) -> str:
  return f"{images}-moe-{read}-w{width}"


def grid(images=IMAGES, losses=job.LOSSES, directions=tuple(job.EXCHANGE), tapers=job.TAPERS) -> list[tuple]:
  return [(i, lo, d, r) for i in images for lo in losses for d in directions for r in tapers]


def channels(mixers=MIXERS, **axes) -> list[str]:
  return [channel(i, lo, d, m, r) for i, lo, d, r in grid(**axes) for m in mixers]


def gates(images=IMAGES, widths=job.GATE_WIDTHS) -> list[str]:
  return [gate(i, read, w) for i in images for read in job.GATE_READS for w in widths]


def marks(pairs: list[tuple[list[float], list[float]]], bounds: tuple[float, ...] = (T95,)) -> list[str]:
  """Of the differences a − b: how many, how many above zero, and how many beyond each bound in SEs, above and below."""
  out = [str(len(pairs)), str(sum(mean(diff(a, b)) > 0 for a, b in pairs))]
  for bound in bounds:
    beyonds = [beyond(a, b, bound) for a, b in pairs]
    out += [str(beyonds.count(1)), str(beyonds.count(-1))]
  return out


def marks_header(bounds: tuple[float, ...] = (T95,)) -> list[str]:
  return ["cells", "above zero", *[f"{side} by {bound:g} SE" for bound in bounds for side in ("above", "below")]]


BOUNDS = (1, T95)


def ensemble_checks(e: Ensemble, unused: dict) -> list[str]:
  problems = []
  print("weights (weights.experts and weights.trained), and the trained weights as a share of the three experts'\n")
  rows = []
  for size in SIZES:
    found: dict[str, set[int]] = {}
    for (arm, _), row in e.runs.items():
      tags, params = row["tags"], row["params"]
      if tags["size"] != str(size):
        continue
      if "taper" in tags:
        found.setdefault(f"channel, r = {tags['taper']}", set()).add(int(params["weights.trained"]))
        found.setdefault("three experts", set()).add(int(params["weights.experts"]))
      elif "-moe-" in arm:
        found.setdefault(f"gate, width {arm.rsplit('-w', 1)[1]}", set()).add(int(params["weights.trained"]))
      elif "pooled" in arm:
        found.setdefault(f"pooled {tick(tags['arch'])}", set()).add(int(params["weights.experts"]))
    problems += [f"size {size}, {name}: weight counts {sorted(v)}" for name, v in found.items() if len(v) != 1]
    experts = min(found["three experts"])
    for name in sorted(found, key=lambda n: (n != "three experts", n)):
      rows.append([str(size), name, f"{min(found[name]):,}", f"{100 * min(found[name]) / experts:.2f}"])
  table(["size", "", "weights", "% of the three experts"], rows)

  digests: dict[tuple, set[str]] = {}
  for (arm, seed), row in e.runs.items():
    tags, pooled = row["tags"], "pooled" in arm
    digests.setdefault((tags["size"], tags["target"], tags["arch"] if pooled else "", seed), set()).add(row["params"]["pool.digest"])
  several = [key for key, value in digests.items() if len(value) != 1]
  problems += [f"{key}: {len(digests[key])} expert digests" for key in several]
  print(
    f"pool.digest: {len(digests)} combinations of size, target, seed and experts or pooled model; "
    f"{len(several)} have more than one digest across their arms (every test set, image count, gate, channel and phase)."
  )
  spread = 0.0
  for size, target in e.done:
    for seed in SEEDS:
      first = [e.runs[f"{target}-{size}-{rest}", seed]["history"][0][ACC] for rest in [e.on(size, target, target), *gates(), *channels()]]
      spread = max(spread, max(first) - min(first))
      for arch in job.POOLED_ARCHS:
        first = [e.runs[f"{target}-{size}-{rest}", seed]["history"][0][ACC] for rest in [f"pooled-{arch}", *[f"{i}-pooled-{arch}" for i in IMAGES]]]
        spread = max(spread, max(first) - min(first))
  print(f"step 0: the largest difference in test accuracy between arms that share experts or a pooled model, within a seed, is {100 * spread:.4f} points.\n")

  print("images the target is tested on in the ensemble job (its test, expert and joint images)\n")
  rows, majority = [], {}
  for domain in DOMAINS:
    c = unused[domain]
    top = max(c, key=c.get)
    majority[domain] = 100 * c[top] / sum(c.values())
    rows.append([show(domain), *[str(v) for v in c.values()], f"{sum(c.values()):,}", top, f"{majority[domain]:.2f}"])
  table(["target", *next(iter(unused.values())), "total", "majority class", "majority-class rate"], rows)
  for size, target in e.done:
    total = sum(unused[target].values())
    right = [v * total / 100 for v in e.bagging(size, target)]
    if any(abs(n - round(n)) > 0.01 for n in right):
      problems.append(f"{target} at {size}: accuracy is not a count out of {total}")
  return problems, majority


def ensemble(e: Ensemble, old: Experts, majority: dict[str, float], source_majority: dict[str, float]) -> None:
  everything = [(size, label, targets) for size in SIZES for label, targets in e.scopes(size)]
  single = [(size, label, targets) for size, label, targets in everything if len(targets) == 1]

  def lead(size: int, label: str) -> list[str]:
    return [str(size), label]

  print("## 5. The ensemble job: the experts alone\n")
  print("each expert on its own domain's test set, on the other two source test sets, and on the target\n")
  rows = []
  for size, label, (t,) in single:
    for i, d in enumerate(sources(t)):
      others = averaged([e.expert(size, t, x, i) for x in sources(t) if x != d])
      rows.append(
        [*lead(size, label), show(d), f"{source_majority[d]:.2f}", pm(e.expert(size, t, d, i)), pm(others), pm(e.expert(size, t, t, i)), minus(e.expert(size, t, t, i), majority[t])]
      )
  table(["size", "target", "expert's domain", "majority-class rate, own domain", "own domain", "other two source domains", "target", "target − its majority-class rate"], rows)

  print("on the target: bagging, the expert picked by joint_val, and the majority-class rate\n")
  rows = []
  for size, label, targets in everything:
    bag, picked = e.over(size, targets, e.bagging), e.over(size, targets, e.picked_expert)
    rate = mean(majority[t] for t in targets)
    rows.append([*lead(size, label), f"{rate:.2f}", pm(picked), pm(bag), paired(bag, picked), minus(bag, rate)])
  table(["size", "target", "majority-class rate", "expert picked by joint_val", "bagging", "bagging − picked expert", "bagging − majority-class rate"], rows)

  print("on the source test sets: bagging and the in-domain expert, averaged over the three source domains\n")
  rows = []
  for size, label, targets in everything:
    cells = [(t, d) for t in targets for d in sources(t)]
    bag = averaged([e.bagging(size, t, d) for t, d in cells])
    own = averaged([e.expert(size, t, d, sources(t).index(d)) for t, d in cells])
    rows.append([*lead(size, label), pm(own), pm(bag), paired(bag, own)])
  table(["size", "target", "in-domain expert", "bagging", "bagging − in-domain expert"], rows)

  print("bagging on the target, each seed\n")
  rows = []
  for size, label, (t,) in single:
    bag = e.bagging(size, t)
    rows.append([*lead(size, label), *[f"{v:.2f}" for v in bag], f"{stdev(bag):.2f}"])
  table(["size", "target", *[f"seed {s}" for s in SEEDS], "SD"], rows)

  print(f"`{job.ARCH}` at size 64 against the first job's `stream64` experts, 100 expert epochs\n")
  rows = []
  for label, targets in e.scopes(64):
    cells = [(t, d) for t in targets for d in sources(t)]
    for name, new, before in (
      ("in-domain expert, source test sets",
       averaged([e.expert(64, t, d, sources(t).index(d)) for t, d in cells]),
       averaged([old.expert(t, "stream64", 100, d, sources(t).index(d)) for t, d in cells])),
      ("out-of-domain expert, source test sets",
       averaged([e.expert(64, t, d, i) for t, d in cells for i in range(3) if sources(t)[i] != d]),
       averaged([old.expert(t, "stream64", 100, d, i) for t, d in cells for i in range(3) if sources(t)[i] != d])),
      ("bagging, source test sets",
       averaged([e.bagging(64, t, d) for t, d in cells]),
       averaged([old.bagging(t, "stream64", 100, d) for t, d in cells])),
      ("bagging, target (other test images)",
       e.over(64, targets, e.bagging),
       averaged([old.bagging(t, "stream64", 100, t) for t in targets])),
    ):
      rows.append([label, name, pm(before), pm(new), paired(new, before)])
  table(["target", "", "`stream64`", f"`{job.ARCH}`", f"`{job.ARCH}` − `stream64`"], rows)

  print("## 6. The ensemble job: accuracy on the target\n")
  print("every kind of arm, averaged over its arms at both image counts\n")
  rows = []
  for size, label, targets in everything:
    rate = mean(majority[t] for t in targets)
    rows.append(
      [*lead(size, label), f"{rate:.2f}", pm(e.over(size, targets, e.bagging))]
      + [pm(e.mean_of(size, targets, channels((m,)))) for m in MIXERS]
      + [pm(e.mean_of(size, targets, gates()))]
      + [pm(e.mean_of(size, targets, [f"pooled-{arch}"])) for arch in job.POOLED_ARCHS]
      + [pm(e.mean_of(size, targets, [f"{i}-pooled-{arch}" for i in IMAGES])) for arch in job.POOLED_ARCHS]
    )
  table(
    ["size", "target", "majority-class rate", "bagging", *map(tick, MIXERS), "gate",
     *[f"pooled {tick(a)}, phase 1" for a in job.POOLED_ARCHS], *[f"pooled {tick(a)}, phase 2" for a in job.POOLED_ARCHS]],
    rows,
  )

  print("## 7. The ensemble job: the channel against `self`\n")
  summary, every = [], {(size, m): [] for size in SIZES for m in OTHERS}
  for size, label, targets in everything:
    print(f"each mixer minus `self`, size {size}, {label}\n")
    rows, pairs = [], {m: [] for m in OTHERS}
    for images, loss, direction, _ in grid(tapers=(0,)):
      row = [images, loss, direction]
      for m in OTHERS:
        for taper in job.TAPERS:
          a = e.mean_of(size, targets, [channel(images, loss, direction, m, taper)])
          b = e.mean_of(size, targets, [channel(images, loss, direction, "self", taper)])
          pairs[m].append((a, b))
          row.append(paired(a, b))
      rows.append(row)
    table(["images", "loss", "dir", *[f"{tick(m)}, r = {r}" for m in OTHERS for r in job.TAPERS]], rows)
    for m in OTHERS:
      if len(targets) == 1:
        every[size, m] += pairs[m]
      summary.append([*lead(size, label), tick(m), paired(e.mean_of(size, targets, channels((m,))), e.mean_of(size, targets, channels(("self",)))), *marks(pairs[m], BOUNDS)])
  for (size, m), pairs in every.items():
    if pairs:
      summary.append([str(size), "every target, cell by cell", tick(m), "", *marks(pairs, BOUNDS)])
  for m in OTHERS:
    summary.append(["both", "every target, cell by cell", tick(m), "", *marks(every[SIZES[0], m] + every[SIZES[1], m], BOUNDS)])
  print("each mixer minus `self`: the average over the 24 cells of image count, loss, direction and taper, and the cells counted\n")
  table(["size", "target", "mixer", "mixer − `self`", *marks_header(BOUNDS)], summary)

  print("each mixer minus `self` along each axis, averaged over the other axes\n")
  rows = []
  for size, label, targets in everything:
    for m in OTHERS:
      row = [*lead(size, label), tick(m)]
      for axes in (
        *[{"images": (i,)} for i in IMAGES], *[{"tapers": (r,)} for r in job.TAPERS],
        *[{"losses": (lo,)} for lo in job.LOSSES], *[{"directions": (d,)} for d in job.EXCHANGE],
      ):
        row.append(paired(e.mean_of(size, targets, channels((m,), **axes)), e.mean_of(size, targets, channels(("self",), **axes))))
      rows.append(row)
  table(
    ["size", "target", "mixer", *[f"images {i}" for i in IMAGES], *[f"r = {r}" for r in job.TAPERS], *job.LOSSES, *job.EXCHANGE],
    rows,
  )

  print("## 8. The ensemble job: trained arms against bagging\n")
  print("each kind of arm minus bagging (its own step 0), averaged over its arms, and the arms counted\n")
  rows = []
  for size, label, targets in everything:
    bag = e.over(size, targets, e.bagging)
    kinds = [(tick(m), channels((m,))) for m in MIXERS] + [("gate", gates())]
    kinds += [(f"pooled {tick(arch)}, phase 2 minus phase 1", [f"{i}-pooled-{arch}" for i in IMAGES]) for arch in job.POOLED_ARCHS]
    for name, rests in kinds:
      def base(rest: str) -> list[float]:
        return e.over(size, targets, lambda s, t: e.start(s, t, rest))

      pairs = [(e.mean_of(size, targets, [rest]), base(rest)) for rest in rests]
      both = [
        paired(e.mean_of(size, targets, [r for r in rests if r.startswith(f"{i}-")]), averaged([base(r) for r in rests if r.startswith(f"{i}-")]))
        for i in IMAGES
      ]
      rows.append([*lead(size, label), name, pm(bag) if "pooled" not in name else pm(averaged([base(r) for r in rests])), *both, *marks(pairs)])
  table(["size", "target", "arms", "step 0", *[f"trained − step 0, images {i}" for i in IMAGES], *marks_header()], rows)

  print("the arm furthest above bagging and the arm furthest below, among the 72 channel arms and 12 gate arms\n")
  rows = []
  for size, label, (t,) in single:
    bag = e.bagging(size, t)
    gains = {rest: mean(diff(e.score(size, t, rest), bag)) for rest in [*channels(), *gates()]}
    for rest in (max(gains, key=gains.get), min(gains, key=gains.get)):
      rows.append([*lead(size, label), tick(rest), pm(e.score(size, t, rest)), paired(e.score(size, t, rest), bag)])
  table(["size", "target", "arm", "accuracy", "arm − bagging"], rows)

  print("## 9. The ensemble job: the channel against the gate\n")
  print("the gate at each read point and width\n")
  rows = []
  for size, label, targets in everything:
    for images in IMAGES:
      for width in job.GATE_WIDTHS:
        rows.append([*lead(size, label), images, str(width)] + [pm(e.mean_of(size, targets, [gate(images, read, width)])) for read in job.GATE_READS])
  table(["size", "target", "images", "width", *map(tick, job.GATE_READS)], rows)

  print("channel minus gate at about the same trained weights: averaged over loss and direction and over read points, and each picked by joint_val\n")
  rows = []
  for size, label, targets in everything:
    for images in IMAGES:
      for taper, width in MATCHED:
        of_gate = [gate(images, read, width) for read in job.GATE_READS]
        row = [*lead(size, label), images, str(taper), str(width), pm(e.mean_of(size, targets, of_gate))]
        for m in MIXERS:
          of_mixer = channels((m,), images=(images,), tapers=(taper,))
          row.append(paired(e.mean_of(size, targets, of_mixer), e.mean_of(size, targets, of_gate)))
        row.append(paired(e.best(size, targets, channels(images=(images,), tapers=(taper,))), e.best(size, targets, of_gate)))
        rows.append(row)
  table(
    ["size", "target", "images", "taper r", "gate width", "gate", *[f"{tick(m)} − gate" for m in MIXERS], "picked channel arm − picked gate arm"],
    rows,
  )

  print("## 10. The ensemble job: the channel against the pooled models\n")
  x4, x15 = job.POOLED_ARCHS
  print("the pooled models after phase 1\n")
  rows = []
  for size, label, targets in everything:
    a, b = e.mean_of(size, targets, [f"pooled-{x4}"]), e.mean_of(size, targets, [f"pooled-{x15}"])
    rows.append([*lead(size, label), pm(e.over(size, targets, e.bagging)), pm(a), pm(b), paired(b, a), paired(a, e.over(size, targets, e.bagging))])
  table(["size", "target", "bagging", tick(x4), tick(x15), f"{tick(x15)} − {tick(x4)}", f"{tick(x4)} − bagging"], rows)

  print("the pooled models after phase 2\n")
  rows = []
  for size, label, targets in everything:
    for images in IMAGES:
      a, b = e.mean_of(size, targets, [f"{images}-pooled-{x4}"]), e.mean_of(size, targets, [f"{images}-pooled-{x15}"])
      rows.append(
        [*lead(size, label), images, pm(a), paired(a, e.mean_of(size, targets, [f"pooled-{x4}"])), pm(b),
         paired(b, e.mean_of(size, targets, [f"pooled-{x15}"])), paired(b, a)]
      )
  table(["size", "target", "images", tick(x4), "phase 2 − phase 1", tick(x15), "phase 2 − phase 1", f"{tick(x15)} − {tick(x4)}"], rows)

  print("channel minus pooled model: the 36 channel arms of an image count averaged, and the one picked by joint_val\n")
  rows = []
  for size, label, targets in everything:
    for images in IMAGES:
      arms = channels(images=(images,))
      for name, value in (
        ("average of the 36 arms", e.mean_of(size, targets, arms)),
        ("arm picked by joint_val", e.best(size, targets, arms)),
      ):
        rows.append(
          [*lead(size, label), images, name, pm(value)]
          + [paired(value, e.mean_of(size, targets, [f"pooled-{arch}"])) for arch in job.POOLED_ARCHS]
          + [paired(value, e.mean_of(size, targets, [f"{images}-pooled-{arch}"])) for arch in job.POOLED_ARCHS]
        )
  table(
    ["size", "target", "images", "channel", "accuracy", *[f"− {tick(a)}, phase 1" for a in job.POOLED_ARCHS], *[f"− {tick(a)}, phase 2" for a in job.POOLED_ARCHS]],
    rows,
  )

  print("the channel arm picked by joint_val\n")
  table(
    ["size", "target", *[f"images {i}" for i in IMAGES]],
    [[*lead(size, label)] + [tick(e.picked(size, t, channels(images=(i,)))) for i in IMAGES] for size, label, (t,) in single],
  )

  print("## 11. The ensemble job: the axes\n")
  print("the channel arms along each axis, averaged over the other axes\n")
  rows = []
  for size, label, targets in everything:
    for m in MIXERS:
      def of(**axes) -> list[float]:
        return e.mean_of(size, targets, channels((m,), **axes))

      r4, r2, r1 = job.TAPERS
      rows.append(
        [*lead(size, label), tick(m), paired(of(images=("all",)), of(images=("200",))), paired(of(tapers=(r4,)), of(tapers=(r2,))), paired(of(tapers=(r2,)), of(tapers=(r1,))),
         paired(of(losses=("per_expert",)), of(losses=("ensemble",))), paired(of(directions=("bwd",)), of(directions=("fwd",)))]
      )
  table(["size", "target", "mixer", "images all − 200", "r 4 − 2", "r 2 − 1", "`per_expert` − `ensemble`", "bwd − fwd"], rows)

  print("the gate along its axes, averaged over the other axes\n")
  rows = []
  for size, label, targets in everything:
    def of(keep) -> list[float]:
      return e.mean_of(size, targets, [g for g in gates() if keep(g)])

    w2, w8 = job.GATE_WIDTHS
    rows.append(
      [*lead(size, label), paired(of(lambda g: g.startswith("all-")), of(lambda g: g.startswith("200-"))),
       paired(of(lambda g: g.endswith(f"w{w8}")), of(lambda g: g.endswith(f"w{w2}"))),
       paired(of(lambda g: "stage2" in g), of(lambda g: "stage1" in g)), paired(of(lambda g: "stage3" in g), of(lambda g: "stage2" in g))]
    )
  table(["size", "target", "images all − 200", f"width {w8} − {w2}", "`stage2` − `stage1`", "`stage3` − `stage2`"], rows)

  print("size 128 minus size 64, for the targets with every arm at both sizes\n")
  rows = []
  for label, targets in e.scopes(128):
    if all((64, t) in e.done for t in targets):
      def both(value) -> str:
        return paired(value(128), value(64))

      rows.append(
        [label, both(lambda s: e.over(s, targets, e.bagging)),
         both(lambda s: averaged([e.expert(s, t, d, sources(t).index(d)) for t in targets for d in sources(t)]))]
        + [both(lambda s, m=m: e.mean_of(s, targets, channels((m,)))) for m in MIXERS]
        + [both(lambda s: e.mean_of(s, targets, gates()))]
        + [both(lambda s, a=a: e.mean_of(s, targets, [f"pooled-{a}"])) for a in job.POOLED_ARCHS]
      )
  table(["target", "bagging", "in-domain expert, source test sets", *map(tick, MIXERS), "gate", *[f"pooled {tick(a)}, phase 1" for a in job.POOLED_ARCHS]], rows)

  print("## 12. The ensemble job: where the runs are read\n")
  rows = []
  for size in SIZES:
    targets = [t for t in DOMAINS if (size, t) in e.done]
    kinds = [(tick(m), lambda i, m=m: channels((m,), images=(i,))) for m in MIXERS] + [("gate", lambda i: gates((i,)))]
    kinds += [(f"pooled {tick(a)}", lambda i, a=a: [f"{i}-pooled-{a}"]) for a in job.POOLED_ARCHS]
    for name, rests in kinds if targets else []:
      for images in IMAGES:
        per_seed = [[e.runs[f"{t}-{size}-{rest}", s]["history"] for t in targets for rest in rests(images)] for s in SEEDS]
        histories = [h for group in per_seed for h in group]
        bests = [max(range(1, len(h)), key=lambda step: h[step][PICKED_BY]) for h in histories]
        def each(value) -> list[float]:
          return [mean(100 * value(h) for h in group) for group in per_seed]

        rows.append(
          [str(size), name, images, str(len(histories)), f"{median(bests):g}", str(sum(b <= 5 for b in bests)), str(sum(epochs_around_best(h)[-1] == job.EPOCHS for h in histories)),
           pm(each(lambda h: h[-1]["joint/accuracy"])),
           paired(each(lambda h: median_around_best(h, PICKED_BY)), each(lambda h: median_around_best(h))),
           paired(each(lambda h: median_around_best(h)), each(lambda h: h[-1][ACC])),
           paired(each(lambda h: h[-1][ACC]), each(lambda h: h[0][ACC]))]
        )
  table(
    ["size", "arms", "images", "runs", "median best joint_val epoch", "best epoch ≤ 5", "5-epoch window reaches 30", "accuracy on the joint images, epoch 30",
     "joint_val − test, picked epochs", "test, picked − last epoch", "test, last epoch − step 0"],
    rows,
  )

  print("spread over seeds: the SD of a run's accuracy over the 5 seeds, averaged over arms\n")
  rows = []
  for size, label, (t,) in single:
    def sd(rests: list[str]) -> str:
      return f"{mean(stdev(e.score(size, t, rest)) for rest in rests):.2f}"

    def gain(rests: list[str]) -> str:
      return f"{mean(stdev(diff(e.score(size, t, rest), e.bagging(size, t))) for rest in rests):.2f}"

    rows.append(
      [*lead(size, label), f"{stdev(e.bagging(size, t)):.2f}", sd(channels()), gain(channels()), sd(gates()),
       sd([f"pooled-{a}" for a in job.POOLED_ARCHS]),
       f"{mean(stdev(diff(e.score(size, t, channel(*c[:3], m, c[3])), e.score(size, t, channel(*c[:3], 'self', c[3])))) for c in grid() for m in OTHERS):.2f}"]
    )
  table(["size", "target", "bagging", "channel arms", "channel arm − bagging", "gate arms", "pooled models, phase 1", "mixer − `self`"], rows)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--cache", type=Path, help="keep the runs in this file, and read it if it exists")
  args = parser.parse_args()

  print("## 0. Checks\n")
  problems = check_logs()
  rows = load(args.cache)
  experts, readouts, found = index([row for row in rows if "size" not in row["tags"]])
  problems += found
  problems += check_digests(experts, readouts)
  whole, counts, unused = class_counts()
  print("## 4. The ensemble job: checks\n")
  runs, done, found = index_ensemble([row for row in rows if "size" in row["tags"]])
  ens = Ensemble(runs, done)
  found, target_majority = ensemble_checks(ens, unused)
  problems += found
  if problems:
    print("STOP, the runs are not what was expected:")
    for problem in problems[:40]:
      print(" ", problem)
    raise SystemExit(1)

  e, r = Experts(experts), Readouts(readouts)
  majority = test_sets(whole, counts, unused)
  experts_alone(e, majority)
  classifier(r, e, majority)
  ensemble(ens, e, target_majority, majority)


if __name__ == "__main__":
  main()
