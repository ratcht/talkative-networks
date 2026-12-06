"""
The experts alone, at every stream width and number of expert epochs, a
classifier on their streams (readout.py), and the ensemble: the pooled
models, the gate and the channel, trained on the source domains and tested
on the target (docs/studies/pacs.md).

  uv run python -m studies.pacs.run experts [extra testbed.run flags]
  uv run python -m studies.pacs.run readout [extra testbed.run flags]
  uv run python -m studies.pacs.run ensemble [extra testbed.run flags]
"""

import subprocess
import sys

from studies.pacs import DOMAINS, STUDY

PASS = 1  # tagged on every run; bump it when rerunning with other settings
ARCHS = ("stream16", "stream32", "stream64", "stream128")
EXPERT_EPOCHS = (30, 100)
READOUT_ARCHS = ("stream16", "stream64")
FULL_EPOCHS = 100  # of expert training in the readout and ensemble jobs
EPOCHS = 30  # of joint training: the classifier, the gate, the channel, a pooled model's phase 2

SIZES = {64: "pacs", 128: "pacs128"}  # image size: dataset name
ARCH = "stream64x4"
POOLED_ARCHS = (ARCH, "stream64x15")
JOINT_SAMPLES = (None, 200)  # per source domain; None is every image
CHANNEL = "--encoder linear_taper_gelu --decoder linear_taper_gelu"
EXCHANGE = {"fwd": "stage1 stage2", "bwd": "stage2 stage1"}
LOSSES = ("ensemble", "per_expert")
MIXERS = ("rmsnorm_attention", "self", "mean")
TAPERS = (4, 2, 1)
GATE_READS = ("stage1", "stage2", "stage3")
GATE_WIDTHS = (2, 8)

COMMON = (
  f"--trial-seeds 0 1 2 3 4 --tag study={STUDY} --tag pass={PASS}"
  f" --scheme per_dataset --experts {len(DOMAINS) - 1}"
)


def arms() -> list[str]:
  arms = []
  for target in DOMAINS:
    sources = " ".join(d for d in DOMAINS if d != target)
    for arch in ARCHS:
      for epochs in EXPERT_EPOCHS:
        # every expert on the target and on each source test set
        for test in DOMAINS:
          arms.append(
            f"--arm {target}-{arch}-e{epochs}-experts-on-{test}"
            f" --expert-dataset {sources} --joint-dataset {sources}"
            f" --test-dataset {test} --arch {arch} --expert-epochs {epochs}"
            f" --tag target={target} --tag arch={arch} --tag expert_epochs={epochs}"
          )
  return arms


def readout_arms() -> list[str]:
  arms = []
  for target in DOMAINS:
    sources = " ".join(d for d in DOMAINS if d != target)
    for arch in READOUT_ARCHS:
      for test in DOMAINS:
        arms.append(
          f"--arm {target}-{arch}-readout-on-{test}"
          f" --expert-dataset {sources} --joint-dataset {sources}"
          f" --test-dataset {test} --arch {arch}"
          f" --expert-epochs {FULL_EPOCHS} --epochs {EPOCHS}"
          f" --tag target={target} --tag arch={arch}"
        )
  return arms


def ensemble_arms() -> list[tuple[str, str]]:
  """Every arm with the module that runs it."""
  arms = []
  for size, name in SIZES.items():
    for domain in DOMAINS:
      target = domain.replace("pacs", name)
      sources = " ".join(d.replace("pacs", name) for d in DOMAINS if d != domain)
      prefix = f"{domain}-{size}"
      common = (
        f"--expert-dataset {sources} --expert-epochs {FULL_EPOCHS} --epochs {EPOCHS}"
        f" --tag target={domain} --tag size={size}"
      )
      experts = f"{common} --arch {ARCH} --tag arch={ARCH}"
      # the target's expert and joint images train nothing, so they are tested on too
      on_target = f"--test-dataset {target} --test-unused"

      # every expert on the target and on each source test set
      arms.append(
        (
          "testbed.run",
          f"--arm {prefix}-experts-on-{domain} {experts} --joint-dataset {sources} {on_target}",
        )
      )
      for test in sources.split():
        arms.append(
          (
            "testbed.run",
            f"--arm {prefix}-experts-on-{test} {experts} --joint-dataset {sources} --test-dataset {test}",
          )
        )

      # one model trained on the images the three experts were trained on
      pooled = {
        arch: f"{common} --arch {arch} --tag arch={arch} --scheme seed_only --experts 1"
        for arch in POOLED_ARCHS
      }
      for arch in POOLED_ARCHS:
        arms.append(
          (
            "testbed.run",
            f"--arm {prefix}-pooled-{arch} {pooled[arch]} --joint-dataset {sources} {on_target}",
          )
        )

      for samples in JOINT_SAMPLES:
        images = samples or "all"
        joint = f"--joint-dataset {sources} --tag images={images} {on_target}"
        if samples:
          joint += f" --joint-samples {samples}"
        # the same model, trained further on the images the channel is trained on
        for arch in POOLED_ARCHS:
          arms.append(
            (
              "studies.multiple_datasets.pooled",
              f"--arm {prefix}-{images}-pooled-{arch} {pooled[arch]} {joint}",
            )
          )
        for read in GATE_READS:
          for width in GATE_WIDTHS:
            arms.append(
              (
                "testbed.run",
                f"--arm {prefix}-{images}-moe-{read}-w{width} {experts} {joint}"
                f" --gate linear_taper_gelu --gate-read {read} --width {width}",
              )
            )
        for loss in LOSSES:
          for direction, exchange in EXCHANGE.items():
            for mixer in MIXERS:
              for taper in TAPERS:
                arms.append(
                  (
                    "testbed.run",
                    f"--arm {prefix}-{images}-{loss}-{direction}-{mixer}-r{taper}"
                    f" {experts} {joint} {CHANNEL} --exchange {exchange}"
                    f" --mixer {mixer} --loss {loss} --width {taper}"
                    f" --tag loss={loss} --tag dir={direction} --tag mixer={mixer}"
                    f" --tag taper={taper}",
                  )
                )
  return arms


if __name__ == "__main__":
  jobs = {
    "experts": [("testbed.run", arm) for arm in arms()],
    "readout": [("studies.pacs.readout", arm) for arm in readout_arms()],
    "ensemble": ensemble_arms(),
  }
  # one process per arm, so an arm that crashes can't take the rest with it
  failed = []
  for module, arm in jobs[sys.argv[1]]:
    command = [sys.executable, "-m", module, *COMMON.split(), *arm.split()]
    if subprocess.run([*command, *sys.argv[2:]]).returncode != 0:
      print(f"FAILED: {arm}", flush=True)
      failed.append(arm)
  sys.exit("\n".join(["failed arms:", *failed]) if failed else 0)
