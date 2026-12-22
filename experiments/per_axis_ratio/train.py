"""Training entrypoint for the scalar-advantage + per-axis-ratio control (Table IV).

Patches stable_baselines3.PPO.train, run_dir_name (adding `_peraxisratio`), and params/agent.yaml metadata
(`per_axis_ratio_control: true`) right after AppLauncher initializes Isaac Sim — keeping train_ur10e.py and core
modules untouched and avoiding loading torch/SB3 before Kit starts.

Usage:
    export $(python3 -m config.experiment method ppo --control per-axis-ratio)
    SEED=42 isaaclab.sh -p experiments/per_axis_ratio/train.py --headless
"""
from __future__ import annotations

from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def patch() -> None:
    """Install the per-axis ratio PPO.train patch, run dir tag, and agent.yaml marker."""
    from experiments.per_axis_ratio import axis_ratio
    from training import model_builder, run_artifacts

    axis_ratio.install()

    orig_name = run_artifacts.run_dir_name

    def tagged_run_dir_name(args_cli, timestamp: str) -> str:
        name = orig_name(args_cli, timestamp)
        tag = f"_{axis_ratio.TAG}"
        return name if tag in name else name.replace("_seed", f"{tag}_seed", 1)

    orig_snap = model_builder.build_agent_snapshot_cfg

    def tagged_snap(*args, **kwargs):
        snap = orig_snap(*args, **kwargs)
        snap["per_axis_ratio_control"] = True
        return snap

    run_artifacts.run_dir_name = tagged_run_dir_name
    model_builder.build_agent_snapshot_cfg = tagged_snap


def verify_run(run_dir: str | Path) -> None:
    """Confirm the TensorBoard log proves the per-axis ratio policy loss executed."""
    from evaluation.training_plots import load_run_scalars

    scalars = load_run_scalars(str(run_dir))
    marker = scalars.get("train/per_axis_ratio_control")
    if marker is None or len(marker[1]) == 0 or not all(v == 1.0 for v in marker[1]):
        raise SystemExit(f"{run_dir}: train/per_axis_ratio_control marker missing or not 1.0")
    missing = [f"train/clip_fraction_{a}" for a in "xyz" if f"train/clip_fraction_{a}" not in scalars]
    if missing:
        raise SystemExit(f"{run_dir}: missing per-axis clip fraction scalars: {missing}")
    print(f"[VERIFY] {run_dir}: per-axis-ratio marker OK ({len(marker[1])} update(s))", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--verify-run":
        verify_run(sys.argv[2])
        raise SystemExit(0)

    from isaaclab.app import AppLauncher

    _orig_init = AppLauncher.__init__

    def _launch_then_patch(self, *args, **kwargs):
        # Defer torch/SB3 imports until after Isaac Sim starts so venv and isaac-sim torch do not mix.
        _orig_init(self, *args, **kwargs)
        patch()

    AppLauncher.__init__ = _launch_then_patch
    sys.argv[0] = str(ROOT / "train_ur10e.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
