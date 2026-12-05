"""Train and evaluate every run behind the paper tables and figures.

Runs: PPO, DivC-PPO, and the three mechanism controls (per-axis-ratio, shared-ratio, scrambled),
each for seeds 42, 44, 46, 48, and 50 (25 trainings of 1,015,808 environment steps). All 25 runs
get the nominal evaluation (1,024 episodes); PPO and DivC-PPO also get the 16 deployment
perturbation conditions (>=100 episodes each), totaling 185 evaluations.

Finished steps are skipped, so the script can be stopped and restarted. Each step runs via
`$ISAACLAB_SH -p` (default: `isaaclab.sh` on PATH; on Docker lab servers use
`ISAACLAB_SH=./tools/docker_isaaclab.sh`).

    python3 tools/reproduce.py [--dry-run] [--smoke] [--only train|eval]
                               [--seeds 42 44 46 48 50] [--runs ...] [--results results]
Then:
    python3 tools/tables.py results && python3 tools/figures.py results
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.experiment import CONDITIONS, RUN_SPECS, SEEDS, condition_env, method_env  # noqa: E402
from rl_env.project_config import MODEL_DIR_NAME  # noqa: E402

PERTURBED = ("ppo", "divc-ppo")  # Table V and Fig. 5 cover the two main methods
SMOKE_PERTURBATIONS = ("noise_0.0005", "ood_r0.10", "scale_0.030")
SMOKE_TRAIN_ENV = {
    "NUM_ENVS": "2",
    "MAX_STEPS": "64",
    "PPO_N_STEPS": "8",
    "PPO_BATCH_SIZE": "16",
    "PPO_N_EPOCHS": "1",
    "CHECKPOINT_INTERVAL": "64",
}
SMOKE_EVAL_ENV = {"EVAL_NUM_ENVS": "2", "EVAL_MIN_EPISODES": "2"}
ISAACLAB = os.environ.get("ISAACLAB_SH", "isaaclab.sh")


def isaaclab(script: str, args: list[str], env: dict[str, str], dry: bool) -> None:
    command = [ISAACLAB, "-p", script, *args]
    print("$ " + " ".join(f"{k}={v}" for k, v in env.items()) + " " + shlex.join(command), flush=True)
    if not dry:
        subprocess.run(command, cwd=ROOT, check=True, env={**os.environ, **env})


def verify_per_axis_ratio(model_rel: str) -> None:
    """Confirm the TensorBoard log proves the per-axis ratio policy loss executed."""
    run_dir = (ROOT / model_rel).parent
    try:
        from experiments.per_axis_ratio.train import verify_run

        verify_run(run_dir)
    except ModuleNotFoundError:
        isaaclab(
            "experiments/per_axis_ratio/train.py",
            ["--verify-run", str(run_dir)],
            {"ISAAC_GPU_NEED_MIB": "0"},
            dry=False,
        )


def train(name: str, seed: int, runs: dict[str, str], *, dry: bool, smoke: bool, extra_method_kwargs: dict) -> None:
    key = f"{name}_seed{seed}"
    if key in runs:
        return
    method, control, script = RUN_SPECS[name]
    env = dict(method_env(method, control, **extra_method_kwargs), SEED=str(seed))
    if smoke:
        env.update(SMOKE_TRAIN_ENV)
    logs = ROOT / "logs/sb3" / MODEL_DIR_NAME
    before = set(logs.glob("*/model.zip")) if logs.exists() else set()
    isaaclab(script, ["--headless"], env, dry)
    if dry:
        return
    new = sorted(set(logs.glob("*/model.zip")) - before)
    if len(new) != 1:
        raise SystemExit(f"{key}: expected one new model.zip, found {len(new)}")
    rel = str(new[0].relative_to(ROOT))
    if name == "per-axis-ratio":
        verify_per_axis_ratio(rel)
    runs[key] = rel


def evaluate(
    name: str,
    seed: int,
    model: str,
    results: Path,
    *,
    dry: bool,
    smoke: bool,
    conditions: list[str] | None,
) -> None:
    if conditions is not None:
        cond_list = list(conditions)
    elif name in PERTURBED:
        cond_list = ("nominal", *SMOKE_PERTURBATIONS) if smoke else tuple(CONDITIONS)
    else:
        cond_list = ("nominal",)
    for condition in cond_list:
        out = results / "eval" / f"{name}_seed{seed}" / condition
        metrics = out / "inference_metrics.json"
        if metrics.is_file() and json.loads(metrics.read_text()).get("validation_complete"):
            continue
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"{out} holds an incomplete evaluation; move it away and rerun")
        env = condition_env(condition)
        if smoke:
            env.update(SMOKE_EVAL_ENV)
        isaaclab("evaluate.py", ["--checkpoint", model, "--seed", str(seed), "--out", str(out)], env, dry)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="tiny 64-step / 2-episode pipeline check (not a result)")
    parser.add_argument("--only", choices=("train", "eval"))
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--runs", nargs="+", choices=tuple(RUN_SPECS), default=list(RUN_SPECS))
    parser.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS), default=None)
    parser.add_argument("--asymmetric-critic", action="store_true", help="supplementary privileged critic variant")
    parser.add_argument("--reward-source", choices=("gt", "vision"), default="gt", help="supplementary reward source")
    parser.add_argument("--results", default="results")
    args = parser.parse_args(argv)

    seeds = args.seeds if args.seeds is not None else ([SEEDS[0]] if args.smoke else list(SEEDS))
    results = ROOT / args.results
    manifest = results / "runs.json"
    runs = json.loads(manifest.read_text()) if manifest.is_file() else {}
    extra = {"asymmetric_critic": args.asymmetric_critic, "reward_source": args.reward_source}

    for seed in seeds:
        for name in args.runs:
            if args.only != "eval":
                train(name, seed, runs, dry=args.dry_run, smoke=args.smoke, extra_method_kwargs=extra)
                if not args.dry_run:
                    results.mkdir(parents=True, exist_ok=True)
                    manifest.write_text(json.dumps(runs, indent=2) + "\n")
            key = f"{name}_seed{seed}"
            if args.only != "train":
                if key not in runs and not args.dry_run:
                    raise SystemExit(f"{key} has no trained model in {manifest}")
                evaluate(
                    name,
                    seed,
                    runs.get(key, f"<{key} model.zip>"),
                    results,
                    dry=args.dry_run,
                    smoke=args.smoke,
                    conditions=args.conditions,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
