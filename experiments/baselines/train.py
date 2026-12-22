"""Training entrypoint for the comparison baselines (A2C, TRPO, SAC, TD3) on the PPO paper preset.

Runs train_ur10e.py unchanged and, right after AppLauncher starts Isaac Sim, swaps three functions: the run dir
name (tag `_<algo>`), the agent config (params/agent.yaml records the baseline instead of PPO), and model setup
(baseline model + its normalizer, fresh runs only). Environment, observation, reward (shared terms x3), callbacks,
checkpointing and the final model.zip / vecnormalize.pkl stay those of PPO.

Usage:
    export $(python3 -m config.experiment method ppo)
    SEED=42 isaaclab.sh -p experiments/baselines/train.py --algo sac [--net ppo|sb3] --headless
"""
from __future__ import annotations

import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.baselines.algos import ALGOS, NETS  # noqa: E402  (no torch/SB3 at import)

PROTOCOL = "divc_ppo_baselines"


def selected(argv: list[str]) -> tuple[str, str, list[str]]:
    """Take --algo/--net off argv; the rest goes to train_ur10e.py's own parser."""
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--algo", required=True, choices=tuple(ALGOS))
    parser.add_argument("--net", default="ppo", choices=NETS)
    args, rest = parser.parse_known_args(argv)
    return args.algo, args.net, rest


def run_tag(algo: str, net: str) -> str:
    return algo + ("-sb3net" if net == "sb3" else "")


def require_ppo_preset(args_cli) -> None:
    """The baselines differ from PPO only in the learner: reject any other preset."""
    wrong = {k: v for k, v in {"decomposed_advantage": args_cli.decomposed_advantage,
                               "asymmetric_critic": args_cli.asymmetric_critic,
                               "checkpoint": args_cli.checkpoint}.items() if v}
    if args_cli.scalar_reward_units != "legacy_rate":
        wrong["scalar_reward_units"] = args_cli.scalar_reward_units
    if wrong:
        raise SystemExit(f"Baselines need the fresh PPO preset (export $(python3 -m config.experiment method ppo)): {wrong}")


def patch(algo: str, net: str) -> None:
    import yaml
    from isaaclab.utils.io import dump_yaml

    from experiments.baselines import algos
    from training import model_builder, resume, run_artifacts

    orig_name = run_artifacts.run_dir_name
    run_artifacts.run_dir_name = lambda args_cli, ts: orig_name(args_cli, ts).replace(
        "_PPO_", f"_{run_tag(algo, net)}_", 1)

    orig_cfg = model_builder.build_training_config

    def training_config(env, env_cfg, args_cli, params_dir):
        require_ppo_preset(args_cli)
        cfg = orig_cfg(env, env_cfg, args_cli, params_dir)  # PPO banner + agent.yaml, rewritten below
        path = os.path.join(params_dir, "agent.yaml")
        with open(path, encoding="utf-8") as f:
            snap = yaml.safe_load(f)
        for key in cfg["agent_cfg"]:  # PPO learner settings do not apply to the baseline
            snap.pop(key, None)
        snap.update(seed=int(args_cli.seed), **algos.snapshot(algo, net))
        dump_yaml(path, snap)
        print(f"[BASELINE] {run_tag(algo, net)}: {snap['hyperparameters']}", flush=True)
        return cfg

    def setup_model(env, *, args_cli, log_dir, **_):
        env = algos.wrap_normalizer(algo, env, env.unwrapped.step_dt, args_cli.scalar_reward_units)
        model = algos.build_model(algo, net, env, seed=args_cli.seed, log_dir=log_dir)
        if not hasattr(model.policy, "value_net"):
            import types
            # write_training_result records the V-head width; SAC/TD3 have Q critics only.
            model.policy.value_net = types.SimpleNamespace(out_features=0)
        print(f"[BASELINE] {type(model).__name__} | normalizer={type(env).__name__} | "
              f"policy={type(model.policy).__name__}", flush=True)
        return model, env

    orig_result = run_artifacts.write_training_result

    def write_result(log_dir, model, args_cli):
        if hasattr(model, "replay_buffer"):
            verify_timeouts(model.replay_buffer)
        return orig_result(log_dir, model, args_cli)

    model_builder.build_training_config = training_config
    resume.setup_model = setup_model
    run_artifacts.write_training_result = write_result


def verify_timeouts(buf) -> None:
    """Time-limit transitions must bootstrap from the pre-reset observation.

    A post-reset observation has last_action (obs[9:12]) = 0; the terminal observation keeps the last action.
    """
    import numpy as np
    rows = buf.buffer_size if buf.full else buf.pos
    mask = buf.timeouts[:rows] > 0
    if not mask.any():
        raise SystemExit("[VERIFY] replay_buffer.timeouts == 0: time-limit bootstrapping is not active")
    terminal = np.any(buf.next_observations[:rows][mask][:, 9:12] != 0, axis=1).mean()
    print(f"[VERIFY] replay_buffer.timeouts > 0: {int(mask.sum())} timeout transitions, "
          f"{100 * terminal:.1f} % with a terminal (nonzero last-action) next_obs", flush=True)
    if terminal < 0.95:
        raise SystemExit("[VERIFY] timeout next_obs look like post-reset observations")


if __name__ == "__main__":
    algo, net, rest = selected(sys.argv[1:])
    os.environ["ABLATION_PROTOCOL"] = PROTOCOL  # agent.yaml/result must not claim the matched PPO arm
    os.environ.pop("ABLATION10_ARM", None)

    from isaaclab.app import AppLauncher

    _orig_init = AppLauncher.__init__

    def _launch_then_patch(self, *args, **kwargs):
        # Defer torch/SB3 imports until after Isaac Sim starts so venv and isaac-sim torch do not mix.
        _orig_init(self, *args, **kwargs)
        patch(algo, net)

    AppLauncher.__init__ = _launch_then_patch
    sys.argv = [str(ROOT / "train_ur10e.py"), *rest]
    runpy.run_path(sys.argv[0], run_name="__main__")
