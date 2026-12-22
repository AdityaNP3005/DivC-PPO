"""Deterministic validation of a comparison baseline with the paper validator (evaluate.py, unchanged metrics).

Only the policy loader differs: params/agent.yaml `algo` selects A2C, TRPO, SAC, TD3 or P-IBVS, and the
checkpoint's own VecNormalize is loaded frozen exactly as for PPO. evaluation/inference_run.py computes every
metric. Use the same condition presets and --seed/--out as evaluate.py:

    export $(python3 -m config.experiment condition nominal)
    isaaclab.sh -p experiments/baselines/eval.py --checkpoint <run>/model.zip --seed 42 --out <empty dir>
"""
from __future__ import annotations

import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ALGOS = ("ppo", "a2c", "trpo", "sac", "td3", "pibvs")  # ppo: golden parity check against evaluate.py


def checkpoint_algo(checkpoint) -> str:
    import yaml
    agent = yaml.safe_load((Path(checkpoint).parent / "params" / "agent.yaml").read_text())
    agent = agent or {}
    algo = agent.get("algo") or ("ppo" if agent.get("decomposed_advantage") is False else None)
    if algo not in ALGOS:
        raise SystemExit(f"{checkpoint}: params/agent.yaml algo={algo!r} is not a baseline {ALGOS}")
    return algo


def load_policy(base_env, checkpoint, normalizer, *, seed, device, simulation_app):
    """Same frozen-normalizer contract as evaluation.inference_bootstrap.load_inference_policy, any baseline."""
    import types
    from stable_baselines3.common.vec_env import VecNormalize
    from rl_env.env.episode_env import Sb3VecEnvWrapper

    from experiments.baselines.algos import ALGOS, unit_action_box

    algo = checkpoint_algo(checkpoint)
    if not normalizer or not os.path.exists(normalizer):
        raise SystemExit(f"[ERROR] VecNormalize not found: {normalizer}")
    venv = Sb3VecEnvWrapper(base_env)
    if ALGOS.get(algo, {}).get("family") == "off":
        venv = unit_action_box(venv)  # same [-1, 1] action space as in training
    env = VecNormalize.load(normalizer, venv)
    env.training = False  # never update obs_rms during evaluation
    env.norm_reward = False
    if algo == "pibvs":
        from experiments.baselines.pibvs import PIBVS
        if env.norm_obs:
            raise SystemExit("[ERROR] P-IBVS reads raw observations; its VecNormalize must have norm_obs=False")
        model = PIBVS.load(checkpoint)
    else:
        from experiments.baselines.algos import algo_class
        model = algo_class(algo).load(checkpoint, env=env, device=device)
        if not hasattr(model.policy, "value_net"):
            model.policy.value_net = types.SimpleNamespace(out_features=0)  # Q-critic only (SAC/TD3)
    base_env.unwrapped.seed(seed)  # load restores the training seed; evaluate on the requested one
    if env.observation_space.shape != model.observation_space.shape:
        raise SystemExit(f"[ERROR] Observation space mismatch: env={env.observation_space.shape} "
                         f"model={model.observation_space.shape}")
    print(f"[BASELINE] eval {algo}: {type(model).__name__}, normalizer {type(env).__name__} "
          f"(norm_obs={env.norm_obs})", flush=True)
    return env, model


if __name__ == "__main__":
    # A matched paper method would be enforced on the PPO checkpoint contract; baselines carry their own protocol.
    for key in ("ABLATION_PROTOCOL", "ABLATION10_ARM"):
        os.environ.pop(key, None)
    sys.argv[0] = str(ROOT / "evaluate.py")  # checkpoint/object bootstrap keys on the evaluate.py name
    from evaluation import inference_bootstrap
    inference_bootstrap.load_inference_policy = load_policy
    runpy.run_path(sys.argv[0], run_name="__main__")
