"""Comparison baselines on the PPO environment: A2C, TRPO, SAC, TD3 (Stable-Baselines3 / sb3-contrib).

Every baseline sees the PPO paper preset unchanged: 12-D observation, 3-D Cartesian action, shared reward terms
x3, 128 envs, 1,015,808 steps. On-policy baselines share PPO's reward normalizer (`PpoRewardVecNormalize`,
legacy_rate) and network. Off-policy baselines get the same reward transform as PPO with a constant scale,
clip(r / (dt * PPO_RETURN_STD), -10, 10), applied when replay batches are sampled, so the buffer keeps one stationary
reward scale; the raw per-step reward (about -1e3 at the joint clamp) made the SAC critic diverge in the pilot.
Torch/SB3 are imported only inside the functions (after AppLauncher).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

# Shared with PPO (config/training.py PPO_DEFAULTS and the 128-env auto-scaling).
GAMMA, GAE_LAMBDA, ENT_COEF, VF_COEF, MAX_GRAD_NORM = 0.99, 0.95, 0.005, 0.5, 1.0
PPO_ARCH = {"pi": [128, 64], "vf": [128, 64]}

# Off-policy common settings (sized for 128 parallel envs).
OFF_POLICY = {"buffer_size": 500_000, "learning_starts": 12_800, "batch_size": 256, "train_freq": 1,
              "gradient_steps": 16, "learning_rate": 3e-4, "tau": 0.005, "gamma": GAMMA}

ALGOS = {
    "a2c": {"family": "on", "kwargs": {"n_steps": 5, "learning_rate": 7e-4, "gamma": GAMMA,
                                       "gae_lambda": GAE_LAMBDA, "ent_coef": ENT_COEF, "vf_coef": VF_COEF,
                                       "max_grad_norm": MAX_GRAD_NORM}},
    "trpo": {"family": "on", "kwargs": {"n_steps": 256, "batch_size": 2048, "learning_rate": 2e-4,
                                        "gamma": GAMMA, "gae_lambda": GAE_LAMBDA, "n_critic_updates": 10,
                                        "cg_max_steps": 15, "line_search_max_iter": 10, "target_kl": 0.01}},
    "sac": {"family": "off", "kwargs": {**OFF_POLICY, "ent_coef": "auto"}},
    "td3": {"family": "off", "kwargs": {**OFF_POLICY, "policy_delay": 2, "target_policy_noise": 0.2,
                                        "target_noise_clip": 0.5}},
}
TD3_NOISE_SIGMA = 0.1
# Return std of PPO's own normalizer at the end of training (results/models/ppo_seed{42..50}/vecnormalize.pkl:
# 186.6, 182.1, 181.0, 183.5, 186.1); PPO divides the rate reward r / dt by this running value.
PPO_RETURN_STD = 184.0
REWARD_CLIP = 10.0
NETS = ("ppo", "sb3")  # ppo: [128, 64] tanh as PPO; sb3: the algorithm's SB3 default network


def algo_class(name: str):
    if name == "trpo":
        try:
            import sb3_contrib  # noqa: F401
        except ImportError:  # sb3-contrib unpacked next to the project instead of the shared Isaac venv
            sys.path.insert(0, str(ROOT / "local" / "pydeps"))
        from sb3_contrib import TRPO
        return TRPO
    import stable_baselines3 as sb3
    return {"ppo": sb3.PPO, "a2c": sb3.A2C, "sac": sb3.SAC, "td3": sb3.TD3}[name]


def policy_kwargs(name: str, net: str) -> dict:
    import torch.nn as nn
    if net not in NETS:
        raise ValueError(f"net must be one of {NETS}, got {net!r}")
    if ALGOS[name]["family"] == "on":
        if net != "ppo":
            raise ValueError("On-policy baselines use the PPO network only")
        return {"net_arch": PPO_ARCH, "activation_fn": nn.Tanh, "log_std_init": -1.0}
    if net == "ppo":
        return {"net_arch": {"pi": [128, 64], "qf": [128, 64]}, "activation_fn": nn.Tanh}
    return {}  # SB3 default: [256, 256] ReLU


@lru_cache(maxsize=None)  # one class object, so pickle finds the same class by name
def fixed_scale_normalizer():
    """VecNormalize whose reward transform is PPO's with a constant scale (defined lazily: SB3 after AppLauncher)."""
    import numpy as np
    from stable_baselines3.common.vec_env import VecNormalize

    class FixedScaleVecNormalize(VecNormalize):
        def __init__(self, venv, *, step_dt, **kwargs):
            super().__init__(venv, norm_reward=False, **kwargs)
            self.reward_scale = 1.0 / (float(step_dt) * PPO_RETURN_STD)

        def normalize_reward(self, reward):
            return np.clip(reward * self.reward_scale, -REWARD_CLIP, REWARD_CLIP).astype(np.float32)

    FixedScaleVecNormalize.__module__ = __name__  # picklable as experiments.baselines.algos.FixedScaleVecNormalize
    FixedScaleVecNormalize.__qualname__ = "FixedScaleVecNormalize"
    return FixedScaleVecNormalize


def __getattr__(attr):  # unpickling vecnormalize.pkl resolves the class by name
    if attr == "FixedScaleVecNormalize":
        return fixed_scale_normalizer()
    raise AttributeError(attr)


def unit_action_box(venv):
    """Off-policy actors squash into the action-space bounds; Isaac's SB3 wrapper reports Box(-100, 100) for the
    unbounded task action, so SAC/TD3 would act at +-100. The Cartesian action term clamps to [-1, 1]
    (rl_env/control/cartesian_ik.py), so [-1, 1] is the action range that reaches the robot."""
    import gymnasium as gym
    import numpy as np
    venv.action_space = gym.spaces.Box(-1.0, 1.0, venv.action_space.shape, np.float32)
    return venv


def wrap_normalizer(name: str, env, step_dt: float, units: str):
    """On-policy: PPO's normalizer. Off-policy: [-1, 1] actions, observations normalized, constant reward scale."""
    if ALGOS[name]["family"] == "on":
        from training.reward_normalization import PpoRewardVecNormalize
        return PpoRewardVecNormalize(env, reward_units=units, step_dt=step_dt, norm_obs=True, norm_reward=True,
                                     clip_obs=10.0, gamma=GAMMA)
    return fixed_scale_normalizer()(unit_action_box(env), step_dt=step_dt, norm_obs=True, clip_obs=10.0, gamma=GAMMA)


def build_model(name: str, net: str, env, *, seed: int, log_dir: str | None, device: str = "cuda"):
    import numpy as np
    kwargs = dict(ALGOS[name]["kwargs"])
    if name in ("sac", "td3"):
        kwargs["replay_buffer_kwargs"] = {"handle_timeout_termination": True}
    if name == "td3":
        from stable_baselines3.common.noise import NormalActionNoise
        dim = env.action_space.shape[0]
        kwargs["action_noise"] = NormalActionNoise(np.zeros(dim), TD3_NOISE_SIGMA * np.ones(dim))
    model = algo_class(name)("MlpPolicy", env, policy_kwargs=policy_kwargs(name, net), seed=seed, verbose=1,
                             device=device, tensorboard_log=log_dir, **kwargs)
    if ALGOS[name]["family"] == "on":
        model.scalar_reward_units = env.scalar_reward_units
        model.reward_stats_units = "per_step"
    return model


def snapshot(name: str, net: str) -> dict:
    """Plain-YAML hyperparameters recorded in params/agent.yaml."""
    kw = {k: v for k, v in ALGOS[name]["kwargs"].items()}
    if name == "td3":
        kw["action_noise_sigma"] = TD3_NOISE_SIGMA
    if name in ("sac", "td3"):
        kw["handle_timeout_termination"] = True
    arch = {"ppo": "[128, 64] tanh", "sb3": "SB3 default"}[net]
    return {"algo": name, "net": net, "net_arch": arch, "family": ALGOS[name]["family"],
            "normalizer": "PpoRewardVecNormalize" if ALGOS[name]["family"] == "on" else
            f"FixedScaleVecNormalize(obs; reward clip(r/(dt*{PPO_RETURN_STD}), +-{REWARD_CLIP}))",
            "hyperparameters": kw}
