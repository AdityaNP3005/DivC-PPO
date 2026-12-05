"""Unit tests for the scalar-advantage + per-axis-ratio mechanism control (Table IV) and paper presets.

No Isaac or GPU required. Checks:
1. Gradient at theta_old equals stock PPO (max |diff| < 1e-5).
2. Clipped x ratio stops only x's gradient under per-axis clipping, while joint clipping stops all three axes.
3. End-to-end SB3 PPO.learn() with axis_ratio.install() logs train/per_axis_ratio_control == 1.0 and finite
   train/clip_fraction_{x,y,z} with clipping exercised, and moves parameters.
4. Import hygiene: importing experiments.per_axis_ratio.train does not import torch or stable_baselines3 before
   AppLauncher.
5. Paper presets (config/experiment.py) and tools/reproduce.py --dry-run schedule exactly 25 trainings (5 runs x 5
   seeds: 42, 44, 46, 48, 50) and 185 evaluations, routing only per-axis-ratio training to
   experiments/per_axis_ratio/train.py.
"""
from __future__ import annotations

import io
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
import sys

import gymnasium as gym
import numpy as np
import torch as th

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import experiment  # noqa: E402
from experiments.per_axis_ratio import axis_ratio  # noqa: E402
from tools import reproduce  # noqa: E402


class ToyReach(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (12,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.err = self.np_random.uniform(-1, 1, 3).astype(np.float32)
        self.t = 0
        return self._obs(), {}

    def _obs(self):
        return np.concatenate([self.err, self.err ** 2, np.sign(self.err), np.zeros(3)]).astype(np.float32)

    def step(self, action):
        self.err = self.err - 0.1 * np.clip(action, -1, 1)
        self.t += 1
        return self._obs(), float(-np.abs(self.err).sum()), False, self.t >= 32, {}


def check_gradients():
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    th.manual_seed(0)
    model = PPO(
        "MlpPolicy",
        make_vec_env(ToyReach, n_envs=4, seed=0),
        n_steps=32,
        batch_size=64,
        seed=0,
        device="cpu",
        policy_kwargs=dict(net_arch=dict(pi=[128, 64], vf=[128, 64]), log_std_init=-1.0),
    )
    obs = th.randn(64, 12)
    with th.no_grad():
        actions = model.policy.get_distribution(obs).get_actions()
        old_axes = model.policy.get_distribution(obs).distribution.log_prob(actions)
    adv = th.randn(64)
    params = [p for p in model.policy.parameters() if p.requires_grad]

    def grads(loss):
        model.policy.zero_grad()
        loss.backward()
        return [(p.grad.clone() if p.grad is not None else th.zeros_like(p)) for p in params]

    axes = model.policy.get_distribution(obs).distribution.log_prob(actions)
    g_axis = grads(axis_ratio.axis_surrogate(adv, th.exp(axes - old_axes), 0.2))
    joint = model.policy.get_distribution(obs).log_prob(actions)
    ratio = th.exp(joint - old_axes.sum(1))
    g_joint = grads(-th.min(adv * ratio, adv * th.clamp(ratio, 0.8, 1.2)).mean())
    gap = max((a - b).abs().max().item() for a, b in zip(g_axis, g_joint))
    assert gap < 1e-5, f"gradient at theta_old differs from stock PPO: {gap:.2e}"

    r = th.tensor([[1.5, 1.05, 0.97]] * 8, requires_grad=True)
    axis_ratio.axis_surrogate(th.ones(8), r, 0.2).backward()
    assert r.grad[:, 0].abs().max() == 0 and (r.grad[:, 1:].abs() > 0).all(), r.grad[0]
    rj = r.detach().prod(1).requires_grad_(True)
    (-th.min(rj, th.clamp(rj, 0.8, 1.2)).mean()).backward()
    assert rj.grad.abs().max() == 0
    print(f"[OK] gradients & clipping (max |diff| at theta_old = {gap:.1e})")


def check_learn():
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.logger import configure

    original = PPO.train
    axis_ratio.install()
    try:
        model = PPO(
            "MlpPolicy",
            make_vec_env(ToyReach, n_envs=8, seed=1),
            n_steps=64,
            batch_size=128,
            n_epochs=10,
            learning_rate=3e-3,
            seed=1,
            device="cpu",
            ent_coef=0.005,
            max_grad_norm=1.0,
            policy_kwargs=dict(net_arch=dict(pi=[128, 64], vf=[128, 64]), log_std_init=-1.0),
        )
        logged = {}
        logger = configure(None, ["csv"])
        record = logger.record
        logger.record = lambda k, v, exclude=None: (logged.setdefault(k, []).append(v), record(k, v, exclude))
        model.set_logger(logger)
        before = [p.detach().clone() for p in model.policy.parameters()]
        model.learn(total_timesteps=3 * 8 * 64)
        moved = sum((a - b).abs().sum().item() for a, b in zip(before, model.policy.parameters()))
    finally:
        PPO.train = original
    assert logged.get(axis_ratio.MARKER_KEY) == [1.0, 1.0, 1.0], logged.get(axis_ratio.MARKER_KEY)
    for a in "xyz":
        values = logged[f"train/clip_fraction_{a}"]
        assert len(values) == 3 and all(np.isfinite(values)), values
    assert max(max(logged[f"train/clip_fraction_{a}"]) for a in "xyz") > 0
    assert all(np.isfinite(logged["train/loss"])) and moved > 0
    print(f"[OK] learn() 3 updates, marker logged, clip exercised, moved={moved:.3f}")


def check_import_hygiene():
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
        "import experiments.per_axis_ratio.train; "
        "assert 'torch' not in sys.modules and 'stable_baselines3' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    print("[OK] import hygiene (no torch/SB3 before AppLauncher)")


def check_presets_and_reproduce():
    assert experiment.SEEDS == (42, 44, 46, 48, 50)
    assert set(experiment.RUN_SPECS) == {"ppo", "per-axis-ratio", "shared-ratio", "divc-ppo", "scrambled"}
    # Supplementary variants
    e_asym = experiment.method_env("divc-ppo", asymmetric_critic=True)
    assert e_asym["ASYMMETRIC_CRITIC"] == "1" and e_asym["ABLATION10_ARM"] == "7"
    e_vis = experiment.method_env("ppo", reward_source="vision")
    assert e_vis["REWARD_ERROR_SOURCE"] == "vision" and e_vis["ABLATION10_ARM"] == "1"

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = reproduce.main(["--dry-run", "--results", "/tmp/divc_ppo_dry_run_empty"])
    assert rc == 0
    lines = [line for line in buf.getvalue().splitlines() if line.startswith("$ ")]
    train_lines = [line for line in lines if "train_ur10e.py" in line or "experiments/per_axis_ratio/train.py" in line]
    par_lines = [line for line in lines if "experiments/per_axis_ratio/train.py" in line]
    eval_lines = [line for line in lines if " evaluate.py " in line]
    assert len(train_lines) == 25, len(train_lines)
    assert len(par_lines) == 5, len(par_lines)
    assert len(eval_lines) == 185, len(eval_lines)
    assert len(lines) == 210, len(lines)

    # Smoke dry-run: 1 seed x 5 runs = 5 trains; 3 single-nominal + 2 x 4 = 11 evals
    buf_s = io.StringIO()
    with redirect_stdout(buf_s):
        rc = reproduce.main(["--dry-run", "--smoke", "--results", "/tmp/divc_ppo_dry_run_empty"])
    assert rc == 0
    slines = [line for line in buf_s.getvalue().splitlines() if line.startswith("$ ")]
    strain = [line for line in slines if "train_ur10e.py" in line or "experiments/per_axis_ratio/train.py" in line]
    seval = [line for line in slines if " evaluate.py " in line]
    assert len(strain) == 5 and len(seval) == 11, (len(strain), len(seval))
    print("[OK] presets & reproduce dry-run (25 train + 185 eval; smoke 5 train + 11 eval)")


if __name__ == "__main__":
    check_gradients()
    check_learn()
    check_import_hygiene()
    check_presets_and_reproduce()
    print("test_per_axis_ratio OK")
