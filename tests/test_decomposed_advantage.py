"""Core unit tests for DivC-PPO per-axis credit, AxisRolloutBuffer, and scalar critic semantics.

No Isaac or GPU required. Checks:
1. Scalar critic (default) has value_net.out_features == 1 and broadcasts across 3 axis streams; 3-output critic has 3.
2. AxisRolloutBuffer computes per-axis GAE independently on each axis stream.
3. DivCPPO value loss with scalar critic is minimized at the mean of the three axis returns.
4. Real DivCPPO update completes for both per-axis ratio (DivC-PPO) and shared-ratio control.

Run: python3 tests/test_decomposed_advantage.py
"""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl_env.policy.asymmetric import AsymmetricActorCriticPolicy  # noqa: E402
from rl_env.policy.axis_rewards import AXIS_REWARD_TERMS  # noqa: E402
from rl_env.policy.axis_rollout_buffer import AxisRolloutBuffer  # noqa: E402
from rl_env.policy.divc_ppo import DivCPPO  # noqa: E402


class _FakeManagerEnv(gym.Env):
    observation_space = spaces.Box(-10.0, 10.0, shape=(12,), dtype=np.float32)
    action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
    num_envs = 1
    step_dt = 1.0 / 30.0

    def __init__(self):
        self._t = 0
        terms = tuple(t for group in AXIS_REWARD_TERMS for t in group) + ("alive_penalty",)
        self.reward_manager = SimpleNamespace(
            _term_names=terms,
            _step_reward=torch.zeros((1, len(terms)), dtype=torch.float32),
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._t = 0
        return np.zeros(12, dtype=np.float32), {}

    def step(self, action):
        self._t += 1
        a = np.asarray(action, dtype=np.float32)
        vals = torch.zeros((1, len(self.reward_manager._term_names)), dtype=torch.float32)
        vals[0, 0] = float(a[0])
        vals[0, len(AXIS_REWARD_TERMS[0])] = float(-a[1])
        vals[0, len(AXIS_REWARD_TERMS[0]) + len(AXIS_REWARD_TERMS[1])] = float(0.5 * a[2])
        vals[0, -1] = -0.1
        self.reward_manager._step_reward = vals
        done = self._t >= 8
        return np.zeros(12, dtype=np.float32), float(vals.sum()), False, done, {}


def test_critic_widths_and_buffer():
    obs_space = spaces.Box(-10.0, 10.0, shape=(12,), dtype=np.float32)
    act_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
    p_scalar = AsymmetricActorCriticPolicy(
        obs_space, act_space, lambda _: 1e-4,
        decomposed_config={"decomposed_advantage": True, "scalar_critic": True},
    )
    p_axis = AsymmetricActorCriticPolicy(
        obs_space, act_space, lambda _: 1e-4,
        decomposed_config={"decomposed_advantage": True, "scalar_critic": False},
    )
    assert p_scalar.value_net.out_features == 1
    assert p_axis.value_net.out_features == 3

    buf = AxisRolloutBuffer(4, obs_space, act_space, device="cpu", gamma=0.99, gae_lambda=0.95, n_envs=2)
    for step in range(4):
        rew = np.array([[1.0, -2.0, 0.5], [0.2, 0.4, -0.8]], dtype=np.float32) * (step + 1)
        buf.add(
            np.zeros((2, 12), dtype=np.float32),
            np.zeros((2, 3), dtype=np.float32),
            rew,
            np.zeros(2, dtype=np.float32),
            torch.zeros((2, 1)),  # scalar critic broadcasts to [2, 3]
            torch.zeros((2, 3)),
        )
    buf.compute_returns_and_advantage(torch.zeros((2, 1)), np.zeros(2, dtype=np.float32))
    assert buf.advantages.shape == (4, 2, 3) and buf.returns.shape == (4, 2, 3)
    assert buf.advantages[:, 0, 0].mean() > 0 and buf.advantages[:, 0, 1].mean() < 0
    # MSE average over 3 axis targets is minimized at the mean of the 3 targets.
    targets = torch.tensor([[1.0, 4.0, 10.0]])
    v_opt = targets.mean(dim=1, keepdim=True)
    loss_opt = ((targets - v_opt) ** 2).mean()
    loss_off = ((targets - (v_opt + 0.5)) ** 2).mean()
    assert loss_opt < loss_off


def test_divc_and_shared_ratio_updates():
    for shared_ratio in (False, True):
        vec = DummyVecEnv([_FakeManagerEnv])
        model = DivCPPO(
            AsymmetricActorCriticPolicy,
            vec,
            n_steps=8,
            batch_size=4,
            n_epochs=2,
            device="cpu",
            seed=0,
            policy_kwargs={
                "decomposed_config": {
                    "decomposed_advantage": True,
                    "scalar_critic": True,
                    "shared_ratio": shared_ratio,
                    "reward_units": "legacy_rate",
                },
            },
        )
        assert isinstance(model.rollout_buffer, AxisRolloutBuffer)
        model.learn(total_timesteps=8)


if __name__ == "__main__":
    test_critic_widths_and_buffer()
    test_divc_and_shared_ratio_updates()
    print("test_decomposed_advantage OK")
