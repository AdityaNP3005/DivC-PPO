"""Unit tests for the comparison baselines (experiments/baselines). No Isaac or GPU required.

1. Import hygiene: train.py, eval.py and algos.py do not import torch or stable_baselines3 before AppLauncher.
2. A2C/TRPO/SAC/TD3 on a 12-D/3-D toy: PPO network and normalizer for on-policy, observation-only VecNormalize for
   off-policy; learn() moves parameters; save/load/predict(deterministic) is finite, in [-1, 1] and identical.
3. Off-policy time limits: the replay buffer marks timeouts and stores the raw terminal observation as next_obs.
4. agent.yaml snapshot, run tag and PPO-preset guard.
5. P-IBVS: zero error -> 0, lost detection -> 0, saturation, one step removes a fraction K of a linear error,
   and the stored checkpoint passes the validator's checkpoint identity and Cartesian checks.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import types

import gymnasium as gym
import numpy as np
import torch as th

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.baselines import algos, pibvs, train  # noqa: E402
from experiments.baselines import eval as baseline_eval  # noqa: E402

HORIZON = 10


class ToyReach(gym.Env):
    """12-D observation like the task; obs[0] = t / HORIZON exposes the terminal observation."""
    observation_space = gym.spaces.Box(-np.inf, np.inf, (12,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.err = self.np_random.uniform(-1, 1, 3).astype(np.float32)
        self.t = 0
        return self._obs(), {}

    def _obs(self):
        last = np.full(3, min(self.t, 1), np.float32)  # obs[9:12] = 0 only right after reset, like last_action
        return np.concatenate([[self.t / HORIZON], self.err, self.err ** 2, self.err[:2], last]).astype(np.float32)

    def step(self, action):
        self.err = self.err - 0.1 * np.clip(action, -1, 1)
        self.t += 1
        return self._obs(), float(-np.abs(self.err).sum()), False, self.t >= HORIZON, {}


class WideBox(ToyReach):
    action_space = gym.spaces.Box(-100.0, 100.0, (3,), np.float32)  # what Isaac's SB3 wrapper reports


def vec_env(n=4):
    from stable_baselines3.common.env_util import make_vec_env
    return make_vec_env(WideBox, n_envs=n, seed=0)


def check_import_hygiene():
    code = ("import sys; sys.path.insert(0, %r); import experiments.baselines.train, experiments.baselines.eval, "
            "experiments.baselines.algos; assert 'torch' not in sys.modules and "
            "'stable_baselines3' not in sys.modules, 'torch/SB3 imported before AppLauncher'") % str(ROOT)
    subprocess.run([sys.executable, "-c", code], check=True)


def params_vector(model):
    return th.cat([p.detach().flatten().clone() for p in model.policy.parameters()])


def check_algorithms():
    from stable_baselines3.common.vec_env import VecNormalize
    from training.reward_normalization import PpoRewardVecNormalize

    steps = {"a2c": 200, "trpo": 512, "sac": 400, "td3": 400}
    with tempfile.TemporaryDirectory() as tmp:
        for name in algos.ALGOS:
            for net in (("ppo",) if algos.ALGOS[name]["family"] == "on" else algos.NETS):
                env = algos.wrap_normalizer(name, vec_env(), 1 / 30, "legacy_rate")
                if algos.ALGOS[name]["family"] == "on":
                    assert isinstance(env, PpoRewardVecNormalize) and env.norm_reward
                    assert env.action_space.high[0] == 100.0  # on-policy keeps PPO's action space
                else:
                    assert type(env) is algos.fixed_scale_normalizer() and env.norm_obs and not env.norm_reward
                    assert env.action_space.low[0] == -1.0 and env.action_space.high[0] == 1.0
                    scale = 30 / algos.PPO_RETURN_STD  # dt = 1/30
                    assert np.allclose(env.normalize_reward(np.array([-1000.0, 10.0])), [-10.0, 10.0 * scale])
                model = algos.build_model(name, net, env, seed=0, log_dir=None, device="cpu")
                if name == "trpo":
                    model.n_steps, model.batch_size = 64, 64
                    model.rollout_buffer.buffer_size = 64
                if name in ("sac", "td3"):
                    model.learning_starts, model.gradient_steps, model.batch_size = 40, 2, 32
                if net == "ppo":
                    first = model.policy.actor if name in ("sac", "td3") else model.policy.mlp_extractor.policy_net
                    linears = [m for m in first.modules() if isinstance(m, th.nn.Linear)]
                    assert [m.out_features for m in linears][:2] == [128, 64], (name, linears)
                    assert any(isinstance(m, th.nn.Tanh) for m in first.modules()), name
                before = params_vector(model)
                model.learn(steps[name])
                assert not th.allclose(before, params_vector(model)), f"{name}: parameters did not move"
                obs = env.reset()
                act, _ = model.predict(obs, deterministic=True)
                path = f"{tmp}/{name}_{net}.zip"
                model.save(path)
                again, _ = algos.algo_class(name).load(path, env=env, device="cpu").predict(obs, deterministic=True)
                assert np.isfinite(act).all() and np.abs(act).max() <= 1.0 and np.allclose(act, again), name
                if name in ("sac", "td3"):
                    check_timeouts(model)
                    train.verify_timeouts(model.replay_buffer)
                    env.save(f"{tmp}/{name}_{net}.pkl")
                    loaded = VecNormalize.load(f"{tmp}/{name}_{net}.pkl", algos.unit_action_box(vec_env()))
                    assert type(loaded).__name__ == "FixedScaleVecNormalize" and np.isclose(loaded.reward_scale, scale)
                    batch = model.replay_buffer.sample(64, env=env)  # rewards are transformed at sampling time
                    assert batch.rewards.abs().max() <= algos.REWARD_CLIP
                snap = algos.snapshot(name, net)
                assert snap["algo"] == name and snap["net"] == net and snap["hyperparameters"]
                print(f"[OK] {name} net={net}: learn/save/load/predict, normalizer {type(env).__name__}")


def check_timeouts(model):
    buf = model.replay_buffer
    rows = buf.buffer_size if buf.full else buf.pos
    timeouts = buf.timeouts[:rows]
    assert timeouts.sum() > 0, "no time-limit transition stored"
    next_t = buf.next_observations[:rows][timeouts > 0][:, 0]
    assert np.allclose(next_t, 1.0), f"timeout next_obs is not the raw terminal observation: {next_t[:5]}"


def check_snapshot_and_guard():
    assert train.run_tag("sac", "sb3") == "sac-sb3net" and train.run_tag("a2c", "ppo") == "a2c"
    assert train.selected(["--algo", "td3", "--headless", "--net", "sb3"]) == ("td3", "sb3", ["--headless"])
    ok = types.SimpleNamespace(decomposed_advantage=False, asymmetric_critic=False, checkpoint=None,
                               scalar_reward_units="legacy_rate")
    train.require_ppo_preset(ok)
    for bad in ({"decomposed_advantage": True}, {"checkpoint": "x.zip"}, {"scalar_reward_units": "per_step"}):
        try:
            train.require_ppo_preset(types.SimpleNamespace(**{**vars(ok), **bad}))
        except SystemExit:
            continue
        raise AssertionError(f"preset guard accepted {bad}")
    try:
        algos.policy_kwargs("a2c", "sb3")
    except ValueError:
        pass
    else:
        raise AssertionError("on-policy baseline accepted a non-PPO network")


def check_pibvs():
    jac = np.array([[0.0, -0.02, 0.0], [-0.02, 0.0, 0.0], [0.0, 0.0, 0.05]])  # permuted, signed axes
    gains = np.array([0.5, 0.5, 0.25])
    ctrl = pibvs.PIBVS(jac, gains)
    obs = np.zeros((4, 12))
    obs[:, 3:6] = 0.5
    obs[1, 6:9] = [0.004, -0.002, 0.01]
    obs[2, 6:9] = [9.0, -9.0, 9.0]
    obs[3, 3:6], obs[3, 6:9] = 0.0, [-0.5, -0.625, -0.38]  # lost detection: error is -target
    act, _ = ctrl.predict(obs)
    assert np.allclose(act[0], 0) and np.allclose(act[3], 0), act
    assert np.abs(act[2]).max() == 1.0 and np.isfinite(act).all()
    after = obs[1, 6:9] + jac @ act[1]  # linear image response to one action step
    assert np.allclose(after, (1 - gains) * obs[1, 6:9]), (after, obs[1, 6:9])
    ref = np.array([0.0, 0.0014, 0.0])  # taught reference: holding still exactly at e = e*
    taught = pibvs.PIBVS(jac, gains, ref)
    at_ref = obs[1:2].copy()
    at_ref[0, 6:9] = ref
    assert np.allclose(taught.predict(at_ref)[0], 0)
    moved = obs[1, 6:9] + jac @ taught.predict(obs[1:2])[0][0]
    assert np.allclose(moved - ref, (1 - gains) * (obs[1, 6:9] - ref))

    import yaml
    from config.control import validate_cartesian_checkpoint
    from evaluation.provenance import checkpoint_identity
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    with tempfile.TemporaryDirectory() as tmp:
        cfg, template = Path(tmp, "pibvs.json"), Path(tmp, "agent.yaml")
        cfg.write_text(__import__("json").dumps({"jacobian": jac.tolist(), "gains": gains.tolist()}))
        template.write_text(yaml.safe_dump({"ppo_head": "single", "control_mode": "cartesian", "action_dim": 3,
                                            "decomposed_advantage": False, "n_steps": 256}))
        run = Path(tmp, "run")
        pibvs.make(cfg, run, template)
        assert np.allclose(pibvs.PIBVS.load(run / "model.zip").predict(obs)[0], act)
        validate_cartesian_checkpoint(str(run / "model.zip"), yaml.safe_load((run / "params/agent.yaml").read_text()))
        assert checkpoint_identity(run / "model.zip")["observation_shape"] == [12]
        assert baseline_eval.checkpoint_algo(run / "model.zip") == "pibvs"
        norm = VecNormalize.load(str(run / "vecnormalize.pkl"), DummyVecEnv([ToyReach]))
        assert not norm.norm_obs and not norm.norm_reward
        raw = norm.reset()
        assert np.allclose(raw, norm.get_original_obs())
        agent = yaml.safe_load((run / "params/agent.yaml").read_text())
        assert "n_steps" not in agent and agent["algo"] == "pibvs"
    print("[OK] P-IBVS controller and checkpoint contract")


def check_summarize():
    """Aggregator: mean ± sample SD (ddof=1) over seeds, per-seed rows, robustness rows."""
    import json
    from experiments.baselines.summarize import render
    with tempfile.TemporaryDirectory() as tmp:
        cell = {"success_rate": 0.5, "near_fail_rate": 0.1, "steps_to_stay20": {"mean": 30}, "control_dt_s": 1 / 30}
        for run, vals, cond in (("ppo", [1, 2, 3, 4, 5], "nominal"), ("a2c", [0.5] * 5, "nominal"),
                                ("a2c", [0.5], "noise_0.0015")):
            for seed, x in zip((42, 44, 46, 48, 50), vals):
                path = Path(tmp, f"eval/{run}_seed{seed}/{cond}")
                path.mkdir(parents=True)
                metrics = {"validation_complete": True, "inference_deterministic": {**cell, "norm_mm": {"mean": x}}}
                (path / "inference_metrics.json").write_text(json.dumps(metrics))
        text = render(tmp)
    assert f"| PPO | 5 | 3.000 ± {np.std([1, 2, 3, 4, 5], ddof=1):.3f} |" in text, text
    assert "| A2C | 5 | 0.500 ± 0.000 |" in text and "| Noise (px) | 0.96 | 0.500 / 50.0 |" in text, text
    print("[OK] summarize")


if __name__ == "__main__":
    check_import_hygiene()
    check_summarize()
    check_snapshot_and_guard()
    check_pibvs()
    check_algorithms()
    print("test_baselines OK")
