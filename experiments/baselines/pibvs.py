"""Proportional image-based visual servoing (P-IBVS) on the policy's own 12-D observation.

Classical IBVS with a constant interaction matrix: a = clip(-K J^-1 (e - e*), -1, 1), where e = obs[6:9] is the
signed YOLO error (dx, dy, ddepth) the RL policies also see, J = de/da is measured once in Isaac Sim by probe.py
(one action step per axis, averaged over parallel envs) and e* is the taught reference feature (default 0: the
task's configured visual target). No detection (obs[3:6] all zero) holds still (a = 0).

The controller is stored like an SB3 checkpoint so evaluate.py's contract applies unchanged: model.zip holds an
SB3-style `data` entry (spaces, seed) plus `pibvs.json` (J, gains); vecnormalize.pkl is an identity VecNormalize
(norm_obs=False), so the controller reads raw observations.

    python experiments/baselines/pibvs.py make <pibvs.json> <run_dir> <template agent.yaml>
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import types
import zipfile

import numpy as np

OBS_DIM, ACT_DIM = 12, 3
DET, ERR = slice(3, 6), slice(6, 9)


class PIBVS:
    def __init__(self, jacobian, gains, reference_error=(0.0, 0.0, 0.0)):
        import gymnasium as gym
        self.jacobian = np.asarray(jacobian, dtype=np.float64).reshape(3, 3)
        self.gains = np.asarray(gains, dtype=np.float64).reshape(3)
        self.inv = np.linalg.inv(self.jacobian)
        self.reference = np.asarray(reference_error, dtype=np.float64).reshape(3)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (ACT_DIM,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.policy = types.SimpleNamespace(value_net=types.SimpleNamespace(out_features=0))  # no critic

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        obs = np.atleast_2d(np.asarray(obs, dtype=np.float64))
        action = -((obs[:, ERR] - self.reference) @ self.inv.T) * self.gains
        action[~np.any(obs[:, DET] != 0.0, axis=1)] = 0.0  # lost detection: hold
        return np.clip(np.nan_to_num(action), -1.0, 1.0).astype(np.float32), state

    @classmethod
    def load(cls, path):
        with zipfile.ZipFile(path) as archive:
            cfg = json.loads(archive.read("pibvs.json"))
        return cls(cfg["jacobian"], cfg["gains"], cfg.get("reference_error", (0.0, 0.0, 0.0)))


def make(config_path, run_dir, agent_template):
    """Write model.zip, vecnormalize.pkl and params/agent.yaml for one gain/J setting."""
    import gymnasium as gym
    import yaml
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    cfg = json.loads(Path(config_path).read_text())
    PIBVS(cfg["jacobian"], cfg["gains"], cfg.get("reference_error", (0.0, 0.0, 0.0)))  # validate (invertible J, 3 gains)
    run_dir = Path(run_dir)
    (run_dir / "params").mkdir(parents=True, exist_ok=False)
    data = {"observation_space": {"_shape": [OBS_DIM]}, "action_space": {"_shape": [ACT_DIM]},
            "seed": None, "num_timesteps": 0, "policy_kwargs": {}}
    with zipfile.ZipFile(run_dir / "model.zip", "w") as archive:
        archive.writestr("data", json.dumps(data))
        archive.writestr("pibvs.json", json.dumps(cfg, indent=2))

    class Spaces(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        action_space = gym.spaces.Box(-1.0, 1.0, (ACT_DIM,), np.float32)

    VecNormalize(DummyVecEnv([Spaces]), norm_obs=False, norm_reward=False).save(str(run_dir / "vecnormalize.pkl"))

    agent = yaml.safe_load(Path(agent_template).read_text())
    keep = ("ppo_head", "control_mode", "action_dim", "asymmetric_critic", "decomposed_advantage", "num_envs",
            "reward_error_source", "actor_depth_enabled", "actor_obs_dim", "critic_obs_dim", "privileged_obs_dim",
            "z_control_mode", "object_usd", "object_usd_scale", "object_cyl_height_m", "cylinder_floor_z_m",
            "yolo_model_path", "yolo_roi_enabled", "yolo_detection_filter_mode",
            "yolo_gripper_exclusion_mask_version")
    agent = {k: agent[k] for k in keep if k in agent}
    agent.update(algo="pibvs", family="classical", comparison_protocol="divc_ppo_baselines", pibvs=cfg)
    (run_dir / "params" / "agent.yaml").write_text(yaml.safe_dump(agent, sort_keys=False))
    print(f"[PIBVS] wrote {run_dir}")


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "make":
        raise SystemExit(__doc__)
    make(*sys.argv[2:])
