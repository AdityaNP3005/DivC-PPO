"""Host-side checks for shared YOLO bbox-center observation noise/jitter."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_obs_functions():
    isaaclab = types.ModuleType("isaaclab")
    assets = types.ModuleType("isaaclab.assets")
    managers = types.ModuleType("isaaclab.managers")
    utils = types.ModuleType("isaaclab.utils")
    math_mod = types.ModuleType("isaaclab.utils.math")
    assets.RigidObject = object
    managers.SceneEntityCfg = object
    math_mod.matrix_from_quat = lambda quat: quat

    rl_env = types.ModuleType("rl_env")
    rl_env.__path__ = [str(ROOT / "rl_env")]
    perception = types.ModuleType("rl_env.perception")
    perception.__path__ = [str(ROOT / "rl_env" / "perception")]
    yolo_cache = types.ModuleType("rl_env.perception.yolo_cache")
    yolo_cache._get_yolo_detection_cache = lambda env, sensor_cfg: env.cache

    stubs = {
        "isaaclab": isaaclab,
        "isaaclab.assets": assets,
        "isaaclab.managers": managers,
        "isaaclab.utils": utils,
        "isaaclab.utils.math": math_mod,
        "rl_env": rl_env,
        "rl_env.perception": perception,
        "rl_env.perception.yolo_cache": yolo_cache,
    }
    previous = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location(
            "obs_functions_jitter_test_target",
            ROOT / "rl_env" / "perception" / "obs_functions.py",
        )
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module
    finally:
        for name, old_module in previous.items():
            if old_module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old_module


def _check_config_knob() -> None:
    env = os.environ.copy()
    env.pop("YOLO_TRAIN_BBOX_CENTER_JITTER_STD", None)
    code = "from config import YOLO_TRAIN_BBOX_CENTER_JITTER_STD as v; print(v)"
    assert subprocess.check_output([sys.executable, "-c", code], cwd=ROOT, env=env, text=True).strip() == "0.0"
    env["YOLO_TRAIN_BBOX_CENTER_JITTER_STD"] = "0.02"
    assert subprocess.check_output([sys.executable, "-c", code], cwd=ROOT, env=env, text=True).strip() == "0.02"
    env["YOLO_TRAIN_BBOX_CENTER_JITTER_STD"] = "-1"
    assert subprocess.check_output([sys.executable, "-c", code], cwd=ROOT, env=env, text=True).strip() == "0.0"


def _check_shared_jitter(module) -> None:
    clean = torch.tensor([[0.50, 0.50], [0.0, 0.0], [0.99, 0.01]])
    has_det = torch.tensor([1.0, 0.0, 1.0])
    cache = {"center_norm": clean.clone(), "has_det": has_det, "step": 10}

    orig = module._bbox_jitter_std
    try:
        module._bbox_jitter_std = lambda: (0.0, "off")
        assert module._observed_centers(cache) is cache["center_norm"]

        module._bbox_jitter_std = lambda: (0.05, "noise eval")
        module._JITTER_ANNOUNCED = True
        torch.manual_seed(11)
        center_obs = module._observed_centers(cache)
        # Missing detection (row 1) stays at (0, 0); detected rows are perturbed and clamped to [0, 1].
        assert torch.equal(center_obs[1], clean[1])
        assert not torch.equal(center_obs[0], clean[0])
        assert bool(((center_obs >= 0.0) & (center_obs <= 1.0)).all())
        # Same step returns the exact same shared noise sample for obs and error_obs.
        assert module._observed_centers(cache) is center_obs
        env = types.SimpleNamespace(device="cpu", cache=cache)
        raw_obs = module.yolo_detection_obs(env, object())
        err_obs = module.yolo_detection_error_obs(env, object(), target_center_px=(320.0, 320.0), target_depth_m=0.5)
        assert raw_obs is center_obs
        assert torch.allclose(err_obs, center_obs - 0.5)
        assert torch.equal(cache["center_norm"], clean)

        cache["step"] = 11
        torch.manual_seed(12)
        assert not torch.equal(module._observed_centers(cache), center_obs)
    finally:
        module._bbox_jitter_std = orig


def _check_phase_selection(module) -> None:
    keys = ("YOLO_OBS_NOISE_STD", "YOLO_TRAIN_BBOX_CENTER_JITTER_ACTIVE")
    previous = {key: os.environ.get(key) for key in keys}
    old_train_std = module.YOLO_TRAIN_BBOX_CENTER_JITTER_STD
    try:
        module.YOLO_TRAIN_BBOX_CENTER_JITTER_STD = 0.02
        os.environ.pop("YOLO_OBS_NOISE_STD", None)
        os.environ["YOLO_TRAIN_BBOX_CENTER_JITTER_ACTIVE"] = "1"
        module._bbox_jitter_std.cache_clear()
        assert module._bbox_jitter_std() == (0.02, "training")

        os.environ["YOLO_OBS_NOISE_STD"] = "0.04"
        module._bbox_jitter_std.cache_clear()
        assert module._bbox_jitter_std() == (0.04, "noise eval")

        os.environ["YOLO_OBS_NOISE_STD"] = "0"
        module._bbox_jitter_std.cache_clear()
        assert module._bbox_jitter_std() == (0.0, "noise eval")
    finally:
        module.YOLO_TRAIN_BBOX_CENTER_JITTER_STD = old_train_std
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        module._bbox_jitter_std.cache_clear()


def main() -> None:
    _check_config_knob()
    module = _load_obs_functions()
    _check_shared_jitter(module)
    _check_phase_selection(module)
    print("YOLO bbox-center jitter checks passed")


if __name__ == "__main__":
    main()
