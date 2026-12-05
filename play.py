"""Lightweight deterministic video demo player for DivC-PPO checkpoints.

Reuses evaluation.inference_setup.setup() with 1 environment so the observation pipeline, batched YOLO,
VecNormalize statistics, and perturbation env vars match evaluate.py identically. Records wrist-camera
videos (camera.mp4 and camera_det.mp4 with YOLO detection box + gripper exclusion overlay) for visual
inspection; official benchmark metrics come from evaluate.py.

Usage:
    isaaclab.sh -p play.py --checkpoint logs/sb3/Isaac-UR10e-DivC-Reach-v0/<run>/model.zip \
        --episodes 5 --out play_outputs/demo
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys


def _prepare_argv(argv: list[str]) -> tuple[list[str], int]:
    """Translate --episodes into --min_episodes and force --num_envs 1 for single-env recording."""
    out = []
    episodes = 5
    has_out = False
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--episodes" and i + 1 < len(argv):
            episodes = int(argv[i + 1])
            i += 2
            continue
        if tok in ("--num_envs", "--min_episodes") and i + 1 < len(argv):
            if tok == "--min_episodes":
                episodes = int(argv[i + 1])
            i += 2
            continue
        if tok == "--out":
            has_out = True
        out.append(tok)
        i += 1
    out += ["--num_envs", "1", "--min_episodes", str(episodes)]
    if not has_out:
        out += ["--out", "play_outputs/demo"]
    return out, episodes


def run_play(ctx: dict, target_episodes: int) -> None:
    import imageio
    import numpy as np
    import torch
    from isaaclab.managers import SceneEntityCfg

    from evaluation.camera_capture import _to_uint8_rgb, draw_cached_detection
    from rl_env.perception.yolo_cache import _get_yolo_detection_cache

    env = ctx["env"]
    isaac_env = ctx["isaac_env"]
    model = ctx["model"]
    out_dir = Path(ctx["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    sensor_cfg = SceneEntityCfg("wrist_camera")

    raw_writer = imageio.get_writer(str(out_dir / "camera.mp4"), fps=30)
    det_writer = imageio.get_writer(str(out_dir / "camera_det.mp4"), fps=30)
    obs = env.reset()
    episodes_done = 0
    step = 0
    max_steps = max(target_episodes * 260, 260)
    try:
        while episodes_done < target_episodes and step < max_steps:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, _ = env.step(action)
            step += 1
            rgb = isaac_env.scene.sensors["wrist_camera"].data.output["rgb"][0].detach().cpu().numpy()
            frame = _to_uint8_rgb(rgb)
            raw_writer.append_data(frame)
            cache = _get_yolo_detection_cache(isaac_env, sensor_cfg)
            det_writer.append_data(draw_cached_detection(frame, cache, index=0))
            if bool(np.asarray(dones).any()):
                episodes_done += 1
    finally:
        raw_writer.close()
        det_writer.close()
        env.close()
        ctx["simulation_app"].close()

    summary = {
        "checkpoint": ctx["checkpoint_path"],
        "episodes_recorded": episodes_done,
        "steps": step,
        "videos": [str(out_dir / "camera.mp4"), str(out_dir / "camera_det.mp4")],
        "note": "Demo video only; official numbers come from evaluate.py.",
    }
    (out_dir / "play_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[PLAY] Recorded {episodes_done} episode(s) ({step} steps) -> {out_dir}", flush=True)


def main() -> None:
    new_argv, target_episodes = _prepare_argv(sys.argv[1:])
    sys.argv = [sys.argv[0], *new_argv]
    from evaluation.inference_setup import setup
    from evaluation.runtime_cleanup import close_failed_app

    try:
        ctx = setup()
        run_play(ctx, target_episodes)
    except BaseException as error:
        close_failed_app(error)
        raise


if __name__ == "__main__":
    main()
