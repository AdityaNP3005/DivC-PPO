"""Host-side checks for the batched YOLO gripper exclusion helpers and ROI checkpoint handling."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl_env.perception import yolo_runtime as runtime  # noqa: E402


def _check_old_checkpoint_does_not_restore_roi() -> None:
    spec = importlib.util.spec_from_file_location(
        "checkpoint_rebuild_test_target",
        ROOT / "evaluation" / "checkpoint_rebuild.py",
    )
    checkpoint_rebuild = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(checkpoint_rebuild)

    keys = (
        "OBJECT_USD", "YOLO_ROI_ENABLED", "YOLO_ROI_CX", "YOLO_ROI_CY",
        "YOLO_ROI_HALF_W_PX", "YOLO_ROI_HALF_H_PX",
    )
    previous = {key: os.environ.get(key) for key in keys}
    try:
        for key in keys:
            os.environ.pop(key, None)
        os.environ["YOLO_ROI_ENABLED"] = "0"
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "params").mkdir()
            checkpoint = run_dir / "model.zip"
            checkpoint.touch()
            with (run_dir / "params" / "agent.yaml").open("w", encoding="utf-8") as stream:
                yaml.safe_dump({
                    "object_usd": "/tmp/object.usd",
                    "yolo_roi_enabled": True,
                    "yolo_roi_cx": 123,
                    "yolo_roi_cy": 456,
                    "yolo_roi_half_w_px": 11,
                    "yolo_roi_half_h_px": 22,
                }, stream)
            checkpoint_rebuild.restore_training_object_env(str(checkpoint))

        assert os.environ["OBJECT_USD"] == "/tmp/object.usd"
        assert os.environ["YOLO_ROI_ENABLED"] == "0"
        assert all(key not in os.environ for key in keys[2:6])
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def main() -> None:
    import config

    rejected = torch.tensor([[131.0, 525.0], [90.0, 390.0]])
    accepted = torch.tensor([
        [320.0, 306.0], [320.0, 400.0],
        [0.0, 0.0], [639.0, 0.0], [0.0, 300.0], [639.0, 300.0],
    ])
    assert bool(runtime._centres_in_gripper_exclusion(rejected[:, 0], rejected[:, 1], 640, 640).all())
    assert not bool(runtime._centres_in_gripper_exclusion(accepted[:, 0], accepted[:, 1], 640, 640).any())

    # Batch of 1 image with 2 boxes: high-conf left jaw (masked) + lower-conf target (kept).
    boxes = torch.tensor([[[111.0, 505.0, 151.0, 545.0, 0.99, 0.0],
                           [300.0, 380.0, 340.0, 420.0, 0.72, 0.0]]])
    kept = torch.tensor([[True, True]])
    mask = runtime._gripper_exclusion_mask(640, 640)
    depth = torch.full((1, 640, 640), float("inf"))
    depth[0, 380:421, 300:341] = 0.50
    depth[0, torch.from_numpy(mask)] = 0.05

    det = runtime._best_unmasked_detections(boxes, kept, depth)
    assert det["has_det"][0].item() == 1.0
    assert abs(det["conf"][0].item() - 0.72) < 1e-5
    assert abs(det["depth"][0].item() - 0.50) < 1e-5

    # With YOLO_ROI_ENABLED disabled, the higher-confidence jaw box wins.
    previous = config.YOLO_ROI_ENABLED
    config.YOLO_ROI_ENABLED = False
    try:
        det_off = runtime._best_unmasked_detections(boxes, kept, depth)
        assert abs(det_off["conf"][0].item() - 0.99) < 1e-5
    finally:
        config.YOLO_ROI_ENABLED = previous

    _check_old_checkpoint_does_not_restore_roi()
    print("YOLO gripper exclusion checks passed")


if __name__ == "__main__":
    main()
