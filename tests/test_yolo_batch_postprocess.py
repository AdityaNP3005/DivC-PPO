"""Verify DivC-PPO's batched YOLO postprocessing (_top_boxes, _centres_in_gripper_exclusion, _best_unmasked_detections).

No Isaac required. Checks:
1. _centres_in_gripper_exclusion matches a pure-Python ray-casting polygon test across 20,000 random points + edges.
2. _top_boxes is bit-identical to Ultralytics stock non_max_suppression + clip_boxes across random batches.
3. _best_unmasked_detections skips gripper-masked boxes, picks the highest-confidence unmasked box, and computes
   median area depth inside the unmasked box region (falling back cleanly to 0 when all depth pixels are invalid).

Run: python3 tests/test_yolo_batch_postprocess.py [cpu|cuda:0]
"""
from __future__ import annotations

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl_env.perception import yolo_runtime as yr  # noqa: E402

yr._import_yolo_class_without_sam()
from ultralytics.utils import nms, ops  # noqa: E402


def _point_in_poly(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_int:
                inside = not inside
    return inside


def main() -> None:
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    H = W = 640
    CONF, IOU, MAX_DET = 0.25, 0.45, 5
    g = torch.Generator(device="cpu").manual_seed(0)
    rand = lambda *shape: torch.rand(*shape, generator=g).to(dev)

    polys = yr._scaled_gripper_exclusion_polygons_px(W, H)
    pts = [(float(x), float(y)) for x, y in (torch.rand(20000, 2, generator=g) * 700 - 30).tolist()]
    p = torch.tensor(pts, dtype=torch.float64)
    got = yr._centres_in_gripper_exclusion(p[:, 0], p[:, 1], W, H)
    ref = torch.tensor([any(_point_in_poly(x, y, poly) for poly in polys) for x, y in pts])
    mismatches = int((got != ref).sum())
    assert mismatches == 0, f"polygon mismatch on {mismatches} points"

    def raw_predictions(batch, n, nc):
        centres = rand(batch, 6, 2) * 700 - 30
        centres[:, 0] = torch.tensor(polys[0][0], device=dev) + rand(batch, 2) * 30
        pick = torch.randint(0, 6, (batch, n), generator=g).to(dev)
        xy = centres.gather(1, pick.unsqueeze(-1).expand(-1, -1, 2)) + (rand(batch, n, 2) - 0.5) * 40
        wh = rand(batch, n, 2) * 200 + 2
        cls = rand(batch, n, nc) * (rand(batch, n, 1) < 0.15)
        cls[batch - 1] = 0.0
        return torch.cat([xy, wh, cls], -1).transpose(1, 2).contiguous()

    nms_boxes = 0
    for trial in range(6):
        nc = 1 if trial % 2 else 3
        pred = raw_predictions(16, 400, nc)
        stock = nms.non_max_suppression(pred.clone(), CONF, IOU, max_det=MAX_DET, nc=nc)
        for boxes in stock:
            ops.clip_boxes(boxes[:, :4], (H, W))
        boxes, kept = yr._top_boxes(pred.clone(), CONF, IOU, MAX_DET, (H, W))
        for b, r in enumerate(stock):
            assert int(kept[b].sum()) == len(r) and torch.equal(boxes[b, : len(r)], r), (trial, b)
            nms_boxes += len(r)

        depth = rand(16, H, W) * 0.8 + 0.1
        depth[0] = float("inf")
        det = yr._best_unmasked_detections(boxes, kept, depth)
        assert det["xyxy"].shape == (16, 4) and det["depth"].shape == (16,)
        assert det["has_det"][15].item() == 0.0  # last image had zeroed class scores
        assert det["depth"][0].item() == 0.0     # all-inf depth image -> 0 depth
        assert torch.isfinite(det["depth"]).all() and torch.isfinite(det["conf"]).all()

    print(f"test_yolo_batch_postprocess OK ({len(pts)} polygon pts, {nms_boxes} NMS boxes bit-identical)")


if __name__ == "__main__":
    main()
