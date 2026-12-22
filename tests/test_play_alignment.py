"""Unit tests for play.py CLI normalization and checkpoint asset bootstrap parity with evaluate.py."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import play
from evaluation.checkpoint_assets import bootstrap_inference_assets


def test_prepare_argv() -> None:
    out, eps = play._prepare_argv(["--checkpoint", "foo/model.zip", "--episodes", "3", "--seed", "7"])
    assert eps == 3
    assert "--num_envs" in out and out[out.index("--num_envs") + 1] == "1"
    assert "--min_episodes" in out and out[out.index("--min_episodes") + 1] == "3"
    assert "--out" in out and out[out.index("--out") + 1] == "play_outputs/demo"

    out2, eps2 = play._prepare_argv(["--checkpoint", "foo/model.zip", "--num_envs", "128", "--out", "custom/dir"])
    assert eps2 == 5
    assert out2[out2.index("--num_envs") + 1] == "1"
    assert out2[out2.index("--out") + 1] == "custom/dir"


def test_bootstrap_accepts_play_py() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "run_demo"
        (run_dir / "params").mkdir(parents=True)
        ckpt = run_dir / "model.zip"
        ckpt.write_bytes(b"")
        (run_dir / "params" / "agent.yaml").write_text(
            "asymmetric_critic: false\n"
            "reward_error_source: gt\n"
            "object_cyl_height_m: 0.10\n"
            "cylinder_floor_z_m: 0.0\n",
            encoding="utf-8",
        )
        old_argv = sys.argv[:]
        old_env = {k: os.environ.get(k) for k in ("REWARD_ERROR_SOURCE", "OBJECT_CYL_HEIGHT_M", "CYLINDER_FLOOR_Z_M")}
        try:
            for k in old_env:
                os.environ.pop(k, None)
            sys.argv = ["play.py", "--checkpoint", str(ckpt)]
            selected = bootstrap_inference_assets(None)
            assert selected == str(ckpt.resolve()), f"Expected resolved checkpoint, got {selected}"
            assert os.environ.get("REWARD_ERROR_SOURCE") == "gt"
            assert abs(float(os.environ["OBJECT_CYL_HEIGHT_M"]) - 0.10) < 1e-9
        finally:
            sys.argv = old_argv
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    test_prepare_argv()
    test_bootstrap_accepts_play_py()
    print("[OK] test_play_alignment passed")
