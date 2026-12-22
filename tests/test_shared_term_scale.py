"""Scalar-advantage methods weight the five shared terms 3x; DivC-PPO keeps them at 1x. No Isaac or GPU."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("W_SUCCESS_ONCE", "W_STAY", "W_ALIVE", "W_NO_DET", "W_JOINT_CLAMP", "W_PROGRESS_Z", "W_IDLE")


def weights(decomposed: str) -> dict[str, float]:
    code = f"import json, config.rewards_weights as r; print(json.dumps({{n: getattr(r, n) for n in {NAMES!r}}}))"
    env = {**os.environ, "DECOMPOSED_ADVANTAGE": decomposed}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, check=True, capture_output=True, text=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def main() -> None:
    divc, ppo = weights("1"), weights("0")
    for name in NAMES[:5]:
        assert abs(ppo[name] - 3.0 * divc[name]) < 1e-9, (name, ppo[name], divc[name])
    for name in NAMES[5:]:
        assert ppo[name] == divc[name], name
    print("[OK] shared terms x3 for scalar advantage, per-axis terms unchanged")


if __name__ == "__main__":
    main()
