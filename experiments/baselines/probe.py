"""Measure the P-IBVS interaction matrix J = d(yolo error)/d(action) in Isaac Sim, at the reset pose.

Builds the validator environment (same camera, detector, observation) through evaluation.inference_setup with a
P-IBVS checkpoint, then per axis applies +delta for one step, holds two steps, applies -delta, holds two steps,
and takes J[:, i] = (de(+) - de(-)) / (2 delta) on envs that keep a detection throughout. Writes probe.json
(J, per-env sign agreement, off-diagonal ratio, EE response in metres) into --out.

    isaaclab.sh -p experiments/baselines/probe.py --checkpoint <pibvs run>/model.zip --seed 99 --out <empty dir>
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DELTA, HOLD, SETTLE = 0.5, 2, 5


def probe(context):
    import numpy as np
    env = context["env"]
    zero = np.zeros((env.num_envs, 3), np.float32)

    def step(action, n=1):
        for _ in range(n):
            obs, *_ = env.step(action)
        return obs

    obs = env.reset()
    obs = step(zero, SETTLE)
    det_ok = np.any(obs[:, 3:6] != 0, axis=1)
    cols, ee_cols, per_env = [], [], []
    for axis in range(3):
        move = zero.copy()
        move[:, axis] = DELTA
        deltas, ee = [], []
        for sign in (1.0, -1.0):
            before = obs
            step(sign * move)
            obs = step(zero, HOLD)
            det_ok &= np.any(obs[:, 3:6] != 0, axis=1)
            deltas.append(obs[:, 6:9] - before[:, 6:9])
            ee.append(obs[:, 0:3] - before[:, 0:3])
        per_env.append((deltas[0] - deltas[1]) / (2 * DELTA))
        ee_cols.append(((ee[0] - ee[1]) / (2 * DELTA)).mean(axis=0))
    per_env = np.stack(per_env, axis=2)[det_ok]  # (envs, error component, action axis)
    jac = per_env.mean(axis=0)
    dominant = np.abs(jac).argmax(axis=0)
    agree = [float(np.mean(np.sign(per_env[:, dominant[i], i]) == np.sign(jac[dominant[i], i]))) for i in range(3)]
    off = [float(np.delete(np.abs(jac[:, i]), dominant[i]).max() / abs(jac[dominant[i], i])) for i in range(3)]
    result = {"jacobian": jac.tolist(), "jacobian_std": per_env.std(axis=0).tolist(),
              "dominant_error_component_per_action_axis": dominant.tolist(), "sign_agreement": agree,
              "off_diagonal_ratio": off, "ee_response_m_per_action": np.stack(ee_cols, 1).tolist(),
              "envs_used": int(det_ok.sum()), "envs_total": int(env.num_envs), "delta": DELTA, "hold_steps": HOLD,
              "settle_steps": SETTLE, "missing_detection_after_settle": int((~det_ok).sum())}
    out = Path(context["out_dir"]) / "probe.json"
    out.write_text(json.dumps(result, indent=2))
    print("[PROBE] " + json.dumps(result), flush=True)
    context["env"].close()
    context["simulation_app"].close()


if __name__ == "__main__":
    for key in ("ABLATION_PROTOCOL", "ABLATION10_ARM"):
        os.environ.pop(key, None)
    sys.argv[0] = str(ROOT / "evaluate.py")
    from evaluation import inference_bootstrap
    from experiments.baselines.eval import load_policy
    inference_bootstrap.load_inference_policy = load_policy
    from evaluation.inference_setup import setup
    probe(setup())
