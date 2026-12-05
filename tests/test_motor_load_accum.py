"""Self-check for the motor-load accumulators in validate_inference.py.

The bug-prone part is the episode-boundary bookkeeping: a Δa spanning the reset
(old episode's last action → new episode's first) must NEVER be counted, and every
accumulator must restart clean. This replays the exact update block against a
synthetic 1-env sequence with a known answer. torch only — no Isaac.

Run: python -m tests.test_motor_load_accum
"""
import math

import torch


def _run(actions, in_band, resets, act_dim=1):
    """Mirror of the validate_inference accumulator block. Returns the per-episode
    (rms_hold, rms_transit, reversal_rate_hold) recorded at each reset."""
    n = 1
    _z, _zl = torch.zeros(n), torch.zeros(n, dtype=torch.long)
    prev_act = torch.zeros((n, act_dim))
    prev_dact_sign = torch.zeros((n, act_dim))
    act_hist = _zl.clone()
    dact_sq = [_z.clone(), _z.clone()]
    dact_cnt = [_zl.clone(), _zl.clone()]
    dact_rev, hold_steps = _z.clone(), _zl.clone()
    out = []

    for a, band, jr_b in zip(actions, in_band, resets):
        act_t = torch.tensor([[float(a)]])
        gt_at = torch.tensor([bool(band)])
        jr = torch.tensor([bool(jr_b)])

        have_a = (act_hist >= 1) & (~jr)
        dact = act_t - prev_act
        dact_mag = dact.norm(dim=1)
        dact_sign = torch.sign(dact)

        if bool(jr):  # episode end: harvest BEFORE the accumulators are zeroed
            rec = [float("nan")] * 3
            for k in (0, 1):
                if int(dact_cnt[k][0]) > 0:
                    rec[k] = math.sqrt(float(dact_sq[k][0]) / float(dact_cnt[k][0]))
            if int(hold_steps[0]) > 0:
                rec[2] = float(dact_rev[0]) / float(hold_steps[0]) / act_dim
            out.append(tuple(rec))

        n_flip = ((dact_sign * prev_dact_sign) < 0).sum(dim=1).to(_z.dtype)
        in_hold = gt_at & have_a
        in_transit = (~gt_at) & have_a
        for k, mask in ((0, in_hold), (1, in_transit)):
            dact_sq[k] = torch.where(jr, _z, dact_sq[k] + torch.where(mask, dact_mag * dact_mag, _z))
            dact_cnt[k] = torch.where(jr, _zl, dact_cnt[k] + mask.to(torch.long))
        flip_ok = in_hold & (act_hist >= 2)
        dact_rev = torch.where(jr, _z, dact_rev + torch.where(flip_ok, n_flip, _z))
        hold_steps = torch.where(jr, _zl, hold_steps + flip_ok.to(torch.long))
        prev_act = act_t
        prev_dact_sign = torch.where(jr.unsqueeze(1), torch.zeros_like(dact_sign), dact_sign)
        act_hist = torch.where(jr, torch.zeros_like(_zl), act_hist + 1)
    return out


def demo():
    # ── 1. Boundary: a huge action jump across the reset must not be counted. ──
    # steps:      a=0    a=1    reset(a=99)   a=100  a=101
    # Δa in-episode after the reset is 1 (100→101), never 98 (1→99) or 99 (99→100).
    out = _run(actions=[0, 1, 99, 100, 101, 102],
               in_band=[0, 0, 0, 0, 0, 0],
               resets=[0, 0, 1, 0, 0, 1])
    ep2_transit = out[1][1]
    assert abs(ep2_transit - 1.0) < 1e-6, f"boundary Δa leaked: {ep2_transit}"

    # ── 2. Phase split: constant |Δa|=2 in transit, |Δa|=0.5 while in band. ──
    acts, band = [0, 2, 4, 6], [0, 0, 0, 0]          # transit: Δa = 2,2,2
    acts += [6.5, 7.0, 7.5]; band += [1, 1, 1]       # hold:    Δa = .5,.5,.5
    out = _run(actions=acts + [0], in_band=band + [0], resets=[0] * 7 + [1])
    rms_hold, rms_transit, _rev = out[0]
    assert abs(rms_hold - 0.5) < 1e-6, f"hold RMS {rms_hold}"
    assert abs(rms_transit - 2.0) < 1e-6, f"transit RMS {rms_transit}"

    # ── 3. Reversal rate: perfect zig-zag in band → every step after warm-up flips. ──
    # act_hist≥2 is required, so the first two in-band steps do not contribute.
    zig = [0, 1, 0, 1, 0, 1, 0, 1]
    out = _run(actions=zig + [0], in_band=[1] * 8 + [0], resets=[0] * 8 + [1])
    assert abs(out[0][2] - 1.0) < 1e-6, f"zig-zag reversal rate {out[0][2]} != 1.0"

    # ── 4. A monotone ramp never reverses. ──
    out = _run(actions=[0, 1, 2, 3, 4, 5, 0], in_band=[1] * 6 + [0], resets=[0] * 6 + [1])
    assert abs(out[0][2]) < 1e-9, f"ramp reversal rate {out[0][2]} != 0"

    print("motor-load accumulators OK "
          "(boundary isolation, phase split, reversal rate)")


if __name__ == "__main__":
    demo()
