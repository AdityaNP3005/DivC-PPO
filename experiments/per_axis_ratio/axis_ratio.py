"""Mechanism control (Table IV, 2x2 cell): scalar advantage + per-axis probability ratio and clipping.

Standard PPO with one change in the policy loss: the joint ratio rho = prod_i rho_i and its single clip are replaced
by one clipped surrogate per Cartesian action axis using the SAME scalar advantage, summed over axes:

    L_pol = - sum_i E_t[ min(rho_{t,i} A_t, clip(rho_{t,i}, 1-eps, 1+eps) A_t) ]

Reward, normalizer, symmetric critic, scalar GAE, advantage normalization, value loss, and entropy loss stay identical
to stock Stable-Baselines3 PPO. The per-axis old log-probs are recomputed once at the start of train() while parameters
equal theta_old, and their sum is asserted against the stored joint old log-prob.

Core code is untouched: install() swaps stable_baselines3.PPO.train inside the training process only. DivCPPO overrides
train() and is unaffected.
"""
from __future__ import annotations

import numpy as np
import torch as th
from torch.nn import functional as F

TAG = "peraxisratio"
MARKER_KEY = "train/per_axis_ratio_control"


def _flatten(buffer) -> None:
    """Same flattening RolloutBuffer.get() performs once per rollout."""
    if not buffer.generator_ready:
        for name in ("observations", "actions", "values", "log_probs", "advantages", "returns"):
            buffer.__dict__[name] = buffer.swap_and_flatten(buffer.__dict__[name])
        buffer.generator_ready = True


@th.no_grad()
def _old_axis_log_probs(model, chunk: int = 4096) -> th.Tensor:
    buffer = model.rollout_buffer
    _flatten(buffer)
    out = []
    n_total = buffer.buffer_size * buffer.n_envs
    for start in range(0, n_total, chunk):
        idx = np.arange(start, min(start + chunk, n_total))
        data = buffer._get_samples(idx)
        dist = model.policy.get_distribution(data.observations)
        out.append(dist.distribution.log_prob(data.actions))  # [B, 3], diagonal Gaussian before env clipping
    axes = th.cat(out)
    joint = th.as_tensor(buffer.log_probs.reshape(-1), device=axes.device, dtype=axes.dtype)
    gap = (axes.sum(dim=1) - joint).abs().max().item()
    assert gap < 1e-3, f"per-axis old log-probs do not sum to stored joint log-prob (max gap {gap:.2e})"
    return axes


def axis_surrogate(advantages: th.Tensor, ratio: th.Tensor, clip_range: float) -> th.Tensor:
    """advantages [B] (scalar per sample), ratio [B, 3] -> policy loss summed over Cartesian axes."""
    adv = advantages.unsqueeze(1)
    return -th.min(adv * ratio, adv * th.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)).mean(0).sum()


def train_per_axis_ratio(self) -> None:
    """Stable-Baselines3 PPO.train() with per-axis ratio/clipping and shared scalar advantage."""
    from stable_baselines3.common.utils import explained_variance

    self.policy.set_training_mode(True)
    self._update_learning_rate(self.policy.optimizer)
    clip_range = self.clip_range(self._current_progress_remaining)
    clip_range_vf = None if self.clip_range_vf is None else self.clip_range_vf(self._current_progress_remaining)
    old_axes = _old_axis_log_probs(self)
    buffer = self.rollout_buffer
    n_total = buffer.buffer_size * buffer.n_envs
    entropy_losses, pg_losses, value_losses, clip_fractions, clip_axes_log = [], [], [], [], []
    continue_training = True
    loss = th.zeros((), device=self.device)
    for _epoch in range(self.n_epochs):
        approx_kl_divs = []
        indices = np.random.permutation(n_total)
        for start in range(0, n_total, self.batch_size):
            batch = indices[start : start + self.batch_size]
            data = buffer._get_samples(batch)
            dist = self.policy.get_distribution(data.observations)
            log_prob_axes = dist.distribution.log_prob(data.actions)  # [B, 3]
            values = self.policy.predict_values(data.observations).flatten()
            entropy = dist.entropy()
            advantages = data.advantages
            if self.normalize_advantage and len(advantages) > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            ratio = th.exp(log_prob_axes - old_axes[batch])  # [B, 3]
            policy_loss = axis_surrogate(advantages, ratio, clip_range)
            pg_losses.append(policy_loss.item())
            clipped = (th.abs(ratio - 1.0) > clip_range).float()
            clip_fractions.append(clipped.mean().item())
            clip_axes_log.append(clipped.mean(0).cpu().numpy())
            values_pred = (
                values
                if clip_range_vf is None
                else data.old_values + th.clamp(values - data.old_values, -clip_range_vf, clip_range_vf)
            )
            value_loss = F.mse_loss(data.returns, values_pred)
            value_losses.append(value_loss.item())
            entropy_loss = -th.mean(-log_prob_axes.sum(1)) if entropy is None else -th.mean(entropy)
            entropy_losses.append(entropy_loss.item())
            loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss
            with th.no_grad():
                log_ratio = log_prob_axes.sum(1) - data.old_log_prob
                approx_kl_div = th.mean((th.exp(log_ratio) - 1.0) - log_ratio).cpu().numpy()
                approx_kl_divs.append(approx_kl_div)
            if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                continue_training = False
                break
            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += 1
        if not continue_training:
            break

    self.logger.record("train/entropy_loss", np.mean(entropy_losses))
    self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
    self.logger.record("train/value_loss", np.mean(value_losses))
    self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
    self.logger.record("train/clip_fraction", np.mean(clip_fractions))
    for axis, value in zip("xyz", np.mean(clip_axes_log, axis=0)):
        self.logger.record(f"train/clip_fraction_{axis}", float(value))
    self.logger.record("train/loss", loss.item())
    self.logger.record("train/explained_variance", explained_variance(buffer.values.flatten(), buffer.returns.flatten()))
    if hasattr(self.policy, "log_std"):
        self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())
    self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
    self.logger.record("train/clip_range", clip_range)
    self.logger.record(MARKER_KEY, 1.0)
    if clip_range_vf is not None:
        self.logger.record("train/clip_range_vf", clip_range_vf)


def install() -> None:
    from stable_baselines3 import PPO

    PPO.train = train_per_axis_ratio
    print(f"[CONTROL] stable_baselines3.PPO.train -> scalar advantage + per-axis ratio/clip ({TAG})", flush=True)
