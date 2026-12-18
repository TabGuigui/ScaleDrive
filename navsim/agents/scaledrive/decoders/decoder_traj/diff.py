from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.schedulers import DDIMScheduler

from navsim.agents.scaledrive.utils import pylogger
log = pylogger.get_pylogger(__name__)

class SinusoidalTimestepEmbedding(nn.Module):
    """Sinusoidal positional embedding for scalar timesteps."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t[:, None].float() * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class DiTBlock(nn.Module):
    """Single DiT block with adaLN-Zero self-attn, cross-attn, FFN."""

    def __init__(self, d_model: int, num_heads: int, d_ffn: int, dropout: float = 0.0):
        super().__init__()

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 9 * d_model),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )

        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Linear(d_ffn, d_model),
        )

    @staticmethod
    def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + scale) + shift

    def forward(self, x: torch.Tensor, cond_tokens: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2, shift3, scale3, gate3 = (
            self.adaLN_modulation(c).chunk(9, dim=-1)
        )
        shift1, scale1, gate1 = shift1.unsqueeze(1), scale1.unsqueeze(1), gate1.unsqueeze(1)
        shift2, scale2, gate2 = shift2.unsqueeze(1), scale2.unsqueeze(1), gate2.unsqueeze(1)
        shift3, scale3, gate3 = shift3.unsqueeze(1), scale3.unsqueeze(1), gate3.unsqueeze(1)

        h = self._modulate(self.norm1(x), shift1, scale1)
        h = self.self_attn(h, h, h, need_weights=False)[0]
        x = x + gate1 * h

        h = self._modulate(self.norm2(x), shift2, scale2)
        h = self.cross_attn(h, cond_tokens, cond_tokens, need_weights=False)[0]
        x = x + gate2 * h

        h = self._modulate(self.norm3(x), shift3, scale3)
        h = self.ffn(h)
        x = x + gate3 * h

        return x


class DiffusionTrajectoryDecoder(nn.Module):
    """DiT-based diffusion trajectory decoder operating in delta space."""

    def __init__(self, config):
        super().__init__()
        self._config = config
        self._num_poses = int(config.num_poses)
        self._d_model = int(config.tf_d_model)
        self._d_ffn = int(config.tf_d_ffn)
        self.ego_fut_mode = int(config.proposal_num)

        diff_type = str(getattr(config, "dit_diffusion_type", "ddim"))
        self._diff_type = diff_type

        if diff_type == "ddim":
            num_train_ts = int(getattr(config, "dit_num_train_timesteps", 1000))
            beta_sched = str(getattr(config, "dit_beta_schedule", "scaled_linear"))
            self._num_train_timesteps = num_train_ts
            self.noise_scheduler = DDIMScheduler(
                num_train_timesteps=num_train_ts,
                beta_schedule=beta_sched,
                prediction_type="sample",
            )
        else:
            self._num_train_timesteps = None
            self.noise_scheduler = None

        self._num_inference_steps = int(getattr(config, "dit_num_inference_steps", 10))
        self._delta_scale = float(getattr(config, "dit_delta_scale", 1.0))

        traj_dim = self._num_poses * 3
        self.traj_input_proj = nn.Linear(traj_dim, self._d_model)
        self.traj_output_proj = nn.Linear(self._d_model, traj_dim)
        nn.init.zeros_(self.traj_output_proj.weight)
        nn.init.zeros_(self.traj_output_proj.bias)

        self.time_embed = nn.Sequential(
            SinusoidalTimestepEmbedding(self._d_model),
            nn.Linear(self._d_model, self._d_model * 4),
            nn.GELU(),
            nn.Linear(self._d_model * 4, self._d_model),
        )

        self.ego_proj = nn.Linear(self._d_model, self._d_model)

        num_layers = int(getattr(config, "dit_num_layers", 4))
        num_heads = int(getattr(config, "dit_num_heads", 8))
        dit_ffn = int(getattr(config, "dit_d_ffn", self._d_ffn))
        dropout = float(getattr(config, "tf_dropout", 0.0))
        self.blocks = nn.ModuleList(
            [DiTBlock(self._d_model, num_heads, dit_ffn, dropout=dropout) for _ in range(num_layers)]
        )

        self.final_norm = nn.LayerNorm(self._d_model, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self._d_model, 2 * self._d_model),
        )
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)

    def _encode_timestep(self, t: torch.Tensor) -> torch.Tensor:
        return self.time_embed(t)

    def _build_cond_tokens(self, img_feature: torch.Tensor, ego_query: torch.Tensor) -> torch.Tensor:
        ego_tokens = self.ego_proj(ego_query)
        return img_feature + ego_tokens

    def _tokenise_delta(self, delta: torch.Tensor) -> torch.Tensor:
        bsz, mode_num, pose_num, _ = delta.shape
        return self.traj_input_proj(delta.reshape(bsz, mode_num, pose_num * 3).float())

    def _detokenise_delta(self, tokens: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.final_adaLN(c).chunk(2, dim=-1)
        tokens = DiTBlock._modulate(self.final_norm(tokens), shift.unsqueeze(1), scale.unsqueeze(1))
        raw = self.traj_output_proj(tokens)
        bsz, mode_num, _ = raw.shape
        return raw.reshape(bsz, mode_num, self._num_poses, 3)

    @staticmethod
    @torch.no_grad()
    def _compute_winner_idx(
        proposals: torch.Tensor,
        gt_trajectory: torch.Tensor,
    ) -> torch.Tensor:
        bsz, mode_num, pose_num, state_dim = proposals.shape
        gt_exp = gt_trajectory[:, None, :, :].expand(bsz, mode_num, pose_num, state_dim)
        per_mode_l1 = (proposals.detach() - gt_exp).abs().mean(dim=(2, 3))
        return per_mode_l1.argmin(dim=1)

    def _run_dit(
        self,
        noisy_delta: torch.Tensor,
        t: torch.Tensor,
        img_feature: torch.Tensor,
        ego_query: torch.Tensor,
    ) -> torch.Tensor:
        c = self._encode_timestep(t)
        cond = self._build_cond_tokens(img_feature, ego_query)
        x = self._tokenise_delta(noisy_delta)
        for blk in self.blocks:
            x = blk(x, cond, c)
        return self._detokenise_delta(x, c)

    def _forward_train_ddim(
        self,
        proposals: torch.Tensor,
        gt_delta: torch.Tensor,
        gt_trajectory: torch.Tensor,
        img_feature: torch.Tensor,
        ego_query: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        log.debug(f"Proposals - {proposals.shape}")
        log.debug(f"Gt_Delta - {gt_delta.shape}")
        log.debug(f"Img Feature - {img_feature.shape}")
        log.debug(f"Ego Query - {ego_query.shape}")
        bsz = proposals.shape[0]
        device = proposals.device
        delta_normed = gt_delta / self._delta_scale
        log.debug(f"Delta Normed - {delta_normed.shape}")
        assert self._num_train_timesteps is not None
        assert self.noise_scheduler is not None
        t = torch.randint(0, self._num_train_timesteps, (bsz,), device=device, dtype=torch.long)
        noise = torch.randn_like(delta_normed)
        noisy_delta = self.noise_scheduler.add_noise(
            original_samples=delta_normed, noise=noise, timesteps=t
        )
        log.debug(f"Noisy Delta - {noisy_delta.shape}")
        pred_delta_normed = self._run_dit(noisy_delta, t, img_feature, ego_query)
        log.debug(f"Pred Delta Normed - {pred_delta_normed.shape}")
        winner_idx = torch.full((bsz,), -1, device=device, dtype=torch.long)
        winner_idx = self._compute_winner_idx(proposals, gt_trajectory)
        pred_delta = pred_delta_normed * self._delta_scale
        trajectory = proposals + pred_delta
        return {
            "proposals": trajectory,
            "pred_delta_normed": pred_delta_normed,
            "target_delta_normed": delta_normed,
            "winner_idx": winner_idx,
        }

    def _forward_test_ddim(
        self,
        proposals: torch.Tensor,
        img_feature: torch.Tensor,
        ego_query: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        bsz = proposals.shape[0]
        device = proposals.device
        assert self.noise_scheduler is not None
        self.noise_scheduler.set_timesteps(self._num_inference_steps, device)
        x = torch.randn(bsz, self.ego_fut_mode, self._num_poses, 3, device=device)
        for t_scalar in self.noise_scheduler.timesteps:
            t = t_scalar.expand(bsz).to(device)
            pred_x0 = self._run_dit(x, t, img_feature, ego_query)
            x = self.noise_scheduler.step(
                model_output=pred_x0, timestep=t_scalar, sample=x
            ).prev_sample
        pred_delta = x * self._delta_scale
        return {"proposals": proposals + pred_delta}

    def _forward_train_fm(
        self,
        proposals: torch.Tensor,
        gt_delta: torch.Tensor,
        gt_trajectory: torch.Tensor,
        img_feature: torch.Tensor,
        ego_query: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        bsz = proposals.shape[0]
        device = proposals.device
        delta_normed = gt_delta / self._delta_scale
        t_cont = torch.rand(bsz, device=device).clamp(min=1e-5, max=1.0 - 1e-5)
        noise = torch.randn_like(delta_normed)
        t_view = t_cont[:, None, None, None]
        x_t = (1.0 - t_view) * noise + t_view * delta_normed
        target_v = delta_normed - noise
        t_for_embed = (t_cont * 1000.0).long()
        pred_v = self._run_dit(x_t, t_for_embed, img_feature, ego_query)
        winner_idx = torch.full((bsz,), -1, device=device, dtype=torch.long)
        if bool(getattr(self._config, "dit_diffusion_winner_take_all", False)):
            winner_idx = self._compute_winner_idx(proposals, gt_trajectory)
        pred_delta_normed = x_t + (1.0 - t_view) * pred_v
        pred_delta = pred_delta_normed * self._delta_scale
        trajectory = proposals + pred_delta
        return {
            "proposals": trajectory,
            "pred_delta_normed": pred_v,
            "target_delta_normed": target_v,
            "winner_idx": winner_idx,
        }

    def _forward_test_fm(
        self,
        proposals: torch.Tensor,
        img_feature: torch.Tensor,
        ego_query: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        bsz = proposals.shape[0]
        device = proposals.device
        steps = self._num_inference_steps
        x = torch.randn(bsz, self.ego_fut_mode, self._num_poses, 3, device=device)
        dt = 1.0 / steps
        for i in range(steps):
            t_val = i * dt
            t_for_embed = (torch.tensor([t_val], device=device) * 1000.0).long().expand(bsz)
            v = self._run_dit(x, t_for_embed, img_feature, ego_query)
            x = x + dt * v
        pred_delta = x * self._delta_scale
        return {"proposals": proposals + pred_delta}

    def forward(
        self,
        backbone_features: Dict[str, torch.Tensor],
        gt_trajectory: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        proposals = backbone_features["ar_proposals"]
        img_feature = backbone_features["img_feature"]
        ego_query = backbone_features["ego_query"]

        if self.training:
            if gt_trajectory is None:
                raise ValueError("DiffusionTrajectoryDecoder requires gt_trajectory during training.")
            gt_trajectory = gt_trajectory.to(device=proposals.device, dtype=proposals.dtype)
            log.debug(f"Gt_Trajectory - {gt_trajectory.shape}")
            gt_delta = gt_trajectory[:, None].expand_as(proposals) - proposals
            log.debug(f"Gt_Delta - {gt_delta.shape}")
            if self._diff_type == "ddim":
                return self._forward_train_ddim(proposals, gt_delta, gt_trajectory, img_feature, ego_query)
            return self._forward_train_fm(proposals, gt_delta, gt_trajectory, img_feature, ego_query)

        if self._diff_type == "ddim":
            return self._forward_test_ddim(proposals, img_feature, ego_query)
        return self._forward_test_fm(proposals, img_feature, ego_query)
