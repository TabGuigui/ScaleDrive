from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from navsim.agents.scaledrive.utils import pylogger


sys.modules["src"] = importlib.import_module("vjepa2.src")
from vjepa2.src.models.drive_ac_predictor import vit_drive_ac_predictor


log = pylogger.get_pylogger(__name__)


class ActionScenePredictorRefiner(nn.Module):
    """Proposal-conditioned future-scene refiner.

    The module keeps the existing planner path intact: it refines proposal
    tokens with a gated residual, and the gate is initialized to zero.
    """

    def __init__(self, config, raw_dim: int):
        super().__init__()
        predictor_cfg = config.get("scene_predictor", {})

        self.proposal_num = int(config.proposal_num)
        self.d_model = int(config.tf_d_model)
        self.raw_dim = int(raw_dim)
        self.future_steps = int(predictor_cfg.get("future_steps", 4))
        self.context_steps = int(predictor_cfg.get("context_steps", 2))
        self.action_dim = int(predictor_cfg.get("action_dim", 2))
        self.patch_size = int(predictor_cfg.get("patch_size", 16))
        self.tubelet_size = int(predictor_cfg.get("tubelet_size", 2))

        crop_size = predictor_cfg.get("crop_size", 256)
        if isinstance(crop_size, int):
            crop_size = (crop_size, crop_size)
        else:
            crop_size = tuple(crop_size)
        self.crop_size = crop_size
        self.tokens_per_step = (crop_size[0] // self.patch_size) * (crop_size[1] // self.patch_size)

        self.predictor = vit_drive_ac_predictor(
            img_size=crop_size,
            patch_size=self.patch_size,
            num_frames=int(predictor_cfg.get("num_frames", 8)),
            tubelet_size=self.tubelet_size,
            embed_dim=self.raw_dim,
            predictor_embed_dim=int(predictor_cfg.get("pred_embed_dim", 1024)),
            action_embed_dim=self.action_dim,
            depth=int(predictor_cfg.get("pred_depth", 24)),
            is_frame_causal=bool(predictor_cfg.get("pred_is_frame_causal", True)),
            num_heads=int(predictor_cfg.get("pred_num_heads", 16)),
            uniform_power=bool(predictor_cfg.get("uniform_power", True)),
            use_rope=bool(predictor_cfg.get("use_rope", True)),
            use_sdpa=bool(predictor_cfg.get("use_sdpa", True)),
            use_silu=bool(predictor_cfg.get("use_pred_silu", False)),
            wide_silu=bool(predictor_cfg.get("wide_silu", True)),
            use_activation_checkpointing=bool(predictor_cfg.get("use_activation_checkpointing", False)),
            context_steps=self.context_steps,
            future_steps=self.future_steps,
        )
        self._load_predictor(predictor_cfg)

        if not bool(predictor_cfg.get("finetune_predictor", False)):
            for param in self.predictor.parameters():
                param.requires_grad = False
            self.predictor.eval()

        self.future_adapter = nn.Linear(self.raw_dim, self.d_model)
        self.future_cross_attn = nn.MultiheadAttention(
            self.d_model,
            int(predictor_cfg.get("num_heads", getattr(config, "refiner_num_heads", 1))),
            dropout=float(predictor_cfg.get("dropout", 0.1)),
            batch_first=True,
        )
        self.future_norm = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, int(config.tf_d_ffn)),
            nn.GELU(),
            nn.Dropout(float(predictor_cfg.get("dropout", 0.1))),
            nn.Linear(int(config.tf_d_ffn), self.d_model),
        )
        self.ffn_norm = nn.LayerNorm(self.d_model)

    def _load_predictor(self, predictor_cfg) -> None:
        checkpoint_path = predictor_cfg.get("checkpoint_path", None)
        if checkpoint_path is None:
            log.warning("Scene predictor enabled without checkpoint; predictor is randomly initialized.")
            return

        checkpoint = torch.load(Path(checkpoint_path), weights_only=True, map_location="cpu")
        checkpoint_key = predictor_cfg.get("checkpoint_key", "predictor")
        state_dict = checkpoint[checkpoint_key]
        state_dict = {
            key.replace("module.", "").replace("backbone.", "").replace("_orig_mod.", ""): value
            for key, value in state_dict.items()
        }
        msg = self.predictor.load_state_dict(state_dict, strict=True)
        log.info(f"Loaded scene predictor from {checkpoint_path} with msg: {msg}")
        del checkpoint

    @staticmethod
    def _proposal_actions(proposals: torch.Tensor, steps: int) -> torch.Tensor:
        xy = proposals[:, :, :steps, :2]
        origin = torch.zeros_like(xy[:, :, :1])
        prev_xy = torch.cat([origin, xy[:, :, :-1]], dim=2)
        return xy - prev_xy

    def _rollout_future_raw(self, raw_scene_features: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        batch_size, proposal_num, action_steps, _ = actions.shape
        source = raw_scene_features[:, None].expand(-1, proposal_num, -1, -1)
        source = source.reshape(batch_size * proposal_num, raw_scene_features.shape[1], raw_scene_features.shape[-1])
        flat_actions = actions.reshape(batch_size * proposal_num, action_steps, actions.shape[-1])

        future_steps = []
        for step in range(action_steps):
            pred_prefix = self.predictor(source, flat_actions[:, : step + 1])
            pred_step = pred_prefix[:, -self.tokens_per_step :]
            future_steps.append(pred_step)
            source = torch.cat([source, pred_step], dim=1)

        future = torch.cat(future_steps, dim=1)
        return future.reshape(batch_size, proposal_num, future.shape[1], future.shape[-1])

    def forward(
        self,
        traj_tokens: torch.Tensor,
        raw_scene_features: Optional[torch.Tensor],
        proposals: torch.Tensor,
    ) -> torch.Tensor:
        if raw_scene_features is None:
            return traj_tokens
        expected_context_tokens = self.context_steps * self.tokens_per_step
        if raw_scene_features.shape[1] != expected_context_tokens:
            raise ValueError(
                "Scene predictor raw feature token count mismatch: expected "
                f"{expected_context_tokens}, got {raw_scene_features.shape[1]}."
            )

        actions = self._proposal_actions(proposals, self.future_steps) # bs proposals T 2
        future_raw = self._rollout_future_raw(raw_scene_features, actions) 
        batch_size, proposal_num, future_tokens, _ = future_raw.shape
        future_scene = self.future_adapter(future_raw.reshape(batch_size * proposal_num, future_tokens, self.raw_dim))

        query = traj_tokens.reshape(batch_size * proposal_num, 1, self.d_model)
        cross_out, _ = self.future_cross_attn(query, future_scene, future_scene, need_weights=False)
        refined = self.future_norm(query + cross_out)
        refined = self.ffn_norm(refined + self.ffn(refined))
        refined = refined.reshape(batch_size, proposal_num, self.d_model)
        return refined
