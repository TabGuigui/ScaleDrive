from typing import Optional, Tuple

import torch
import torch.nn as nn
from navsim.agents.scaledrive.utils.utils import (
    _ARCrossFFNBlock,
    SinCosTimePosEmb,
    StateEmbed,
    bicycle_integrate_xyh_v,
)


class AutoregressiveTrajectoryDecoder(nn.Module):
    """
    Latent-autoregressive trajectory head.

    Instead of expanding one static proposal token to all steps, this head keeps
    a per-proposal latent state h_t. Each step predicts motion using h_t,
    previous rollout state, and scene features, then updates h_t -> h_{t+1}.
    """

    def __init__(self, config) -> None:
        super().__init__()
        self._num_poses = int(config.num_poses)
        self._proposal_num = int(config.proposal_num)
        self._d_model = int(config.tf_d_model)
        self._d_ffn = int(config.tf_d_ffn)
        self._one_token_per_traj = bool(getattr(config, "one_token_per_traj", False))

        self._tf_num_head = int(getattr(config, "tf_num_head", 8))
        cfg_dropout = float(getattr(config, "tf_dropout", 0.0))
        self._tf_dropout = cfg_dropout if cfg_dropout > 0.0 else 0.1

        self._ar_num_layers = int(getattr(config, "ar_decoder_num_layers", 1))
        if self._ar_num_layers < 1:
            raise ValueError(f"ar_decoder_num_layers must be >= 1, got {self._ar_num_layers}")

        self._use_mode_self_attn = bool(
            getattr(config, "ar_use_mode_self_attention", False)
        )
        self._use_bicycle = bool(getattr(config, "ar_use_bicycle_kinematics", False))
        self._bicycle_dt = float(getattr(config, "ar_bicycle_dt", 0.5))

        self.time_pos = SinCosTimePosEmb(dim=self._d_model)
        self.time_mlp = nn.Sequential(
            nn.Linear(self._d_model, self._d_model),
            nn.SiLU(),
            nn.Linear(self._d_model, self._d_model),
        )
        self.state_embed = StateEmbed(self._d_model, xy_scale=1.0)

        if self._ar_num_layers == 1:
            if self._use_mode_self_attn:
                self.mode_self_attn = nn.MultiheadAttention(
                    self._d_model,
                    self._tf_num_head,
                    dropout=self._tf_dropout,
                    batch_first=True,
                )
                self.mode_self_norm = nn.LayerNorm(self._d_model)
            else:
                self.mode_self_attn = None
                self.mode_self_norm = None
            self.cross_attn = nn.MultiheadAttention(
                self._d_model,
                self._tf_num_head,
                dropout=self._tf_dropout,
                batch_first=True,
            )
            self.cross_norm = nn.LayerNorm(self._d_model)
            self.ffn = nn.Sequential(
                nn.Linear(self._d_model, self._d_ffn),
                nn.GELU(),
                nn.Dropout(self._tf_dropout),
                nn.Linear(self._d_ffn, self._d_model),
            )
            self.ffn_norm = nn.LayerNorm(self._d_model)
            self.ar_stacked = None
        else:
            self.mode_self_attn = None
            self.mode_self_norm = None
            self.cross_attn = None
            self.cross_norm = None
            self.ffn = None
            self.ffn_norm = None
            self.ar_stacked = nn.ModuleList(
                [
                    _ARCrossFFNBlock(
                        self._d_model,
                        self._d_ffn,
                        self._tf_num_head,
                        self._tf_dropout,
                        use_mode_self_attn=self._use_mode_self_attn,
                    )
                    for _ in range(self._ar_num_layers)
                ]
            )

        self.hidden_update = nn.GRUCell(self._d_model, self._d_model)
        self.hidden_norm = nn.LayerNorm(self._d_model)

        motion_out_dim = 2 if self._use_bicycle else 3
        self.delta_head = nn.Sequential(
            nn.Linear(self._d_model, self._d_model),
            nn.GELU(),
            nn.Linear(self._d_model, motion_out_dim),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.delta_head[-1].weight, gain=0.01)
        nn.init.constant_(self.delta_head[-1].bias, 0.0)

    def _init_hidden(self, traj_tokens: torch.Tensor) -> torch.Tensor:
        batch_size, token_count, channel = traj_tokens.shape
        if self._one_token_per_traj:
            if token_count != self._proposal_num:
                raise ValueError(
                    f"Expected {self._proposal_num} proposal tokens, got {token_count}"
                )
            return traj_tokens

        expected_tokens = self._proposal_num * self._num_poses
        if token_count != expected_tokens:
            raise ValueError(
                f"Expected {expected_tokens} trajectory tokens, got {token_count}"
            )
        tokens = traj_tokens.reshape(batch_size, self._proposal_num, self._num_poses, channel)
        return tokens.mean(dim=2)

    def _run_step_blocks(self, query_t: torch.Tensor, scene_features: torch.Tensor) -> torch.Tensor:
        if self._ar_num_layers == 1:
            if self.mode_self_attn is not None:
                mode_out, _ = self.mode_self_attn(query_t, query_t, query_t)
                query_t = self.mode_self_norm(query_t + mode_out)
            cross_out, _ = self.cross_attn(query_t, scene_features, scene_features)
            query_t = self.cross_norm(query_t + cross_out)
            query_t = self.ffn_norm(query_t + self.ffn(query_t))
        else:
            for block in self.ar_stacked:
                query_t = block(query_t, scene_features)
        return query_t

    def _update_hidden(self, traj_tokens: torch.Tensor, query_t: torch.Tensor) -> torch.Tensor:
        batch_size, proposal_num, _ = traj_tokens.shape
        next_hidden = self.hidden_update(
            query_t.reshape(batch_size * proposal_num, self._d_model),
            traj_tokens.reshape(batch_size * proposal_num, self._d_model),
        )
        next_hidden = next_hidden.reshape(batch_size, proposal_num, self._d_model)
        return self.hidden_norm(next_hidden)

    def forward(
        self,
        traj_tokens: torch.Tensor,
        scene_features: torch.Tensor,
        ego_status_last: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        traj_tokens = self._init_hidden(traj_tokens)
        batch_size, proposal_num, _ = traj_tokens.shape
        device = traj_tokens.device
        dtype = traj_tokens.dtype

        prev_xyh = torch.zeros(batch_size, proposal_num, 3, device=device, dtype=dtype)

        if ego_status_last is not None:
            vxvy = ego_status_last[:, 3:5].to(device=device, dtype=dtype)
            v0 = torch.linalg.norm(vxvy, dim=-1).clamp(min=1e-4)
        else:
            v0 = torch.zeros(batch_size, device=device, dtype=dtype) + 1e-4
        prev_v = v0[:, None].expand(-1, proposal_num).contiguous()

        time_steps = torch.arange(self._num_poses, device=device, dtype=torch.long)
        time_emb_all = self.time_mlp(self.time_pos(time_steps))

        states_list = []
        for t in range(self._num_poses):
            query_t = traj_tokens + time_emb_all[t].view(1, 1, self._d_model)
            query_t = query_t + self.state_embed(prev_xyh.detach())
            query_t = self._run_step_blocks(query_t, scene_features)
            raw = self.delta_head(query_t).clamp(min=-1e2, max=1e2)

            accel_t = raw[..., 0]
            yaw_rate_t = raw[..., 1]
            state_t, prev_v = bicycle_integrate_xyh_v(
                prev_xyh, prev_v, accel_t, yaw_rate_t, self._bicycle_dt
            )

            states_list.append(state_t)
            traj_tokens = self._update_hidden(traj_tokens, query_t)
            prev_xyh = state_t

        return torch.stack(states_list, dim=2)
