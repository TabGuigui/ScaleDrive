from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


SURROUND_CAMERA_CONFIG_KEYS = (
    "cam_b0",
    "cam_l0",
    "cam_l1",
    "cam_l2",
    "cam_r0",
    "cam_r1",
    "cam_r2",
)


class DriveJEPAPolicyDecoder(nn.Module):
    """Scorer-free, single-trajectory Drive-JEPA-style policy decoder."""

    def __init__(self, config) -> None:
        super().__init__()
        self._num_poses = int(config.num_poses)
        proposal_num = int(config.proposal_num)
        if proposal_num != 1:
            raise ValueError(
                "Drive-JEPA perception-free policy is single-modal and requires "
                f"proposal_num=1, got {proposal_num}."
            )
        self._d_model = int(config.tf_d_model)
        self._d_ffn = int(config.tf_d_ffn)

        policy_config = config.get("drive_jepa_policy", {})
        self._num_encoder_layers = int(policy_config.get("num_encoder_layers", 3))
        self._num_decoder_layers = int(policy_config.get("num_decoder_layers", 3))
        self._num_heads = int(policy_config.get("num_heads", 8))
        self._dropout = float(policy_config.get("dropout", 0.0))
        self._pool_size = int(policy_config.get("pool_size", 2))
        self._use_front_cross_attention = bool(
            policy_config.get("use_front_cross_attention", False)
        )
        self._front_cross_attention_gate_init = float(
            policy_config.get("front_cross_attention_gate_init", 0.1)
        )
        self._use_status_film = bool(policy_config.get("use_status_film", False))
        self._status_film_hidden_dim = int(
            policy_config.get("status_film_hidden_dim", self._d_model)
        )
        if self._use_status_film and self._status_film_hidden_dim <= 0:
            raise ValueError(
                "Drive-JEPA status_film_hidden_dim must be positive, got "
                f"{self._status_film_hidden_dim}."
            )

        wm_config = config["wm_backbone"]
        frames_per_clip = int(wm_config["frames_per_clip"])
        tubelet_size = int(wm_config["tubelet_size"])
        patch_size = int(wm_config["patch_size"])

        # ``feature_builder`` emits the surround images in this exact order.
        # Each image is repeated to a two-frame clip before entering V-JEPA.
        self._surround_camera_names = tuple(
            camera_name
            for camera_name in SURROUND_CAMERA_CONFIG_KEYS
            if len(config.get(camera_name, [])) > 0
        )
        self._num_surround_cameras = len(self._surround_camera_names)
        surround_frames_per_clip = int(
            policy_config.get("surround_frames_per_clip", 2)
        )

        if self._num_surround_cameras > 0 and not bool(
            config.get("use_vjepa_surround", False)
        ):
            raise ValueError(
                "Drive-JEPA policy requires use_vjepa_surround=true when "
                "surround cameras are enabled."
            )
        if len(config.get("lidar_pc", [])) > 0:
            raise ValueError(
                "Drive-JEPA policy currently supports the original camera inputs "
                "but not lidar scene tokens."
            )

        video_size = config["video_size"]
        video_width, video_height = int(video_size[0]), int(video_size[1])

        if frames_per_clip % tubelet_size != 0:
            raise ValueError(
                "Drive-JEPA policy requires frames_per_clip to be divisible by "
                f"tubelet_size, got {frames_per_clip} and {tubelet_size}."
            )
        if (
            self._num_surround_cameras > 0
            and surround_frames_per_clip % tubelet_size != 0
        ):
            raise ValueError(
                "Drive-JEPA policy requires surround_frames_per_clip to be "
                "divisible by tubelet_size, got "
                f"{surround_frames_per_clip} and {tubelet_size}."
            )
        if video_height % patch_size != 0 or video_width % patch_size != 0:
            raise ValueError(
                "Drive-JEPA policy requires video_size to be divisible by patch_size, "
                f"got {(video_width, video_height)} and {patch_size}."
            )

        self._front_time_grid = frames_per_clip // tubelet_size
        self._surround_time_grid = surround_frames_per_clip // tubelet_size
        self._height_grid = video_height // patch_size
        self._width_grid = video_width // patch_size

        if (
            self._height_grid % self._pool_size != 0
            or self._width_grid % self._pool_size != 0
        ):
            raise ValueError(
                "Drive-JEPA policy requires the V-JEPA spatial token grid to be "
                f"divisible by pool_size, got {(self._height_grid, self._width_grid)} "
                f"and {self._pool_size}."
            )

        self._front_token_count = (
            self._front_time_grid * self._height_grid * self._width_grid
        )
        self._surround_token_count_per_camera = (
            self._surround_time_grid * self._height_grid * self._width_grid
        )
        self._expected_visual_token_count = (
            self._front_token_count
            + self._num_surround_cameras * self._surround_token_count_per_camera
        )
        pooled_height = self._height_grid // self._pool_size
        pooled_width = self._width_grid // self._pool_size
        self._pooled_front_token_count = (
            self._front_time_grid * pooled_height * pooled_width
        )
        self._pooled_surround_token_count_per_camera = (
            self._surround_time_grid * pooled_height * pooled_width
        )
        self._pooled_visual_token_count = (
            self._pooled_front_token_count
            + self._num_surround_cameras
            * self._pooled_surround_token_count_per_camera
        )

        derived_num_keyval = self._pooled_visual_token_count + 1
        self._num_keyval = int(policy_config.get("num_keyval", derived_num_keyval))
        if self._num_keyval != derived_num_keyval:
            raise ValueError(
                "Drive-JEPA num_keyval must equal pooled visual tokens plus one status "
                f"token, got configured={self._num_keyval}, expected={derived_num_keyval}."
            )

        # Drive-JEPA uses command (4), velocity (2), and acceleration (2).
        self.status_encoding = nn.Linear(8, self._d_model)
        self.keyval_embedding = nn.Embedding(self._num_keyval, self._d_model)
        self.query_embedding = nn.Embedding(self._num_poses, self._d_model)

        self.transformer = nn.Transformer(
            d_model=self._d_model,
            nhead=self._num_heads,
            num_encoder_layers=self._num_encoder_layers,
            num_decoder_layers=self._num_decoder_layers,
            dim_feedforward=self._d_ffn,
            dropout=self._dropout,
            batch_first=True,
        )
        if self._use_front_cross_attention:
            # The encoder output remains the query sequence.  The pooled front
            # tokens saved before the policy encoder provide a dedicated K/V
            # source, explicitly biasing the global memory toward the temporal
            # front-camera features without changing its token count.
            self.front_cross_query_norm = nn.LayerNorm(self._d_model)
            self.front_cross_keyval_norm = nn.LayerNorm(self._d_model)
            self.front_cross_attention = nn.MultiheadAttention(
                embed_dim=self._d_model,
                num_heads=self._num_heads,
                dropout=self._dropout,
                batch_first=True,
            )
            self.front_cross_gate = nn.Parameter(
                torch.tensor(self._front_cross_attention_gate_init)
            )
        if self._use_status_film:
            # Preserve the encoder-side status token and add a second, direct
            # conditioning path after the decoder.  Zero-initializing the last
            # layer makes this branch an exact identity at initialization:
            # gamma=beta=0 -> conditioned_query=query_output.
            self.status_film = nn.Sequential(
                nn.Linear(self._d_model, self._status_film_hidden_dim),
                nn.ReLU(),
                nn.Linear(self._status_film_hidden_dim, 2 * self._d_model),
            )
            nn.init.zeros_(self.status_film[-1].weight)
            nn.init.zeros_(self.status_film[-1].bias)
        self.trajectory_head = nn.Sequential(
            nn.Linear(self._d_model, self._d_ffn),
            nn.ReLU(),
            nn.Linear(self._d_ffn, 3),
        )

    def _pool_token_grid(
        self,
        tokens: torch.Tensor,
        time_grid: int,
    ) -> torch.Tensor:
        batch_size = tokens.shape[0]
        tokens = tokens.reshape(
            batch_size,
            time_grid,
            self._height_grid,
            self._width_grid,
            self._d_model,
        )
        tokens = tokens.permute(0, 1, 4, 2, 3).reshape(
            batch_size * time_grid,
            self._d_model,
            self._height_grid,
            self._width_grid,
        )
        tokens = F.avg_pool2d(
            tokens,
            kernel_size=self._pool_size,
            stride=self._pool_size,
        )
        tokens = tokens.flatten(2).transpose(1, 2)
        return tokens.reshape(
            batch_size,
            time_grid
            * (self._height_grid // self._pool_size)
            * (self._width_grid // self._pool_size),
            self._d_model,
        )

    def _pool_scene_tokens(self, scene_features: torch.Tensor) -> torch.Tensor:
        batch_size, token_count, channel = scene_features.shape
        if channel != self._d_model:
            raise ValueError(
                "Drive-JEPA policy received an unexpected scene feature dimension: "
                f"got {channel}, expected {self._d_model}."
            )
        if token_count != self._expected_visual_token_count:
            raise ValueError(
                "Drive-JEPA policy received an unexpected visual-token layout: "
                f"got {token_count} tokens, expected "
                f"{self._expected_visual_token_count} "
                f"(front={self._front_token_count}, "
                f"surround={self._num_surround_cameras}x"
                f"{self._surround_token_count_per_camera}, "
                f"cameras={self._surround_camera_names})."
            )

        front_tokens = scene_features[:, : self._front_token_count]
        pooled_front = self._pool_token_grid(
            front_tokens,
            self._front_time_grid,
        )
        if self._num_surround_cameras == 0:
            return pooled_front

        surround_tokens = scene_features[:, self._front_token_count :]
        surround_tokens = surround_tokens.reshape(
            batch_size * self._num_surround_cameras,
            self._surround_token_count_per_camera,
            self._d_model,
        )
        pooled_surround = self._pool_token_grid(
            surround_tokens,
            self._surround_time_grid,
        )
        pooled_surround = pooled_surround.reshape(
            batch_size,
            self._num_surround_cameras
            * self._pooled_surround_token_count_per_camera,
            self._d_model,
        )
        return torch.cat([pooled_front, pooled_surround], dim=1)

    @staticmethod
    def _drive_jepa_status(ego_status_last: torch.Tensor) -> torch.Tensor:
        if ego_status_last.shape[-1] != 11:
            raise ValueError(
                "Drive-JEPA policy expects ScaleDrive ego status with 11 values "
                f"[pose(3), velocity(2), acceleration(2), command(4)], got "
                f"{ego_status_last.shape[-1]}."
            )
        return torch.cat(
            [
                ego_status_last[:, 7:11],
                ego_status_last[:, 3:5],
                ego_status_last[:, 5:7],
            ],
            dim=-1,
        )

    def forward(
        self,
        ego_token: torch.Tensor,
        scene_features: torch.Tensor,
        ego_status_last: torch.Tensor,
        raw_scene_features: Optional[torch.Tensor] = None,
        targets: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        del ego_token, raw_scene_features, targets

        visual_tokens = self._pool_scene_tokens(scene_features)
        status = self._drive_jepa_status(ego_status_last)
        status_token = self.status_encoding(status).unsqueeze(1)

        keyval = torch.cat([visual_tokens, status_token], dim=1)
        keyval = keyval + self.keyval_embedding.weight.unsqueeze(0)

        batch_size = keyval.shape[0]
        queries = self.query_embedding.weight.unsqueeze(0).expand(batch_size, -1, -1)
        if self._use_front_cross_attention:
            # Keep the encoder-input front block as a pure front-camera K/V
            # source.  It already contains the learned key/value position
            # embedding, but has not yet mixed with surround or status tokens
            # inside the policy encoder.
            front_source = keyval[:, : self._pooled_front_token_count]
            memory = self.transformer.encoder(keyval)

            front_keyval = self.front_cross_keyval_norm(front_source)
            front_delta, _ = self.front_cross_attention(
                query=self.front_cross_query_norm(memory),
                key=front_keyval,
                value=front_keyval,
                need_weights=False,
            )
            memory = memory + self.front_cross_gate * front_delta
            query_output = self.transformer.decoder(tgt=queries, memory=memory)
        else:
            query_output = self.transformer(src=keyval, tgt=queries)

        if self._use_status_film:
            gamma, beta = self.status_film(status_token.squeeze(1)).chunk(2, dim=-1)
            query_output = (
                (1.0 + gamma.unsqueeze(1)) * query_output
                + beta.unsqueeze(1)
            )

        raw_trajectory = self.trajectory_head(query_output)
        trajectory = torch.cat(
            [
                raw_trajectory[..., :2],
                torch.tanh(raw_trajectory[..., 2:3]) * torch.pi,
            ],
            dim=-1,
        )
        proposals = trajectory.unsqueeze(1)

        return {
            "proposals": proposals,
            "proposal_list": [proposals],
            "trajectory_selection_proposals": proposals,
        }
