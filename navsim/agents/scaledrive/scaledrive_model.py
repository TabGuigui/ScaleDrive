from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from navsim.agents.scaledrive.utils import pylogger

from .decoders.decoder_score.score import ScoreDecoder
from .decoders.decoder_traj import DriveJEPAPolicyDecoder, TrajectoryDecoder
from .encoders.image.dinov2_lora import ImgEncoder
from .encoders.video.vjepa_video_encoder import VJEPAImgVideoEncoder


log = pylogger.get_pylogger(__name__)


CAMERA_CONFIG_KEYS: Tuple[str, ...] = (
    "cam_f0",
    "cam_l0",
    "cam_l1",
    "cam_l2",
    "cam_r0",
    "cam_r1",
    "cam_r2",
    "cam_b0",
)


class ScaleDriveModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self._config = config
        self.poses_num = config.num_poses
        self.state_size = 3
        self.embed_dims = self._config.tf_d_model
        self.b2d = config.b2d
        self._use_video_front = self._is_video_front_mode()
        self._use_vjepa_surround = bool(config.get("use_vjepa_surround", False))
        self._use_surround_scene_features = bool(
            config.get("use_surround_scene_features", True)
        )
        self._trajectory_decoder_type = str(
            config.get("trajectory_decoder_type", "ar")
        ).lower()
        self.num_cams = self._count_image_inputs(CAMERA_CONFIG_KEYS)
        self.num_lidar = 1 if len(self._config["lidar_pc"]) > 0 else 0

        self._build_scene_backbones(config)
        if self._trajectory_decoder_type == "drive_jepa_policy":
            # This policy owns its 8-D Drive-JEPA status projection.  Avoid an
            # unused trainable ScaleDrive status projection under DDP.
            self.hist_encoding = None
        elif self._config.full_history_status:
            self.hist_encoding = nn.Linear(11 * 4, config.tf_d_model)
        else:
            self.hist_encoding = nn.Linear(11, config.tf_d_model)

        scene_predictor_raw_dim = None
        needs_scene_predictor_raw = bool(getattr(config, "use_scene_predictor", False)) or bool(
            getattr(config, "use_scene_predictor_in_scorer", False)
        )
        if needs_scene_predictor_raw and hasattr(self, "camera_video_backbone"):
            scene_predictor_raw_dim = self.camera_video_backbone.raw_num_features
        if self._trajectory_decoder_type == "drive_jepa_policy":
            self.trajectory_decoder = DriveJEPAPolicyDecoder(config)
        else:
            self.trajectory_decoder = TrajectoryDecoder(config, scene_predictor_raw_dim=scene_predictor_raw_dim)
        self._use_diffusion = bool(getattr(config, "use_diffusion", False))
        self._skip_scorer_in_diff_only = bool(
            getattr(config, "train_diff_decoder_only", False)
        )
        self._use_scorer = bool(getattr(config, "use_scorer", True))
        if self._use_scorer:
            self.score_decoder = ScoreDecoder(config, scene_predictor_raw_dim=scene_predictor_raw_dim)
        else:
            self.score_decoder = None

        self._configure_trainable_parameters()

    def _is_video_front_mode(self) -> bool:
        image_backbone_config = self._config.get("image_backbone", {})
        input_mode = image_backbone_config.get("input_mode", "image")
        use_video = image_backbone_config.get("use_video", False)
        return input_mode == "video_front" or bool(use_video)

    def _count_image_inputs(self, keys: Tuple[str, ...]) -> int:
        if self._use_video_front:
            surround_keys = tuple(key for key in keys if key != "cam_f0")
            return self._count_enabled_sensors(surround_keys)
        return self._count_enabled_sensors(keys)
    
    def _count_enabled_sensors(self, keys: Tuple[str, ...]) -> int:
        return sum(1 for key in keys if len(self._config[key]) > 0)

    def _build_scene_backbones(self, config) -> None:
        if self.num_cams > 0 and not self._use_vjepa_surround:
            config_image_backbone = config["image_backbone"]
            config_image_backbone["image_size"] = config["image_size"]
            config_image_backbone["num_scene_tokens"] = config["num_scene_tokens"]
            config_image_backbone["tf_d_model"] = config["tf_d_model"]
            self.camera_image_backbone = ImgEncoder(config_image_backbone)
            self.image_scene_embeds = nn.Parameter(
                torch.randn(
                    1,
                    self.num_cams,
                    self._config.num_scene_tokens,
                    self.camera_image_backbone.num_features,
                )
                * 1e-6,
                requires_grad=True,
            )

        if self._use_video_front:
            config_wm_backbone = config["wm_backbone"]
            config_wm_backbone["num_scene_tokens"] = config["num_scene_tokens"]
            config_wm_backbone["tf_d_model"] = config["tf_d_model"]
            self.camera_video_backbone = VJEPAImgVideoEncoder(config_wm_backbone)

        if self.num_lidar > 0:
            config_lidar_backbone = config["lidar_backbone"]
            config_lidar_backbone["image_size"] = config["lidar_image_size"]
            config_lidar_backbone["num_scene_tokens"] = config["num_scene_tokens"]
            config_lidar_backbone["tf_d_model"] = config["tf_d_model"]
            self.lidar_backbone = ImgEncoder(config_lidar_backbone)
            lidar_num_features = getattr(
                self,
                "image_backbone",
                self.lidar_backbone,
            ).num_features
            self.lidar_scene_embeds = nn.Parameter(
                torch.randn(
                    1,
                    self.num_lidar,
                    self._config.num_scene_tokens,
                    lidar_num_features,
                )
                * 1e-6,
                requires_grad=True,
            )

    def _configure_trainable_parameters(self) -> None:
        if not bool(getattr(self._config, "train_diff_decoder_only", False)):
            return
        if not self._use_diffusion:
            log.warning(
                "train_diff_decoder_only=True but diffusion decoder is disabled; skip freeze."
            )
            return

        for p in self.parameters():
            p.requires_grad = False

        for p in self.trajectory_decoder.diffusion_decoders.parameters():
            p.requires_grad = True

    def _encode_scene(
        self,
        features: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        ego_status_last = features["ego_status"][:, -1]
        if self._config.full_history_status:
            ego_status = features["ego_status"].flatten(-2)
        else:
            ego_status = ego_status_last
        log.debug(f"Ego Status - {ego_status.shape}")

        batch_size = ego_status.shape[0]
        if self.hist_encoding is None:
            ego_token = ego_status.new_zeros((batch_size, 1, self.embed_dims))
        else:
            ego_token = self.hist_encoding(ego_status)[:, None]
        log.debug(f"Ego features - {ego_token.shape}")

        scene_features: List[torch.Tensor] = []
        raw_scene_features = None

        # The temporal front camera is independent of the number of enabled
        # surround cameras.  Keeping this outside the ``num_cams`` gate also
        # makes a true front-only policy possible.
        if self._use_video_front and "video" in features:
            video = features["video"]
            if bool(getattr(self._config, "use_scene_predictor", False)) or bool(
                getattr(self._config, "use_scene_predictor_in_scorer", False)
            ):
                video_scene_tokens, raw_scene_features = self.camera_video_backbone(
                    video, return_raw=True
                )
            else:
                video_scene_tokens = self.camera_video_backbone(video)
            log.debug(f"Backbone video - {video_scene_tokens.shape}")
            scene_features.append(video_scene_tokens)

        if (
            self.num_cams > 0
            and self._use_surround_scene_features
            and "image" in features
        ):
            image = features["image"]
            if self._use_vjepa_surround: # surround jepa
                surround_video = image.unsqueeze(2).repeat(1, 1, 2, 1, 1, 1)
                image_scene_tokens = self.camera_video_backbone(surround_video)
            else:
                image_scene_tokens = self.camera_image_backbone(
                    image,
                    self.image_scene_embeds.repeat(batch_size, 1, 1, 1),
                )
            log.debug(f"Backbone image - {image_scene_tokens.shape}")
            scene_features.append(image_scene_tokens) # 8 48 256


        if self.num_lidar > 0:
            img = features["lidar_feature"]
            scene_tokens = self.lidar_scene_embeds.repeat(batch_size, 1, 1, 1)
            lidar_scene_tokens = self.lidar_backbone(img, scene_tokens)
            log.debug(f"Backbone lidar - {lidar_scene_tokens.shape}")
            scene_features.append(lidar_scene_tokens)

        if not scene_features:
            raise ValueError("No scene features were produced by the configured sensors.")
        encoded_scene = torch.cat(scene_features, dim=1)

        return {
            "ego_status_last": ego_status_last,
            "ego_status": ego_status,
            "ego_token": ego_token,
            "scene_features": encoded_scene,
            "raw_scene_features": raw_scene_features, # for future predictor
        }


    def forward(
        self,
        features: Dict[str, torch.Tensor],
        targets: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        encoded_features = self._encode_scene(features)
        output = self.trajectory_decoder(
            ego_token=encoded_features["ego_token"],
            scene_features=encoded_features["scene_features"],
            ego_status_last=encoded_features["ego_status_last"],
            raw_scene_features=encoded_features["raw_scene_features"],
            targets=targets,
        )

        selection_proposals = output.pop("trajectory_selection_proposals")

        if self.score_decoder is not None:
            score_output = self.score_decoder(
                proposals=output["proposals"],
                scene_features=encoded_features["scene_features"],
                ego_token=encoded_features["ego_token"],
                raw_scene_features=encoded_features["raw_scene_features"],
            )
            output.update(score_output)

            pdm_score = score_output["pdm_score"]
            selected_idx = torch.argmax(pdm_score, dim=1)
            output["trajectory"] = selection_proposals[
                torch.arange(pdm_score.shape[0], device=pdm_score.device),
                selected_idx,
            ]
        else:
            # No scorer: pick the (single) proposal directly.
            output["trajectory"] = selection_proposals[:, 0]

        return output
