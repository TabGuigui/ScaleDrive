from typing import Dict, Optional

import torch
import torch.nn as nn

from navsim.agents.scaledrive.utils import pylogger

from navsim.agents.scaledrive.layers.transformer import TransformerLayer
from navsim.agents.scaledrive.decoders.decoder_traj.ar import AutoregressiveTrajectoryDecoder
from navsim.agents.scaledrive.decoders.decoder_traj.scene_predictor import ActionScenePredictorRefiner


log = pylogger.get_pylogger(__name__)


class TrajectoryDecoder(nn.Module):
    def __init__(self, config, scene_predictor_raw_dim: Optional[int] = None):
        super().__init__()
        self._config = config
        self._poses_num = config.num_poses
        self._proposal_num = config.proposal_num
        self._use_diffusion = bool(getattr(config, "use_diffusion", False))
        self._use_scene_predictor = bool(getattr(config, "use_scene_predictor", False))

        self.init_feature = nn.Embedding(config.proposal_num, config.tf_d_model)

        self.trajectory_transformer = TransformerLayer(
            proj_drop=0.1,
            drop_path=0.2,
            config=config,
        )

        self.ar_decoders = nn.ModuleList(
            [AutoregressiveTrajectoryDecoder(config) for _ in range(config.ref_num + 1)]
        )
        self.scene_predictor_refiner = None
        if self._use_scene_predictor:
            if scene_predictor_raw_dim is None:
                raise ValueError("use_scene_predictor=True requires a V-JEPA video backbone with raw features.")
            self.scene_predictor_refiner = ActionScenePredictorRefiner(config, raw_dim=scene_predictor_raw_dim)


    def forward(
        self,
        ego_token: torch.Tensor,
        scene_features: torch.Tensor,
        ego_status_last: torch.Tensor,
        raw_scene_features: Optional[torch.Tensor] = None,
        targets: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:

        traj_tokens = ego_token + self.init_feature.weight[None]

        proposals = self.ar_decoders[0](traj_tokens, scene_features, ego_status_last)
        proposal_list = [proposals]

        token_list = self.trajectory_transformer(traj_tokens, scene_features)
        for i in range(self._config.ref_num):
            tokens = token_list[i]
            if self.scene_predictor_refiner is not None and i == (self._config.ref_num-1):
                tokens = self.scene_predictor_refiner(tokens, raw_scene_features, proposals.detach())
            proposals = self.ar_decoders[i + 1](tokens, scene_features, ego_status_last)
            proposal_list.append(proposals)

        output = {
            "proposals": proposal_list[-1],
            "proposal_list": proposal_list,
            "trajectory_selection_proposals": proposal_list[-1],
        }

        return output
