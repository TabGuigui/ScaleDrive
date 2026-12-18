from typing import Any, List, Dict, Union, Optional

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import os
from pathlib import Path
import pickle
import time
from datetime import datetime

from .builders.feature_builder import ScaleDriveFeatureBuilder
from .builders.target_builder import ScaleDriveTargetBuilder
from .scaledrive_model import ScaleDriveModel
from navsim.agents.abstract_agent import AbstractAgent
from pytorch_lightning.callbacks import ModelCheckpoint, ProgressBar, LearningRateMonitor
from navsim.common.dataloader import MetricCacheLoader
from navsim.common.dataclasses import SensorConfig
from omegaconf import OmegaConf
import math

class LitProgressBar(ProgressBar):

    def __init__(self, log_every_n_steps: int = 100):
        super().__init__()  # don't forget this :)
        self.enable = True
        self.log_every_n_steps = log_every_n_steps
        self._train_epoch_start_t = None
        self._val_epoch_start_t = None

    def disable(self):
        self.enable = False

    @staticmethod
    def _is_rank_zero(trainer) -> bool:
        # Lightning provides is_global_zero in most versions
        if hasattr(trainer, "is_global_zero"):
            try:
                return bool(trainer.is_global_zero)
            except Exception:
                pass
        for attr in ("global_rank", "local_rank", "node_rank"):
            if hasattr(trainer, attr):
                try:
                    return int(getattr(trainer, attr)) == 0
                except Exception:
                    continue
        return True

    @staticmethod
    def _fmt_duration(seconds: float) -> str:
        seconds_i = max(0, int(seconds))
        h = seconds_i // 3600
        m = (seconds_i % 3600) // 60
        s = seconds_i % 60
        if h > 0:
            return f"{h}h{m:02d}m{s:02d}s"
        if m > 0:
            return f"{m}m{s:02d}s"
        return f"{s}s"

    @staticmethod
    def _now_ts() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        self._train_epoch_start_t = time.monotonic()
        return super().on_train_epoch_start(trainer, pl_module)

    def on_validation_epoch_start(self, trainer, pl_module) -> None:
        self._val_epoch_start_t = time.monotonic()
        return super().on_validation_epoch_start(trainer, pl_module)

    def _format_line(self, phase: str, epoch: int, batch_idx: int, total_batches: int, start_t) -> str:
        elapsed_s = None
        eta_s = None
        if start_t is not None and batch_idx >= 0:
            elapsed_s = time.monotonic() - start_t
            done = max(1, batch_idx + 1)
            remain = max(0, total_batches - done)
            eta_s = (elapsed_s / done) * remain

        parts = [f"[{self._now_ts()}] Epoch {epoch} - {phase} {batch_idx} / {total_batches}"]
        if elapsed_s is not None:
            parts.append(f"elapsed {self._fmt_duration(elapsed_s)}")
        if eta_s is not None:
            parts.append(f"ETA {self._fmt_duration(eta_s)}")
        return " - ".join(parts)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        if not self._is_rank_zero(trainer):
            return
        if batch_idx % self.log_every_n_steps == 0:
            total = int(getattr(self, "total_train_batches", None) or getattr(trainer, "num_training_batches", 0) or 0)
            total = total if total > 0 else (batch_idx + 1)
            prefix = self._format_line("train", trainer.current_epoch, batch_idx, total, self._train_epoch_start_t)
            print(f"{prefix} - {self.get_metrics(trainer, pl_module)}")

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        super().on_validation_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        if not self._is_rank_zero(trainer):
            return
        if batch_idx % self.log_every_n_steps == 0:
            total = int(getattr(self, "total_val_batches", None) or 0)
            if total <= 0:
                total = batch_idx + 1
            prefix = self._format_line("val", trainer.current_epoch, batch_idx, total, self._val_epoch_start_t)
            print(f"{prefix} - {self.get_metrics(trainer, pl_module)}")

    def on_train_epoch_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        super().on_train_epoch_end(self, pl_module)
        if not self._is_rank_zero(trainer):
            return
        metrics = self.get_metrics(trainer, pl_module)
        train_metrics = dict()
        val_metrics = dict()
        other_metrics = dict()
        for k,v in metrics.items():
            if "train/" in k:
                train_metrics[k]=v
            elif "val/" in k:
                val_metrics[k]=v
            else:
                other_metrics[k]=v
        print(f"\n[{self._now_ts()}] ###########  Epoch {trainer.current_epoch} ##########")
        for k,v in train_metrics.items():
            print(f"{k},{v:.3f}")
        for k,v in val_metrics.items():
            print(f"{k},{v:.3f}")
        for k,v in other_metrics.items():
            print(f"{k},{v:.3f}")
        print(f"###########\n")

class ScaleDriveAgent(AbstractAgent):
    def __init__(
            self,
            config,
            lr_args: dict,
            checkpoint_path: str = None,
            loss: nn.Module = None,
            progress_bar: bool = True,
            console_log_every_n_steps: int = 100,
            scheduler_args: dict = None,
            batch_size: int = 64,
            num_gpus: int = 1,
    ):
        super().__init__()
        self._config = config
        self._lr_args = lr_args
        self._checkpoint_path = checkpoint_path
        self.progress_bar = progress_bar
        self.console_log_every_n_steps = console_log_every_n_steps
        self.scheduler_args = scheduler_args
        self.batch_size = batch_size
        self.num_gpus = num_gpus


        cache_data=False

        if not cache_data:
            self._scaledrive_model = ScaleDriveModel(config)

        if not cache_data: # only for training
            self.bce_logit_loss = nn.BCEWithLogitsLoss()
            self.b2d = config.b2d

            self.ray=True

            if self.ray:
                from navsim.planning.utils.multithreading.worker_ray_no_torch import RayDistributedNoTorch
                from nuplan.planning.utils.multithreading.worker_utils import worker_map
                self.worker = RayDistributedNoTorch(threads_per_node=48, log_to_driver=False)
                self.worker_map=worker_map

            from .utils.pdm_score import get_scores

            metric_cache_root = Path(os.getenv("NAVSIM_METRIC_CACHE_ROOT"))
            metric_cache = MetricCacheLoader(metric_cache_root / "navtrain_metric_cache")
            try:
                metric_cache_synthetic_0 = MetricCacheLoader(metric_cache_root / "train_metric_synthetic_reaction_pdm_v1.0-0")
                metric_cache_synthetic_1 = MetricCacheLoader(metric_cache_root / "train_metric_synthetic_reaction_pdm_v1.0-1")
                metric_cache_synthetic_2 = MetricCacheLoader(metric_cache_root / "train_metric_synthetic_reaction_pdm_v1.0-2")
                metric_cache_synthetic_3 = MetricCacheLoader(metric_cache_root / "train_metric_synthetic_reaction_pdm_v1.0-3")
                metric_cache_synthetic_4 = MetricCacheLoader(metric_cache_root / "train_metric_synthetic_reaction_pdm_v1.0-4")

                self.train_metric_cache_paths_synthetic = metric_cache_synthetic_0.metric_cache_paths
                self.train_metric_cache_paths_synthetic.update(metric_cache_synthetic_0.metric_cache_paths)
                self.train_metric_cache_paths_synthetic.update(metric_cache_synthetic_1.metric_cache_paths)
                self.train_metric_cache_paths_synthetic.update(metric_cache_synthetic_2.metric_cache_paths)
                self.train_metric_cache_paths_synthetic.update(metric_cache_synthetic_3.metric_cache_paths)
                self.train_metric_cache_paths_synthetic.update(metric_cache_synthetic_4.metric_cache_paths)

                self.test_metric_cache_paths_synthetic = self.train_metric_cache_paths_synthetic
            except:
                self.test_metric_cache_paths_synthetic = self.train_metric_cache_paths_synthetic = None

            self.test_metric_cache_paths_synthetic = self.train_metric_cache_paths_synthetic
            self.train_metric_cache_paths = metric_cache.metric_cache_paths
            self.test_metric_cache_paths = metric_cache.metric_cache_paths

            self.get_scores = get_scores

            self.loss = loss
            
    def name(self) -> str:
        """Inherited, see superclass."""
        return self.__class__.__name__

    def initialize(self) -> None:
        """Inherited, see superclass."""

        if self._checkpoint_path:
            print(f"[ScaleDriveAgent] Pretrained checkpoint requested: {self._checkpoint_path}")
            if torch.cuda.is_available():
                state_dict: Dict[str, Any] = torch.load(self._checkpoint_path)["state_dict"]
            else:
                state_dict: Dict[str, Any] = torch.load(self._checkpoint_path, map_location=torch.device("cpu"))[
                    "state_dict"]
            remapped_state_dict = {
                k.replace("agent._scaledrive_model", "_scaledrive_model"): v for k, v in state_dict.items()
            }
            incompatible = self.load_state_dict(remapped_state_dict, strict=False)
            loaded_key_count = len(remapped_state_dict) - len(incompatible.unexpected_keys)
            print(
                "[ScaleDriveAgent] Pretrained load summary: "
                f"loaded={loaded_key_count}, missing={len(incompatible.missing_keys)}, "
                f"unexpected={len(incompatible.unexpected_keys)}"
            )
            if incompatible.missing_keys:
                print(
                    "[ScaleDriveAgent] First missing keys: "
                    + ", ".join(incompatible.missing_keys[:8])
                )
            if incompatible.unexpected_keys:
                print(
                    "[ScaleDriveAgent] First unexpected keys: "
                    + ", ".join(incompatible.unexpected_keys[:8])
                )

    def get_sensor_config(self) :
        """Inherited, see superclass."""
        return SensorConfig(
            cam_f0=OmegaConf.to_object(self._config["cam_f0"]),
            cam_l0=OmegaConf.to_object(self._config["cam_l0"]),
            cam_l1=OmegaConf.to_object(self._config["cam_l1"]),
            cam_l2=OmegaConf.to_object(self._config["cam_l2"]),
            cam_r0=OmegaConf.to_object(self._config["cam_r0"]),
            cam_r1=OmegaConf.to_object(self._config["cam_r1"]),
            cam_r2=OmegaConf.to_object(self._config["cam_r2"]),
            cam_b0=OmegaConf.to_object(self._config["cam_b0"]),
            lidar_pc=OmegaConf.to_object(self._config["lidar_pc"]),
        )
    
    def get_target_builders(self) :
        return [ScaleDriveTargetBuilder(config=self._config)]

    def get_feature_builders(self) :
        return [ScaleDriveFeatureBuilder(config=self._config)]

    def forward(self, features: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return self._scaledrive_model(features, targets)

    def compute_score(self, targets, proposals, test=True):
        if self.training:
            metric_cache_paths = self.train_metric_cache_paths
            metric_cache_paths_synthetic = self.train_metric_cache_paths_synthetic
        else:
            metric_cache_paths = self.test_metric_cache_paths
            metric_cache_paths_synthetic = self.test_metric_cache_paths_synthetic

        target_trajectory = targets["trajectory"]
        proposals = proposals.detach()
        if not torch.isfinite(proposals).all():
            finite_values = proposals[torch.isfinite(proposals)]
            if finite_values.numel() > 0:
                finite_min = finite_values.min().item()
                finite_max = finite_values.max().item()
            else:
                finite_min = float("nan")
                finite_max = float("nan")
            print(
                "[PDM score] non-finite proposals before Ray: "
                f"shape={tuple(proposals.shape)}, "
                f"finite={torch.isfinite(proposals).sum().item()}/{proposals.numel()}, "
                f"finite_min={finite_min:.6f}, finite_max={finite_max:.6f}",
                flush=True,
            )

        data_points = [
            {
                "token": metric_cache_paths[token] if token in metric_cache_paths else metric_cache_paths_synthetic[token],
                "poses": poses,
                "test": test
            }
            for token, poses in zip(targets["token"], proposals.cpu().numpy())
        ]

        if self.ray:
            all_res = self.worker_map(self.worker, self.get_scores, data_points)
        else:
            all_res = self.get_scores(data_points)

        target_scores = torch.FloatTensor(np.stack([res[0] for res in all_res])).to(proposals.device)

        final_scores = target_scores[:, :, -1]

        best_scores = torch.amax(final_scores, dim=-1)

        if test:
            l2_2s = torch.linalg.norm(proposals[:, 0] - target_trajectory, dim=-1)[:, :4]

            return final_scores[:, 0].mean(), best_scores.mean(), final_scores, l2_2s.mean(), target_scores[:, 0]
        else:
            key_agent_corners = torch.FloatTensor(np.stack([res[1] for res in all_res])).to(proposals.device)

            key_agent_labels = torch.BoolTensor(np.stack([res[2] for res in all_res])).to(proposals.device)

            all_ego_areas = torch.BoolTensor(np.stack([res[3] for res in all_res])).to(proposals.device)

            return final_scores, best_scores, target_scores, key_agent_corners, key_agent_labels, all_ego_areas

    def compute_loss(
            self,
            features: Dict[str, torch.Tensor],
            targets: Dict[str, torch.Tensor],
            pred: Dict[str, torch.Tensor],
    ) -> Dict:
        # When the scorer is disabled (e.g. single-mode training), skip PDM scoring
        # entirely: pass scoring_function=None so no PDM simulation / metric cache is needed.
        use_scorer = bool(getattr(self._config, "use_scorer", True))
        scoring_fn = self.compute_score if use_scorer else None
        return self.loss(targets, pred, self._config, scoring_fn)

    def get_optimizers(self):

        global_batchsize = self.batch_size * self.num_gpus
        scale_lr_with_global_batch = bool(self._lr_args.get("scale_lr_with_global_batch", True))
        if scale_lr_with_global_batch:
            lr = self._lr_args["base_lr"] * math.sqrt(
                global_batchsize / self._lr_args["base_batch_size"]
            )
        else:
            lr = self._lr_args["base_lr"]

        if self._lr_args["name"] == "Adam":
            optimizer = torch.optim.Adam(self._scaledrive_model.parameters(), lr=lr)
        elif self._lr_args["name"] == "AdamW":
            optimizer = torch.optim.AdamW(self._scaledrive_model.parameters(), lr=lr)
        else:
            raise NotImplementedError

        if self.scheduler_args is not None:

            T_max = int(math.ceil(self.scheduler_args.dataset_size / global_batchsize) *  self.scheduler_args.num_epochs)


            # Ramp + cosine
            T_max_ramp = int(T_max * 0.1)
            scheduler_ramp = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-6, total_iters=T_max_ramp)
            T_max_cosine = T_max - T_max_ramp
            scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=T_max_cosine, 
                eta_min=0.0, last_epoch=-1
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[scheduler_ramp, scheduler_cosine],
                milestones=[T_max_ramp],
            )           

            return [optimizer], [{"scheduler": scheduler, "interval": "step"}]
        
        else:
            return [optimizer]

    def get_training_callbacks(self):
        checkpoint_cb_every_epoch = ModelCheckpoint(
            save_top_k=-1,
            every_n_epochs=20,
            save_last=True,
            filename='epoch-{epoch:02d}-step-{step}'
        )

        checkpoint_callbacks = [checkpoint_cb_every_epoch]
        if bool(getattr(self._config, "save_best_val_score", False)):
            checkpoint_callbacks.append(
                ModelCheckpoint(
                    monitor="val/score_epoch",
                    mode="max",
                    save_top_k=1,
                    filename="best-pdms-epoch-{epoch:02d}-step-{step}",
                )
            )

        lr_monitor = LearningRateMonitor(logging_interval="step",
                                            log_momentum=False,
                                            log_weight_decay=False)
        
        if self.progress_bar:
            return [*checkpoint_callbacks, lr_monitor]
        else:
            progress_bar = LitProgressBar(log_every_n_steps=self.console_log_every_n_steps)
            return [*checkpoint_callbacks, progress_bar, lr_monitor]
