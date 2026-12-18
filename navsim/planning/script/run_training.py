import os
import random
from typing import List, Tuple
from pathlib import Path
import logging
import pickle
import warnings
from datetime import datetime

import hydra
import numpy as np
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint
import torch
from torch.utils.data import DataLoader
import torch.distributed as dist
import pytorch_lightning as pl

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SceneFilter
from navsim.common.dataloader import SceneLoader
from navsim.planning.training.dataset import CacheOnlyDataset, Dataset
from navsim.planning.training.agent_lightning_module import AgentLightningModule

logger = logging.getLogger(__name__)

warnings.filterwarnings(
    "ignore",
    message="invalid value encountered in line_locate_point",
    category=RuntimeWarning,
    module=r"shapely\.linear",
)

CONFIG_PATH = "config/training"
CONFIG_NAME = "default_training"


def log_model_summary(cfg: DictConfig, agent: AbstractAgent) -> None:
    total_params = sum(p.numel() for p in agent.parameters())
    trainable_params = sum(p.numel() for p in agent.parameters() if p.requires_grad)
    total_param_size_mb = total_params * 4 / (1024 ** 2)
    
    logger.info("Model summary:")
    logger.info("  agent=%s", agent.__class__.__name__)
    logger.info("  total_params=%s", f"{total_params:,}")
    logger.info("  trainable_params=%s", f"{trainable_params:,}")
    logger.info("  approx_param_size_mb=%.2f", total_param_size_mb)
    logger.info(
        "  batch_size_per_gpu=%s | num_workers=%s | num_gpus=%s | max_epochs=%s",
        cfg.dataloader.params.batch_size,
        cfg.dataloader.params.num_workers,
        getattr(cfg.agent, "num_gpus", "unknown"),
        cfg.trainer.params.max_epochs,
    )

    agent_cfg = getattr(cfg.agent, "config", None)
    if agent_cfg is not None:
        key_fields = [
            "proposal_num",
            "num_poses",
            "ref_num",
            "tf_d_model",
            "tf_d_ffn",
            "trajectory_head_type",
            "one_token_per_traj",
            "ar_decoder_num_layers",
            "ar_use_bicycle_kinematics",
            "long_trajectory_additional_poses",
        ]
        summary_parts = [f"{key}={agent_cfg[key]}" for key in key_fields if key in agent_cfg]
        if summary_parts:
            logger.info("  config: %s", " | ".join(summary_parts))

def dist_ready():
    return dist.is_available() and dist.is_initialized()


def get_training_log_names(cfg: DictConfig) -> List[str]:
    """Return train logs, optionally including the configured validation logs."""
    train_log_names = list(cfg.train_logs)
    if bool(cfg.get("train_on_trainval", False)):
        train_log_names.extend(cfg.val_logs)

    # Keep the configured order while avoiding accidental duplicate logs.
    return list(dict.fromkeys(train_log_names))


def build_datasets(cfg: DictConfig, agent: AbstractAgent) -> Tuple[Dataset, Dataset]:
    """
    Builds training and validation datasets from omega config
    :param cfg: omegaconf dictionary
    :param agent: interface of agents in NAVSIM
    :return: tuple for training and validation dataset
    """
    
    print("Train without caching....")
    train_log_names = get_training_log_names(cfg)
    train_scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    if train_scene_filter.log_names is not None:
        train_scene_filter.log_names = [
            log_name for log_name in train_scene_filter.log_names if log_name in train_log_names
        ]
    else:
        train_scene_filter.log_names = train_log_names

    val_scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    if val_scene_filter.log_names is not None:
        val_scene_filter.log_names = [log_name for log_name in val_scene_filter.log_names if log_name in cfg.val_logs]
    else:
        val_scene_filter.log_names = cfg.val_logs

    data_path = Path(cfg.navsim_log_path)
    sensor_blobs_path = Path(cfg.sensor_blobs_path)

    train_scene_loader = SceneLoader(
        sensor_blobs_path=sensor_blobs_path,
        data_path=data_path,
        scene_filter=train_scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    val_scene_loader = SceneLoader(
        sensor_blobs_path=sensor_blobs_path,
        data_path=data_path,
        scene_filter=val_scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    train_data = Dataset(
        scene_loader=train_scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
    )

    val_data = Dataset(
        scene_loader=val_scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
    )

    return train_data, val_data


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for training an agent.
    :param cfg: omegaconf dictionary
    """
    # Set NAVSIM_LOG_LEVEL=DEBUG to enable model debug logs.
    _lvl_name = os.getenv("NAVSIM_LOG_LEVEL", "").strip().upper()
    if _lvl_name:
        _level = getattr(logging, _lvl_name, None)
        if _level is not None:
            logging.getLogger().setLevel(_level)
            logging.getLogger("navsim").setLevel(_level)
            for _h in logging.getLogger().handlers:
                _h.setLevel(_level)

    pl.seed_everything(cfg.seed, workers=True)
    logger.info(f"Global Seed set to {cfg.seed}")

    logger.info(f"Path where all results are stored: {cfg.output_dir}")

    logger.info("Building Agent")
    agent: AbstractAgent = instantiate(cfg.agent)
    logger.info("Initializing Agent (load pretrained checkpoint if configured)")
    agent.initialize()
    log_model_summary(cfg, agent)

    logger.info("Building Lightning Module")
    lightning_module = AgentLightningModule(
        agent=agent,
    )

    if cfg.use_cache_without_dataset:
        logger.info("Using cached data without building SceneLoader")
        assert (
            not cfg.force_cache_computation
        ), "force_cache_computation must be False when using cached data without building SceneLoader"
        assert (
            cfg.cache_path is not None
        ), "cache_path must be provided when using cached data without building SceneLoader"
        train_log_names = get_training_log_names(cfg)
        train_on_trainval = bool(cfg.get("train_on_trainval", False))
        logger.info(
            "Training log scope: %s",
            "train+val" if train_on_trainval else "train",
        )
        train_data = CacheOnlyDataset(
            cache_path=cfg.cache_path,
            feature_builders=agent.get_feature_builders(),
            target_builders=agent.get_target_builders(),
            log_names=train_log_names,
        )
        logger.info("Selected cached training logs: %d", len(train_data.log_names))
        val_data = CacheOnlyDataset(
            cache_path=cfg.cache_path,
            feature_builders=agent.get_feature_builders(),
            target_builders=agent.get_target_builders(),
            log_names=cfg.val_logs,
        )
    else:
        logger.info("Building SceneLoader")
        train_data, val_data = build_datasets(cfg, agent)

    train_on_trainval = bool(cfg.get("train_on_trainval", False))
    if train_on_trainval and cfg.use_cache_without_dataset:
        use_scorer = bool(OmegaConf.select(cfg, "agent.config.use_scorer", default=True))
        metric_cache_paths = getattr(agent, "train_metric_cache_paths", None)
        if use_scorer and metric_cache_paths is not None:
            missing_metric_tokens = set(train_data.tokens) - set(metric_cache_paths)
            if missing_metric_tokens:
                missing_examples = sorted(missing_metric_tokens)[:5]
                raise RuntimeError(
                    "The 103k train+val feature cache is not fully covered by the "
                    f"training metric cache: {len(missing_metric_tokens)} tokens are missing. "
                    f"Examples: {missing_examples}. Complete run_train_metric_caching.py "
                    "with train_test_split=navtrain before starting scorer training."
                )
            logger.info(
                "Training metric-cache coverage verified for %d train+val tokens",
                len(train_data),
            )

    if train_on_trainval:
        scheduler_args = getattr(agent, "scheduler_args", None)
        if isinstance(scheduler_args, (DictConfig, dict)) and "dataset_size" in scheduler_args:
            previous_dataset_size = scheduler_args["dataset_size"]
            scheduler_args["dataset_size"] = len(train_data)
            logger.info(
                "Synchronized scheduler dataset_size: %s -> %d",
                previous_dataset_size,
                len(train_data),
            )
        elif scheduler_args is not None and hasattr(scheduler_args, "dataset_size"):
            previous_dataset_size = scheduler_args.dataset_size
            scheduler_args.dataset_size = len(train_data)
            logger.info(
                "Synchronized scheduler dataset_size: %s -> %d",
                previous_dataset_size,
                len(train_data),
            )
        else:
            logger.info("Agent has no scheduler dataset_size to synchronize")

    logger.info("Building Datasets")
    train_dataloader = DataLoader(train_data, **cfg.dataloader.params, shuffle=True,drop_last=True)
    logger.info("Num training samples: %d", len(train_data))
    val_dataloader = DataLoader(val_data, **cfg.dataloader.params, shuffle=False,drop_last=True)
    logger.info("Num validation samples: %d", len(val_data))

    logger.info("Building Trainer")

    import glob
    def find_latest_checkpoint(search_pattern):
        list_of_files = glob.glob(search_pattern, recursive=True)
        if not list_of_files:
            return None
        latest_file = max(list_of_files, key=os.path.getmtime)
        return latest_file


    auto_resume = bool(OmegaConf.select(cfg, "auto_resume", default=True))
    if cfg.train_ckpt_path is None:
        if not auto_resume:
            logger.info("Automatic checkpoint lookup is disabled; starting a fresh training run.")
        else:
            # Pretrain-only flow: load AR (etc.) via agent.initialize() from agent.checkpoint_path with
            # strict=False. Do not also auto-pick a Lightning ckpt — full trainer restore conflicts with
            # new diffusion submodule keys and breaks or masks partial init.
            _agent_ckpt = OmegaConf.select(cfg, "agent.checkpoint_path", default=None)
            if _agent_ckpt and str(_agent_ckpt).strip():
                logger.info(
                    "agent.checkpoint_path is set (%s); skipping auto train_ckpt_path lookup. "
                    "Use train_ckpt_path=... or TRAIN_RESUME_CKPT_PATH only for full Lightning resume.",
                    _agent_ckpt,
                )
            else:
                search_pattern = (
                    "/".join(str(cfg.output_dir).split("/")[:-1])
                    + "/*/lightning_logs/version_*/checkpoints/"
                    + "*.ckpt"
                )
                logger.info("Searching latest training checkpoint from pattern: %s", search_pattern)
                cfg.train_ckpt_path = find_latest_checkpoint(search_pattern)
                logger.info("Auto-resolved train_ckpt_path: %s", cfg.train_ckpt_path)

    if cfg.train_ckpt_path is not None:
        logger.info("Trainer will restore from ckpt_path: %s", cfg.train_ckpt_path)
        if os.path.exists(cfg.train_ckpt_path):
            try:
                checkpoint = torch.load(cfg.train_ckpt_path, map_location="cpu")
                state_dict = checkpoint.get("state_dict", {})
                logger.info(
                    "Checkpoint readable: state_dict_keys=%d, epoch=%s, global_step=%s",
                    len(state_dict),
                    checkpoint.get("epoch", "unknown"),
                    checkpoint.get("global_step", "unknown"),
                )
            except Exception as exc:
                logger.warning("Failed to inspect checkpoint file before trainer restore: %s", exc)
        else:
            logger.warning("Configured ckpt_path does not exist: %s", cfg.train_ckpt_path)
    else:
        logger.info("Trainer will start without ckpt_path (fresh init unless agent loads its own checkpoint).")

    if "checkpoint" in cfg.trainer.params:
        checkpoint_params = cfg.trainer.params["checkpoint"]
        trainer_params = OmegaConf.to_container(cfg.trainer.params, resolve=True)
        del trainer_params["checkpoint"]
        checkpoint_callback = ModelCheckpoint(
            dirpath=checkpoint_params.get('dirpath', 'path/to/save'),
            filename=checkpoint_params.get('filename', 'd-epoch={epoch}-step={step}'),
            every_n_epochs=checkpoint_params.get('every_n_epochs', 10),
            save_top_k=-1,
            verbose=True,
        )
        callbacks = [checkpoint_callback] + agent.get_training_callbacks()
    else:
        callbacks = agent.get_training_callbacks()
        trainer_params = cfg.trainer.params

    trainer = pl.Trainer(**trainer_params, callbacks=callbacks)

    if cfg.validation_run:
        logger.info("Starting Validation")
        timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
        dump_root = os.path.join(os.getenv('SUBSCORE_PATH'), "navsim1_pdm_scores", cfg.experiment_name)
        os.makedirs(dump_root, exist_ok=True)
        dump_path = os.path.join(dump_root, f"{timestamp}.pkl")
        trainer.validate(
            model=lightning_module,
            dataloaders=[val_dataloader],
            ckpt_path=cfg.train_ckpt_path,
            verbose=True
        )
        logger.info("Running predictions to collect trajectories")
        predictions = trainer.predict(
            AgentLightningModule(agent=agent, for_viz=True),
            val_dataloader,
            return_predictions=True
        )

        if dist_ready():
            dist.barrier()
        
        world_size = dist.get_world_size() if dist_ready() else 1
        all_predictions = [None for _ in range(world_size)]

        if dist_ready():
            dist.all_gather_object(all_predictions, predictions)
        else:
            all_predictions = [predictions]

        rank = dist.get_rank() if dist_ready() else 0
        if rank != 0:
            return None

        merged_predictions = {}
        for proc_prediction in all_predictions:
            for d in proc_prediction:
                merged_predictions.update(d)

        pickle.dump(predictions, open(dump_path, 'wb'))
    else:
        logger.info("Starting Training")
        trainer.fit(
            model=lightning_module,
            train_dataloaders=train_dataloader,
            val_dataloaders=val_dataloader,
            ckpt_path=cfg.train_ckpt_path
        )


if __name__ == "__main__":
    main()
