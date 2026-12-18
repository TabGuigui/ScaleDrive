"""Video encoder adapter for PyTorch V-JEPA checkpoints."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from safetensors.torch import load_file as load_safetensors


sys.modules["src"] = importlib.import_module("vjepa2.src")
from vjepa2.src.models.vision_transformer import (
    vit_base,
    vit_giant,
    vit_giant_rope,
    vit_giant_xformers,
    vit_giant_xformers_rope,
    vit_huge,
    vit_huge_rope,
    vit_large,
    vit_large_rope,
)


VJEPA_MODEL_REGISTRY = {
    "vit_base": vit_base,
    "vit_large": vit_large,
    "vit_large_rope": vit_large_rope,
    "vit_huge": vit_huge,
    "vit_huge_rope": vit_huge_rope,
    "vit_giant": vit_giant,
    "vit_giant_rope": vit_giant_rope,
    "vit_giant_xformers": vit_giant_xformers,
    "vit_giant_xformers_rope": vit_giant_xformers_rope,
}



class VJEPAImgVideoEncoder(nn.Module):
    """Encode front-camera video into ScaleDrive scene tokens.

    The adapter intentionally uses the local V-JEPA PyTorch implementation
    instead of HuggingFace. Input is ``[B, T, C, H, W]`` and output is always
    ``[B, S, tf_d_model]``.
    """

    is_video_encoder = True

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tf_d_model = config.tf_d_model

        self.num_features = config.num_features
        crop_size = config.crop_size
        if isinstance(crop_size, int):
            crop_size = (crop_size, crop_size)
        else:
            crop_size = tuple(crop_size)

        self.frames_per_clip = config.frames_per_clip
        self.tubelet_size = config.tubelet_size
        self.patch_size = config.patch_size

        self.feature_viz_dir = config.get("feature_viz_dir", None)
        self.feature_viz_alpha = float(config.get("feature_viz_alpha", 0.45))
        self.feature_viz_max_samples = int(config.get("feature_viz_max_samples", 1))
        self._feature_viz_count = 0

        model_name = config.model_name
        if model_name not in VJEPA_MODEL_REGISTRY:
            raise ValueError(
                "Unsupported V-JEPA model_name "
                f"{model_name!r}. Available: {sorted(VJEPA_MODEL_REGISTRY)}"
            )
        self.backbone = VJEPA_MODEL_REGISTRY[model_name](
            img_size=crop_size,
            patch_size=self.patch_size,
            num_frames=self.frames_per_clip,
            tubelet_size=self.tubelet_size,
            uniform_power=config.uniform_power,
            use_sdpa=config.use_sdpa,
            use_silu=config.use_silu,
            wide_silu=config.wide_silu,
            use_activation_checkpointing=False,
        )

        checkpoint_path = config.checkpoint_path
        checkpoint_key = config.checkpoint_key
        self._load_vjepa_checkpoint(checkpoint_path, checkpoint_key)

        hidden_size = int(self.backbone.embed_dim)
        self.raw_num_features = hidden_size
        self.feature_adapter = (
            nn.Identity() if hidden_size == self.num_features else nn.Linear(hidden_size, self.num_features)
        )

        if not bool(config.finetune):
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()

    def _checkpoint_file(self, checkpoint_path: str) -> Path:
        path = Path(checkpoint_path)
        if path.is_dir():
            safetensors_path = path / "model.safetensors"
            pytorch_path = path / "original" / "model.pth"
            if safetensors_path.exists():
                return safetensors_path
            if pytorch_path.exists():
                return pytorch_path
            raise FileNotFoundError(
                f"No model.safetensors or original/model.pth found under {checkpoint_path}"
            )
        return path

    def _load_vjepa_checkpoint(self, checkpoint_path: str, checkpoint_key: str) -> None:
        checkpoint_file = self._checkpoint_file(checkpoint_path)
        if checkpoint_file.suffix == ".safetensors":
            pretrained_dict = self._convert_hf_safetensors_encoder(load_safetensors(str(checkpoint_file)))
        else:
            checkpoint = torch.load(checkpoint_file, weights_only=True, map_location="cpu")
            encoder_state = checkpoint[checkpoint_key]
            pretrained_dict = {k.replace("module.", ""): v for k, v in encoder_state.items()}
            pretrained_dict = {k.replace("backbone.", ""): v for k, v in pretrained_dict.items()}
            del checkpoint

        msg = self.backbone.load_state_dict(pretrained_dict, strict=True)
        print(f"Pretrained weights found at {checkpoint_file} and loaded with msg: {msg}", flush=True)

    def _convert_hf_safetensors_encoder(self, state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        converted = {}
        prefix = "encoder."
        for key, value in state_dict.items():
            if not key.startswith(prefix):
                continue
            name = key[len(prefix):]
            if name == "embeddings.patch_embeddings.proj.weight":
                converted["patch_embed.proj.weight"] = value
            elif name == "embeddings.patch_embeddings.proj.bias":
                converted["patch_embed.proj.bias"] = value
            elif name == "layernorm.weight":
                converted["norm.weight"] = value
            elif name == "layernorm.bias":
                converted["norm.bias"] = value
            elif name.startswith("layer."):
                parts = name.split(".")
                layer_idx = parts[1]
                tail = ".".join(parts[2:])
                block_prefix = f"blocks.{layer_idx}."
                if tail == "attention.proj.weight":
                    converted[block_prefix + "attn.proj.weight"] = value
                elif tail == "attention.proj.bias":
                    converted[block_prefix + "attn.proj.bias"] = value
                elif tail.startswith("mlp."):
                    converted[block_prefix + tail] = value
                elif tail.startswith("norm"):
                    converted[block_prefix + tail] = value

        layer_indices = sorted(
            {
                key.split(".")[2]
                for key in state_dict
                if key.startswith("encoder.layer.") and ".attention.query." in key
            },
            key=int,
        )
        for layer_idx in layer_indices:
            hf_prefix = f"encoder.layer.{layer_idx}.attention."
            pt_prefix = f"blocks.{layer_idx}.attn."
            converted[pt_prefix + "qkv.weight"] = torch.cat(
                [
                    state_dict[hf_prefix + "query.weight"],
                    state_dict[hf_prefix + "key.weight"],
                    state_dict[hf_prefix + "value.weight"],
                ],
                dim=0,
            )
            converted[pt_prefix + "qkv.bias"] = torch.cat(
                [
                    state_dict[hf_prefix + "query.bias"],
                    state_dict[hf_prefix + "key.bias"],
                    state_dict[hf_prefix + "value.bias"],
                ],
                dim=0,
            )

        return converted

    def _flatten_video(self, video: torch.Tensor) -> tuple[torch.Tensor, int, int, int]:
        if video.dim() == 5:
            batch_size, num_frames, channels, height, width = video.shape
            video = video.unsqueeze(1)
            num_cams = 1
        elif video.dim() == 6:
            batch_size, num_cams, num_frames, channels, height, width = video.shape
        else:
            raise ValueError(
                "VJEPAImgVideoEncoder expected [B,T,C,H,W] or [B,V,T,C,H,W], "
                f"got {tuple(video.shape)}."
            )

        flat_video = video.reshape(batch_size * num_cams, num_frames, channels, height, width)
        return flat_video, batch_size, num_cams, num_frames

    def _backbone_tokens(self, flat_video: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Local V-JEPA expects [B, C, T, H, W].
        flat_video = flat_video.permute(0, 2, 1, 3, 4).contiguous()
        tokens = self.backbone(flat_video)
        if self.feature_viz_dir is not None and self._feature_viz_count < self.feature_viz_max_samples:
            self._save_feature_pca(tokens, flat_video)
        return self.feature_adapter(tokens), tokens

    def _save_feature_pca(self, tokens: torch.Tensor, flat_video: torch.Tensor) -> None:
        _, _, num_frames, height, width = flat_video.shape
        t_grid = num_frames // self.tubelet_size
        h_grid = height // self.patch_size
        w_grid = width // self.patch_size
        expected_tokens = t_grid * h_grid * w_grid
        if tokens.shape[1] != expected_tokens:
            return

        output_dir = Path(self.feature_viz_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        sample_tokens = tokens[0].detach()
        grid = sample_tokens.reshape(t_grid, h_grid, w_grid, -1)
        grid_mean = grid.mean(dim=0)

        flat_features = grid_mean.reshape(-1, grid_mean.shape[-1])
        centered_features = flat_features - flat_features.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(centered_features.float(), full_matrices=False)
        pca_basis = vh[:3].T
        max_abs_indices = pca_basis.abs().argmax(dim=0)
        signs = torch.sign(pca_basis[max_abs_indices, torch.arange(pca_basis.shape[1], device=pca_basis.device)])
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        pca_basis = pca_basis * signs
        pca_rgb = centered_features @ pca_basis[:, :3]
        pca_rgb = pca_rgb.detach().cpu().numpy()
        pca_rgb = pca_rgb - pca_rgb.min()
        pca_rgb = pca_rgb / (pca_rgb.max() + 1e-6)
        pca_grid = (pca_rgb * 255.0).clip(0, 255).astype(np.uint8).reshape(h_grid, w_grid, 3)
        pca_image = Image.fromarray(pca_grid).resize((width, height), resample=Image.BICUBIC)
        pca_np = np.asarray(pca_image)

        mean = flat_video.new_tensor((0.485, 0.456, 0.406))[:, None, None]
        std = flat_video.new_tensor((0.229, 0.224, 0.225))[:, None, None]
        last_frame_tensor = (flat_video[0, :, -1] * std + mean).clamp(0.0, 1.0)
        last_frame = (last_frame_tensor.permute(1, 2, 0).detach().cpu().numpy() * 255.0).astype(np.uint8)

        alpha = float(np.clip(self.feature_viz_alpha, 0.0, 1.0))
        overlay = (
            (1.0 - alpha) * last_frame.astype(np.float32) + alpha * pca_np.astype(np.float32)
        ).clip(0, 255).astype(np.uint8)

        rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
        stem = f"rank{rank}_{self._feature_viz_count:04d}"

        frame_dir = output_dir / f"{stem}_frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        frames = []
        for frame_idx in range(num_frames):
            frame_tensor = (flat_video[0, :, frame_idx] * std + mean).clamp(0.0, 1.0)
            frame = (frame_tensor.permute(1, 2, 0).detach().cpu().numpy() * 255.0).astype(np.uint8)
            frames.append(frame)
            Image.fromarray(frame).save(frame_dir / f"frame_{frame_idx:02d}.png")

        mp4_path = output_dir / f"{stem}_fpc{num_frames}.mp4"
        writer = cv2.VideoWriter(
            str(mp4_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            2.0,
            (width, height),
        )
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        csv_path = output_dir / "vjepa_inference.csv"
        with csv_path.open("a") as f:
            f.write(f"{mp4_path.resolve()} 0\n")

        Image.fromarray(last_frame).save(output_dir / f"{stem}_input_last_frame.png")
        Image.fromarray(pca_np).save(output_dir / f"{stem}_pca_rgb.png")
        Image.fromarray(overlay).save(output_dir / f"{stem}_pca_overlay.png")
        np.savez_compressed(
            output_dir / f"{stem}_features.npz",
            tokens=sample_tokens.detach().cpu().numpy(),
            grid_mean=grid_mean.detach().cpu().numpy(),
        )
        self._feature_viz_count += 1

    def forward(self, video: torch.Tensor, return_raw: bool = False) -> torch.Tensor:
        flat_video, batch_size, num_cams, _ = self._flatten_video(video)
        tokens, raw_tokens = self._backbone_tokens(flat_video)
        if tokens.shape[-1] != self.tf_d_model:
            raise ValueError(
                "VJEPAImgVideoEncoder expected adapted V-JEPA feature dimension "
                f"to be {self.tf_d_model}, got {tokens.shape[-1]}."
            )
        tokens = tokens.reshape(batch_size, num_cams * tokens.shape[1], self.tf_d_model)
        if not return_raw:
            return tokens
        raw_tokens = raw_tokens.reshape(batch_size, num_cams, raw_tokens.shape[1], raw_tokens.shape[-1])
        return tokens, raw_tokens[:, 0]
