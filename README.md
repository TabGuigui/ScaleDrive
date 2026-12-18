<div align="center">

<h1>ScaleDrive</h1>
<h3>[ICLR 2027] Scaling Action-Free Video Latent Prediction for Transferable Representations in End-to-End Autonomous Driving</h3>

Xingtai Gui<sup>1,&#42;†</sup>, Xubin Zhou<sup>2,&#42;</sup>, Yucheng Zhou<sup>1,&#42;</sup>, Dongqian Guo<sup>1</sup>,<br>
Jiahao Gong<sup>3</sup>, Feiyang Tan<sup>3</sup>, Jianbing Shen<sup>1,‡</sup>

<sup>1</sup> SKL-IOTSC, Department of AI, University of Macau<br>
<sup>2</sup> Harbin Institute of Technology<br>
<sup>3</sup> Afari Intelligent Drive

<sup>&#42;</sup> Equal contribution. <sup>†</sup> Work done during the internship at Afari Intelligent Drive. <sup>‡</sup> Corresponding author.

<p>
  <a href="https://arxiv.org/abs/2611.02853"><img src="https://img.shields.io/badge/arXiv-2611.02853-b31b1b" alt="ScaleDrive paper"></a>
  <a href="https://um-lab.github.io/ScaleDrive/"><img src="https://img.shields.io/badge/Project_Page-ScaleDrive-22863a" alt="ScaleDrive project page"></a>
  <a href="https://huggingface.co/tabguigui/ScaleDrive/tree/main"><img src="https://img.shields.io/badge/Hugging_Face-Weights-f5c542" alt="ScaleDrive weights on Hugging Face"></a>
</p>
</div>

## News
- 2026.12.19 The pretrain encoder and policy checkpoints are released.
- 2026.12.18 ScaleDrive is accepted at ICLR 2027.
- 2026.11.2 arXiv and Project are released.
## TODO

- [x] Release the video encoder and NAVSIM policy checkpoints on [Hugging Face](https://huggingface.co/tabguigui/ScaleDrive/tree/main).
- [x] Release the training and evaluation code for NAVSIM.
- [ ] Release the training and evaluation code for Bench2Drive.

## Table of Contents

- [Abstract](#abstract)
- [Getting Started](#getting-started) · [Checkpoints](#checkpoints)
- [Qualitative Results](#qualitative-results)
- [Installation](#installation) · [Training and Evaluation](#training-and-evaluation)
- [Acknowledgements](#acknowledgements) · [Citation](#citation)

## Abstract

End-to-end autonomous driving policies require effective visual representations that capture both spatial scene structure and temporal dynamics. Video latent prediction has emerged as an effective paradigm for learning spatiotemporal visual representations, yet it remains unclear whether scaling this objective with action-free driving videos can yield representations that benefit end-to-end planning. We study action-free video latent prediction as a scalable pretraining objective and introduce ScaleDrive, a driving-oriented framework pretrained exclusively on large-scale internet open-world driving videos, without action annotations or benchmark-specific data. We keep the pretrained video encoder frozen during downstream end-to-end planning training to isolate the transferability of representations learned from internet driving videos. Ego-motion and depth probes show that scaling action-free video pretraining progressively strengthens the temporal and geometric information encoded in the frozen representation. We systematically study the visual representation transfer across different end-to-end driving policies and closed-loop benchmarks, where ScaleDrive consistently improves downstream performance and demonstrates that scaling action-free video latent prediction yields representations that generalize across both planning policy architectures and evaluation scenarios and protocols.

![ScaleDrive pretrains a video encoder on unlabeled driving clips and transfers the frozen encoder to downstream planners.](https://um-lab.github.io/ScaleDrive/assets/overview.webp)

## Getting Started

1. [Install ScaleDrive](#installation) and follow the [NAVSIM v1.1 data guide](https://github.com/autonomousvision/navsim/blob/v1.1/docs/install.md) to prepare OpenScene and the nuPlan maps.
2. Find the [checkpoints](#checkpoints) for your experiment in the Hugging Face file list.
3. [Set your local paths](#training-and-evaluation), then [train a policy](#policy-training) or [evaluate a checkpoint](#policy-evaluation).

## Checkpoints

> **Pretrained video encoder**

| Encoder | Backbone | Hugging Face |
| --- | --- | --- |
| ScaleDrive | V-JEPA 2 ViT-L/16 | [`scaledrive_encoder.pt`](https://huggingface.co/tabguigui/ScaleDrive/tree/main) |

All three NAVSIM policy checkpoints use the same frozen V-JEPA 2 encoder.

> **NAVSIM v1 policies**

| Policy | Training split | Agent config | Navtest PDMS ↑ | Hugging Face |
| --- | --- | --- | ---: | --- |
| ScaleDrive (single modality) | Navtrain · 85K | [`single_modality`](navsim/planning/script/config/common/agent/single_modality.yaml) | 89.1 | [`scaledrive_single_modality.ckpt`](https://huggingface.co/tabguigui/ScaleDrive/tree/main) |
| ScaleDrive (multimodal) | Navtrain · 85K | [`scaledrive`](navsim/planning/script/config/common/agent/scaledrive.yaml) | 93.8 | [`scaledrive_navtrain85k.ckpt`](https://huggingface.co/tabguigui/ScaleDrive/tree/main) |
| ScaleDrive (multimodal) | Trainval · 103K | [`scaledrive`](navsim/planning/script/config/common/agent/scaledrive.yaml) | 94.6 | [`scaledrive_trainval103k.ckpt`](https://huggingface.co/tabguigui/ScaleDrive/tree/main) |

Set `VJEPA_CKPT` to the encoder checkpoint. For evaluation, set `CHECKPOINT_PATH` to the matching policy checkpoint.

## Qualitative Results

![Planning examples on NAVSIM, HUGSIM and Bench2Drive](assets/qualitative.webp)

The [project page](https://um-lab.github.io/ScaleDrive/) also shows paired videos of ScaleDrive and V-JEPA 2 in the same driving scenes.

## Installation

Run these commands on Linux with an NVIDIA GPU.

```bash
git clone https://github.com/TabGuigui/ScaleDrive.git
cd ScaleDrive

conda create -n scaledrive python=3.11 pip=23.3.1
conda activate scaledrive

python -m pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
  --index-url https://download.pytorch.org/whl/cu121
git clone https://github.com/motional/nuplan-devkit.git ../nuplan-devkit
python -m pip install -e ../nuplan-devkit
python -m pip install -e .
python -m pip install -e ./vjepa2
```

## Training and Evaluation

Run both examples from the repository root. Replace the example paths with absolute paths on your machine and check the local settings in the [training](scripts/training/train_policy.sh) and [evaluation](scripts/evaluation/evaluate_policy.sh) scripts.

```bash
export DATA_ROOT=/path/to/data
export MAPS_ROOT=/path/to/maps
export EXP_ROOT=/path/to/experiments
export VJEPA_CKPT=/path/to/scaledrive_encoder.pt
```

### Policy training

Train the  policy on Navtrain (85K) for 20 epochs. For Trainval (103K), set `TRAIN_ON_TRAINVAL=true`.

```bash
AGENT=scaledrive \
MAX_EPOCHS=20 \
bash scripts/training/train_policy.sh
```

### Policy evaluation

Evaluate the Navtrain checkpoint on `navtest` (93.8 PDMS).

```bash
AGENT=scaledrive \
CHECKPOINT_PATH=/path/to/scaledrive_navtrain85k.ckpt \
bash scripts/evaluation/evaluate_policy.sh
```

## Acknowledgements

We thank the authors of [V-JEPA 2](https://github.com/facebookresearch/vjepa2), [DrivoR](https://github.com/valeoai/DrivoR), [ChainFlow-VLA](https://github.com/AFARI-Research/ChainFlow-VLA) and [Drive-JEPA](https://github.com/linhanwang/Drive-JEPA) for sharing their code.

## Citation

If ScaleDrive is helpful for your research, please consider citing it:

```bibtex
@article{gui2026scaledrive,
  title   = {Scaling Action-Free Video Latent Prediction for Transferable Representations in End-to-End Autonomous Driving},
  author  = {Gui, Xingtai and Zhou, Xubin and Zhou, Yucheng and Guo, Dongqian and Gong, Jiahao and Tan, Feiyang and Shen, Jianbing},
  journal = {arXiv preprint arXiv:2611.02853},
  year    = {2026}
}
```
