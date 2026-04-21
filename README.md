# SAM2 Fine-Tuning on Epidural Brain Hemorrhage Cases

Fine-tuning of Meta's **Segment Anything Model 2 (SAM2)** for automatic segmentation of **epidural hemorrhage** regions in brain CT scans using point-prompted inference.

---

## Overview

Epidural hemorrhage (EDH) is a critical medical condition where blood accumulates between the skull and the dura mater. Accurate and fast segmentation on CT scans is essential for clinical decision-making. This project fine-tunes SAM2 (Hiera Small variant) by training its mask decoder and prompt encoder on a labeled CT dataset, then evaluates performance using IoU and Dice metrics.

---

## Repository Structure

```
.
├── Train.py                  # Fine-tuning script (SAM2 mask decoder + prompt encoder)
├── Test.py                   # Inference & evaluation script
├── images/
│   ├── train_images/         # Training CT images (.png)
│   └── val_images/           # Validation/test CT images (.png)
├── masks/
│   ├── train_masks/          # Ground-truth masks for training
│   └── val_masks/            # Ground-truth masks for validation/testing
├── Vis_Train_Cases/          # Visualization outputs from training samples
├── Inference Results/
│   ├── inference_*.png       # Overlayed segmentation results per case
│   ├── metrics_distribution.png
│   └── inference_statistics.txt
└── weights/                  # (Place SAM2 base checkpoints here)
```

---

## Model & Training Configuration

| Parameter | Value |
|---|---|
| Base model | SAM2 Hiera Small (`sam2_hiera_small.pt`) |
| Config file | `sam2_hiera_s.yaml` |
| Trainable modules | Mask Decoder + Prompt Encoder |
| Optimizer | AdamW (lr=1e-4, weight_decay=1e-4) |
| LR Scheduler | StepLR (step_size=500, γ=0.2) |
| Training steps | 3000 |
| Gradient accumulation | 4 steps |
| Mixed precision | `torch.amp.GradScaler` (CUDA) |
| Points per object (train) | 5 |
| Points per object (inference) | 30 |
| Loss | BCE Segmentation Loss + IoU Score Loss (×0.05) |

---

## Training Visualizations

Before training starts, `Train.py` generates a 3-panel visualization for each sample to verify the data pipeline is working correctly:

| Panel | Description |
|---|---|
| **Original CT Image** | Raw axial brain CT slice in grayscale — the hemorrhage appears as a bright hyperdense region near the skull boundary |
| **Epidural Hemorrhage Mask** | Binary ground-truth segmentation mask (white = hemorrhage, black = background) annotated by radiologists |
| **Mask with 5 Training Points** | The same mask overlaid with **5 randomly sampled point prompts** (shown as colored dots) used to guide SAM2 during fine-tuning |

The point prompts are sampled from inside the eroded mask region to avoid boundary noise, and each color represents a different point fed to the prompt encoder.

<p align="center">
  <img src="Vis_Train_Cases/train_viz_1000.png" width="90%"/>
</p>
<p align="center">
  <img src="Vis_Train_Cases/train_viz_1001.png" width="90%"/>
</p>
<p align="center">
  <img src="Vis_Train_Cases/train_viz_1002.png" width="90%"/>
</p>

---

## Results

Evaluated on **305 test samples** using fine-tuned weights (`fine_tuned_sam2_final.pth`):

| Metric | Mean ± Std | Median | Min | Max |
|---|---|---|---|---|
| **IoU** | 0.6541 ± 0.2090 | 0.7133 | 0.0689 | 0.9511 |
| **Dice** | 0.7683 ± 0.1807 | 0.8327 | 0.1289 | 0.9749 |

### Sample Inference Results

<p align="center">
  <img src="Inference Results/inference_1146.png" width="45%"/>
  <img src="Inference Results/inference_2064.png" width="45%"/>
</p>
<p align="center">
  <img src="Inference Results/inference_2163.png" width="45%"/>
  <img src="Inference Results/inference_2349.png" width="45%"/>
</p>
<p align="center">
  <img src="Inference Results/metrics_distribution.png" width="70%"/>
</p>

---

## Installation

```bash
# 1. Clone SAM2 repository
git clone https://github.com/facebookresearch/segment-anything-2.git
cd segment-anything-2

# 2. Install SAM2
pip install -e .

# 3. Install dependencies
pip install torch torchvision opencv-python matplotlib tqdm numpy

# 4. Download SAM2 Hiera Small checkpoint
wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt
```

---

## Usage

### Training (Fine-tuning)

```bash
python Train.py
```

- Loads train/val images and masks from `images/` and `masks/`
- Saves fine-tuned weights to `fine_tune_checkpoints/fine_tuned_sam2_final.pth`
- Saves training visualizations to `Vis_Train_Cases/`

### Inference & Evaluation

```bash
python Test.py
```

- Runs inference on all images in `images/val_images/`
- Saves overlayed segmentation images to `Inference Results/`
- Outputs per-sample IoU/Dice to `Inference Results/inference_statistics.txt`

---

## Method

1. **Point Sampling**: For each CT image, multiple points (5 during training, 30 during inference) are randomly sampled from the hemorrhage mask region to serve as prompts.
2. **Fine-tuning**: Only the **mask decoder** and **prompt encoder** are trained; the image encoder is frozen to preserve generalization.
3. **Loss**: Combined Binary Cross-Entropy loss and IoU-based score loss encourage accurate mask prediction and confidence calibration.
4. **Inference**: Points are sampled from within the ground-truth mask region (simulating a clinician providing rough guidance), and SAM2 produces the final segmentation.

---

## Requirements

- Python ≥ 3.9
- PyTorch ≥ 2.0 with CUDA
- segment-anything-2 (Meta AI)
- OpenCV, NumPy, Matplotlib, tqdm

---

## References

- [Segment Anything Model 2 (SAM2) — Meta AI](https://github.com/facebookresearch/segment-anything-2)
- Ravi, N. et al. "SAM 2: Segment Anything in Images and Videos." arXiv:2408.00714 (2024)
