# final-project-optimizers


# Brain Tumour Segmentation in MRI Images Using Deep Learning

## Overview

Brain tumours are some of the deadliest diseases, where early and accurate identification plays a key role in developing appropriate treatment plans and ensuring good health outcomes. MRI is the main diagnostic procedure that does not involve any invasive technique to detect brain tumours; however, segmenting brain tumour regions manually is tedious, demanding, and relies heavily on the knowledge of clinicians, causing variability.

In the clinical setting, this variability and inefficiency may result in delayed diagnosis, hindered treatment planning, and increased workloads for radiologists and oncologists, especially when dealing with large volumes.

To tackle these problems, this project builds an automated 3D deep learning pipeline using an Attention U-Net architecture trained on the BraTS 2020 dataset. The model leverages multi-modal MRI scans (FLAIR, T1ce, T2) to accurately segment three clinically significant tumour sub-regions: Necrotic Core (NCR), Peritumoral Edema (ED), and Enhancing Tumour (ET).

This approach aims to support clinicians with faster, consistent, and reliable tumour delineation, reducing manual effort, minimizing variability, and enabling more informed and timely treatment decisions.

## Dataset

This project uses the BraTS 2020 dataset containing MRI scans from 369 patients. After filtering volumes with less than 1% labelled tumour voxels, 344 volumes were used for training and validation.

Modalities used:

- FLAIR
- T1ce
- T2

Output classes:

- Background
- Necrotic Core (NCR)
- Peritumoral Edema (ED)
- Enhancing Tumour (ET)

## Preprocessing Pipeline

Every MRI volume goes through the following preprocessing steps:

1. Stack FLAIR, T1ce, and T2 as a 3-channel input tensor.
2. Apply per-modality Min-Max normalization to [0,1].
3. Crop volumes from 240 × 240 × 155 to 128 × 128 × 128.
4. Remove volumes with less than 1% labelled voxels.
5. One-hot encode masks into 4 output channels.

## Model Architecture

A custom 3D Attention U-Net was implemented from scratch using PyTorch.

Encoder channels:

3 → 16 → 32 → 64 → 128

Bottleneck:

128 → 256

Decoder channels:

256 → 128 → 64 → 32 → 16

ConvBlock:

Conv3D → ReLU → Dropout3D → Conv3D → ReLU

Total trainable parameters:

5,667,952

## Training Setup

- Optimizer: Adam
- Batch Size: 2
- Epochs: 100
- Loss Function: Dice Loss + Focal Loss
- Hardware: NVIDIA GPU with CUDA

## Hyperparameter Tuning

| Run | Configuration | Learning Rate | Avg Tumour Dice |
|---|---|---|---|
| Baseline | Dropout | 1e-4 | 0.6539 |
| Run 1 | No Dropout | 3e-4 | 0.0155 |
| Run 2 | No Dropout | 1e-4 | 0.7099 |
| Run 3 | Dropout | 3e-4 | 0.6081 |
| Run 4 | BatchNorm | 3e-4 | 0.7536 |

## Final Results

Best model: Attention U-Net with BatchNorm at learning rate 3e-4.

| Metric | Value |
|---|---|
| Validation Loss | 0.2616 |
| Dice (NCR) | 0.7082 |
| Dice (Edema) | 0.7601 |
| Dice (ET) | 0.7925 |
| Average Tumour Dice | 0.7536 |
| Mean IoU | 0.6489 |

## Deployment

A Streamlit application was built for real-time inference. Users can upload MRI scans, generate segmentation predictions, visualize tumour overlays in 2D and 3D, and estimate tumour volumes.

University at Buffalo  
Deep Learning Final Project
