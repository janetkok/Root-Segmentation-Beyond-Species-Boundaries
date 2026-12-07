# Root Segmentation Beyond Species Boundaries: Generalizable Framework for Anatomical Analysis

[![Dataset](https://img.shields.io/badge/Data-Zenodo-blue)](https://doi.org/10.5281/zenodo.17726414)
[![Models](https://img.shields.io/badge/Models-Zenodo-green)](https://doi.org/10.5281/zenodo.17737703)

## Overview

This repository contains the official implementation of **"Root Segmentation Beyond Species Boundaries: A Generalizable Framework for Anatomical Analysis"** (Plant Phenomics, 2025). It segments root cross-section images of **pearl millet** and **sorghum** in two stages:

1. **Binary segmentation** (`binary/`): separates root tissue from background.
2. **Multiclass segmentation** (`paint/`): labels 9 classes: background, cortex, metaxylem, stele tissue, aerenchyma, vascular bundle, sclerenchyma, epidermis and endodermis.

Both stages use a U-Net with an ImageNet-pretrained ResNet-34 encoder. Each one takes hand-crafted channels instead of the RGB image:

| Stage | R channel | G channel | B channel |
|---|---|---|---|
| Binary | gradient orientation (Sobel k=3) | adaptive threshold | gradient orientation (Sobel k=7) |
| Multiclass | gradient orientation (Sobel k=3) | binary root mask | gradient orientation (Sobel k=7) |

The multiclass model's binary mask channel comes from the **ground-truth labels during training** (label > 0) and from the **binary model's predictions at test time**.

## 1. Environment setup

You need Python 3.9 or newer and, for training, an NVIDIA GPU. Inference also runs on CPU or Apple Silicon (MPS), only more slowly.

```bash
git clone https://github.com/janetkok/Root-Segmentation-Beyond-Species-Boundaries.git
cd Root-Segmentation-Beyond-Species-Boundaries
```

Create and activate an environment with **either** venv **or** conda:

```bash
# Option A: venv
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Option B: conda
conda create -n rootseg python=3.12 -y
conda activate rootseg
```

```bash
pip install --upgrade pip
```

Install PyTorch for your hardware using the selector at <https://pytorch.org/get-started/locally/>. For example, with CUDA 12.8 (required for RTX 50-series GPUs):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

Check that PyTorch can see your GPU:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The code was tested with Python 3.13, PyTorch 2.11 (CUDA 12.8) and OpenCV 5.1 on an RTX 5090. The paper's models were trained on an RTX A6000.

## 2. Data and pretrained models

Download the **dataset** and the **pretrained models** from Zenodo (links above). Extract them into the repository root so you have:

```
Root-Segmentation-Beyond-Species-Boundaries/
├── plant_data/
│   ├── binary/
│   │   ├── images/          # 177 pearl millet images (.png)
│   │   └── masks/           # binary masks (.png, white = root)
│   ├── multiclass/
│   │   ├── images/          # 125 images: 85 pearl millet + 40 sorghum (.png)
│   │   └── masks/           # label maps (.npy, integers 0-8)
│   ├── train_joint.txt   test_joint.txt     # pearl millet + sorghum
│   ├── train_millet.txt  test_millet.txt    # pearl millet only (55 / 30 images)
│   └── train_sorghum.txt test_sorghum.txt   # sorghum only (25 / 15 images)
└── weights/
    ├── binary.pth           # stage 1 model (trained on pearl millet)
    └── multiclass.pth       # stage 2 model (trained on train_joint.txt: pearl millet + sorghum)
```

You can put them elsewhere: every script takes the paths as arguments.

The two datasets contain different images, even where file names match. `binary/masks/` also has some masks with no matching image; training skips them.

## 3. Quick start: run the pretrained models

All commands are run from the repository root.

**Step 1: predict binary masks for the multiclass images.**

```bash
python binary/test.py \
  --weights weights/binary.pth \
  --input-dir plant_data/multiclass/images \
  --out-dir plant_data/multiclass/images_binary
```

**Step 2: predict and evaluate the multiclass segmentation** on a test split (`test_joint.txt`, `test_millet.txt` or `test_sorghum.txt`):

```bash
python paint/test.py \
  --weights weights/multiclass.pth \
  --input-dir plant_data/multiclass/images \
  --binary-dir plant_data/multiclass/images_binary \
  --list plant_data/test_joint.txt \
  --mask-dir plant_data/multiclass/masks \
  --out-dir outputs/multiclass_joint
```

This writes a colour-coded prediction per image to `outputs/multiclass_joint/` and prints per-class IoU and Dice, plus their mean over all 9 classes (including background).

How the scores are computed:

- **Per image (default).** IoU = TP / (TP + FP + FN) and Dice = 2TP / (2TP + FP + FN) are computed for each class in each image. The class mean of each image is then averaged over the test images, so every image counts equally, and the standard deviation over images is also reported. A class that appears in neither the prediction nor the ground truth of an image is skipped for that image. A class that is predicted but absent from the ground truth scores 0.
- **Pooled (also printed, for comparison).** Pixel counts are added up over all test images before the scores are computed, so larger images weigh more.

Optional validation during training (see section 4) uses the per-image mean Dice to choose the best checkpoint.

**To run on your own images**, point `--input-dir` at your folder (`.png`, `.jpg` or `.tif`) in both steps and leave out `--list` and `--mask-dir`.

| Class | Colour (RGB) |
|---|---|
| background | (0, 0, 0) |
| cortex | (255, 156, 0) |
| metaxylem | (0, 0, 255) |
| stele tissue | (255, 0, 255) |
| aerenchyma | (255, 0, 0) |
| vascular bundle | (255, 255, 0) |
| sclerenchyma | (125, 60, 152) |
| epidermis | (255, 3, 127) |
| endodermis | (3, 252, 69) |

## 4. Training

### 4.1 Binary model (stage 1)

```bash
# Precompute the input channels (writes images_R/, images_G/, images_B/ inside plant_data/binary)
python binary/process.py --data-dir plant_data/binary

# Train on every image that has a mask
python binary/train.py --name binary --data-dir plant_data/binary
```

### 4.2 Multiclass model (stage 2)

```bash
# Precompute the gradient channels (writes images_gradient3/ and images_gradient7/ inside plant_data/multiclass)
python paint/prepare.py --data-dir plant_data/multiclass

# Train on a training split: train_joint.txt, train_millet.txt or train_sorghum.txt
python paint/train.py --name multiclass_joint --data-dir plant_data/multiclass \
  --train-list plant_data/train_joint.txt
```

### Outputs and options

Training writes to `logs/<name>/`:

- `train.log`: the training log.
- `last_checkpoint.tar`: updated every epoch. Pass it to `--resume` to continue an interrupted run.
- `final_model.pth`: the weights after the last epoch. Use it with `--weights` in the test scripts (sections 3 and 5).

Optional validation: pass `--val-list <file of image names>` to evaluate during training and also save the best checkpoint as `best_model.pth`. Use images that are not in your test split; choosing a checkpoint on test images inflates test scores.

Training uses the first visible GPU. To pick another one, use `--device cuda:1` or `CUDA_VISIBLE_DEVICES=1`.

## 5. Evaluating your own trained models

Use the same two commands as in section 3, with `--weights logs/binary/final_model.pth` for step 1 and `--weights logs/multiclass_joint/final_model.pth` for step 2.

## Citation

```bibtex
@article{qian2025root,
  title={Root Segmentation Beyond Species Boundaries: A Generalizable Framework for Anatomical Analysis},
  author={Qian, Yifei and Kok, Yong En and Janes, George and Nakombo-Gbassault, Princia and Atkinson, Brian and Atkinson, Jonathan and Hanlon, Molly and Wells, Darren M and Pound, Michael P},
  journal={Plant Phenomics},
  pages={100146},
  year={2025},
  publisher={Elsevier}
}
```
