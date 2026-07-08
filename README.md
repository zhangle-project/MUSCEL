# MUSCLE

This repository provides the code for  ''MUSCLE: A New Perspective to Multi-scale Fusion for Medical Image Classification based on the Theory of Evidence''.


## Dependencies

* Python 3.10
* PyTorch = 2.0.1+cu117
* numpy=1.26.4
* pillow=10.4.0
* opencv-python=4.10.0.84
* pandas=2.2.2
* albumentations
* scikit-learn
* torchmetrics
* tensorboardX
* medpy
* timm

Install PyTorch according to the CUDA version on your server, then install the remaining packages:

```bash
pip install -r requirements.txt
```


## Datasets

* ISIC 2018: https://challenge.isic-archive.com/landing/2018/
* APTOS 2019: https://www.kaggle.com/competitions/aptos2019-blindness-detection
* Kvasir2: https://datasets.simula.no/kvasir
* Chaoyang: https://bupt-ai-cz.github.io/HSA-NRL
* CheXpert: https://stanfordmlgroup.github.io/competitions/chexpert


## ISIC 2018 Task 3 Training

Prepare the official ISIC 2018 Task 3 files with this directory structure:

```text
ISIC_2018_Task_3/
  ISIC2018_Task3_Training_Input/
  ISIC2018_Task3_Training_GroundTruth/ISIC2018_Task3_Training_GroundTruth.csv
  ISIC2018_Task3_Validation_Input/
  ISIC2018_Task3_Validation_GroundTruth/ISIC2018_Task3_Validation_GroundTruth.csv
  ISIC2018_Task3_Test_Input/
  ISIC2018_Task3_Test_GroundTruth/ISIC2018_Task3_Test_GroundTruth.csv
```

Example command:

```bash
python main.py \
  --dataset ISIC_2018_Task_3 \
  --data_root /home/datasets/ISIC_2018_Task_3 \
  --model ResNet_CHW_SAFS_TMSL \
  --model_deep 50 \
  --pretrained 2 \
  --patch_size 256 256 \
  --batch_size 16 \
  --num_workers 8 \
  --epochs 200 \
  --output_dir /home/outputs/MUSCLE
```

Use `--pretrained 0` for training from scratch. Use `--pretrained 1 --ckpt_path /path/to/model.pth` to load a specific checkpoint.


## Citation

If you find our work useful, please cite the following paper:

```
@ARTICLE{11174067,
author={Qiu, Junlai and Cao, Junyue and Huang, Yawen and Zhu, Ziwei and Wang, Fubo and Lu, Cheng and Li, Yuexiang and Zheng, Yefeng},
journal={IEEE Transactions on Medical Imaging}, 
title={MUSCLE: A New Perspective to Multi-Scale Fusion for Medical Image Classification Based on the Theory of Evidence}, 
year={2026},
volume={45},
number={3},
pages={893-905},
doi={10.1109/TMI.2025.3612188}
}
```
