# MUSCLE：基于证据理论的医学图像多尺度融合分类

本仓库是论文 **MUSCLE: A New Perspective to Multi-Scale Fusion for Medical Image Classification Based on the Theory of Evidence** 的 PyTorch 实现。代码支持 5 个医学图像分类数据集和 3 类骨干网络，并采用两阶段训练：

1. 第一阶段：在目标医学数据集上训练基础骨干网络；
2. 第二阶段：载入第一阶段最佳权重，冻结骨干，在多个阶段特征上训练 MUSCLE（CHW-SAFS-TMSL）模块。

支持的数据集为 ISIC 2018 Task 3、APTOS 2019、KvasirV2、Chaoyang 和 CheXpert；支持的骨干族为 ResNet、VanillaNet 和 Swin Transformer。

## 目录

- [环境配置](#环境配置)
- [数据集准备](#数据集准备)
- [Mock 数据与冒烟测试](#mock-数据与冒烟测试)
- [模型与两阶段训练](#模型与两阶段训练)
- [正式训练命令](#正式训练命令)
- [输出与结果查看](#输出与结果查看)
- [参数说明](#参数说明)
- [常见问题](#常见问题)
- [引用](#引用)

## 环境配置

### 1. 硬件与软件建议

- Windows 10/11，使用 Windows PowerShell 5.1 或 PowerShell 7；
- Python 3.10；
- NVIDIA GPU，建议显存不低于 12 GB；显存不足时减小 `--batch_size`；
- 论文实验使用单张 NVIDIA RTX A6000；
- 推荐 PyTorch 2.0.1、torchvision 0.15.2、CUDA 11.7。

`nvidia-smi` 显示的是驱动支持的最高 CUDA 版本，不要求与 PyTorch wheel 后缀完全相同，只要驱动满足对应 CUDA runtime 的最低要求即可。

### 2. 创建 Conda 环境

```powershell
git clone https://github.com/zhangle-project/MUSCEL.git
cd MUSCEL

conda create -n muscle python=3.10 -y
conda activate muscle
python -m pip install --upgrade pip setuptools wheel
```

### 3. 安装 PyTorch

CUDA 11.7：

```powershell
pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 `
  --index-url https://download.pytorch.org/whl/cu117
```

仅进行 CPU 调试：

```powershell
pip install torch==2.0.1 torchvision==0.15.2 `
  --index-url https://download.pytorch.org/whl/cpu
```

### 4. 安装其余依赖

当前数据增强代码使用 Albumentations 1.x API，建议限制在 2.0 以下：

```powershell
pip install "albumentations>=1.4,<2.0"
pip install -r requirements.txt
```

### 5. 验证环境

```powershell
python -c "import torch, torchvision, cv2, albumentations, pandas; print('torch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA runtime:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python main.py --help
```

如需固定使用某张 GPU：

```powershell
$env:CUDA_VISIBLE_DEVICES = "0"
```

## 数据集准备

### 重要路径说明

`--data_root` 目前只传给 ISIC 2018 数据加载器。APTOS、KvasirV2、Chaoyang 和 CheXpert 仍读取各自数据集文件中的 `base_dir` 常量。使用后四个数据集前，请选择以下一种方式：

1. 将数据放到下文列出的默认路径；
2. 修改对应 `datasets/<数据集>/<数据集>_dataset.py` 顶部的 `base_dir`；
3. 在默认路径创建指向实际数据目录的软链接。

所有自动生成的划分 CSV 都会写入数据集目录，因此该目录需要写权限。首次生成后请保留 CSV，以保证不同模型使用完全相同的划分。

### ISIC 2018 Task 3（7 类）

下载地址：<https://challenge.isic-archive.com/landing/2018/>

可以通过 `--data_root` 指定根目录，也可以设置 `ISIC2018_TASK3_ROOT`。命令行参数优先级更高。目录结构如下：

```text
ISIC_2018_Task_3/
├── ISIC2018_Task3_Training_Input/
│   └── ISIC_*.jpg
├── ISIC2018_Task3_Training_GroundTruth/
│   └── ISIC2018_Task3_Training_GroundTruth.csv
├── ISIC2018_Task3_Validation_Input/
├── ISIC2018_Task3_Validation_GroundTruth/
│   └── ISIC2018_Task3_Validation_GroundTruth.csv
├── ISIC2018_Task3_Test_Input/
└── ISIC2018_Task3_Test_GroundTruth/
    └── ISIC2018_Task3_Test_GroundTruth.csv
```

标签 CSV 必须包含 `image,NV,DF,BKL,VASC,AKIEC,BCC,MEL`。本仓库中的完整数据若保持现有位置，可使用：

```powershell
$IsicRoot = Join-Path $PWD "data\ISIC_2018_Task_3"
```

### APTOS 2019（5 类）

下载地址：<https://www.kaggle.com/competitions/aptos2019-blindness-detection>

默认根目录：`/home/datasets/aptos2019-blindness-detection`

```text
aptos2019-blindness-detection/
├── train.csv                 # 至少包含 id_code、diagnosis
├── train_images/
│   └── <id_code>.png
└── APTOS_dataset_division.csv  # 首次运行自动生成
```

代码按类别以 `7:1:2` 生成训练、验证和测试划分。

### KvasirV2（8 类）

下载地址：<https://datasets.simula.no/kvasir/>

默认根目录：`/home/datasets/Kvasir/kvasir-dataset-v2`

```text
kvasir-dataset-v2/
├── esophagitis/
├── dyed-lifted-polyps/
├── dyed-resection-margins/
├── normal-cecum/
├── normal-pylorus/
├── normal-z-line/
├── polyps/
├── ulcerative-colitis/
└── train_val_test_info.csv   # 首次运行自动生成
```

代码在每个类别内按文件顺序以 `7:1:2` 划分。

### Chaoyang（4 类）

下载地址：<https://bupt-ai-cz.github.io/HSA-NRL>

默认根目录：`/home/datasets/Chaoyang`

```text
Chaoyang/
├── train/
│   └── *-<0|1|2|3>.JPG
├── test/
│   └── *-<0|1|2|3>.JPG
└── train_val_test_info.csv   # 首次运行自动生成
```

原始 `train/` 全部用于训练；原始 `test/` 按类别约以 `1:2` 划分为验证集和测试集。文件名最后一个连字符后的数字必须是类别标签。

### CheXpert（二分类）

下载地址：<https://stanfordmlgroup.github.io/competitions/chexpert/>

默认根目录：`/home/datasets/CheXpert`

```text
CheXpert/
├── train_cheXbert.csv        # Path 及各疾病标签列
├── train_256x256/
│   └── patient*/study*/*.jpg
└── my_split/
    └── <任务名>/split.csv    # 首次运行自动生成
```

当前实现会把 CSV 中的 `CheXpert-v1.0/train/...` 映射到根目录下的 `train_256x256/...`，并只保留目标列标签为 0 或 1 的样本。论文使用 `Pneumonia`、`Edema` 和 `Fracture` 三个任务，每个任务按患者以 `7:1:2` 划分。首次划分使用 Python 随机顺序，并受 `main.py` 中的 `--seed` 控制；正式对比前仍应生成并保留三个 `split.csv`。

## Mock 数据与冒烟测试

Mock 测试只检查环境、数据格式、增强流程、前向/反向传播、权重保存和第二阶段载入，不用于报告性能。下面生成一个包含 7 类的极小 ISIC 格式数据集，不会修改正式数据。

### 1. 生成 Mock 数据

```powershell
@'
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

root = Path("_mock_data/ISIC_2018_Task_3")
classes = ["NV", "DF", "BKL", "VASC", "AKIEC", "BCC", "MEL"]
specs = [
    ("Training", 2),
    ("Validation", 1),
    ("Test", 1),
]

for split, repeats in specs:
    image_dir = root / f"ISIC2018_Task3_{split}_Input"
    label_dir = root / f"ISIC2018_Task3_{split}_GroundTruth"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for class_id, class_name in enumerate(classes):
        for repeat in range(repeats):
            image_id = f"MOCK_{split.upper()}_{class_id}_{repeat}"
            image = np.zeros((256, 256, 3), dtype=np.uint8)
            image[..., class_id % 3] = 70 + class_id * 25
            cv2.putText(image, str(class_id), (80, 165),
                        cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 5)
            cv2.imwrite(str(image_dir / f"{image_id}.jpg"), image)
            row = {"image": image_id, **{name: 0 for name in classes}}
            row[class_name] = 1
            rows.append(row)
    pd.DataFrame(rows, columns=["image", *classes]).to_csv(
        label_dir / f"ISIC2018_Task3_{split}_GroundTruth.csv", index=False
    )

print(root.resolve())
'@ | python -
```

### 2. 仅检查数据加载

```powershell
@'
from datasets.ISIC_2018_Task_3.ISIC_2018_Task_3_dataset import ISIC2018Task3_DataSets

root = "_mock_data/ISIC_2018_Task_3"
for split in ("train", "val", "test"):
    dataset = ISIC2018Task3_DataSets(base_dir=root, split=split, img_size=(256, 256))
    sample = dataset[0]
    print(split, len(dataset), tuple(sample["image"].shape), sample["cls_label"], sample["image_name"])
'@ | python -
```

期望图像张量形状为 `(3, 256, 256)`，样本数依次为 14、7、7。

### 3. 两阶段端到端冒烟测试

CPU 较慢，推荐在 GPU 上运行。Mock 第一阶段使用 ResNet-18、3 个 epoch；第二阶段使用相应的 MUSCLE 模型、1 个 epoch。

```powershell
$MockDataRoot = Join-Path $PWD "_mock_data\ISIC_2018_Task_3"
$MockOutputRoot = Join-Path $PWD "_mock_outputs"

python main.py `
  --dataset ISIC_2018_Task_3 `
  --data_root $MockDataRoot `
  --model ResNet `
  --model_deep 18 `
  --pretrained 0 `
  --exp_name mock_stage1_resnet18 `
  --patch_size 256 256 `
  --batch_size 2 `
  --num_workers 0 `
  --val_num_workers 0 `
  --epochs 3 `
  --base_lr 0.01 `
  --output_dir $MockOutputRoot `
  --seed 1234
```

```powershell
$MockCkpt = Join-Path $MockOutputRoot "ISIC_2018_Task_3\ResNet_18\mock_stage1_resnet18_256x256_2bs_3eps_01lr\ResNet_best_model.pth"
if (-not (Test-Path -LiteralPath $MockCkpt)) {
  throw "未找到 Mock 第一阶段权重：$MockCkpt"
}

python main.py `
  --dataset ISIC_2018_Task_3 `
  --data_root $MockDataRoot `
  --model ResNet_CHW_SAFS_TMSL `
  --model_deep 18 `
  --pretrained 1 `
  --ckpt_path $MockCkpt `
  --need_layer_name_list layer1 layer2 layer3 layer4 `
  --exp_name mock_stage2_resnet18_muscle `
  --patch_size 256 256 `
  --batch_size 2 `
  --num_workers 0 `
  --val_num_workers 0 `
  --epochs 1 `
  --base_lr 0.01 `
  --output_dir $MockOutputRoot `
  --seed 1234
```

## 模型与两阶段训练

### 模型名和深度

| 骨干族 | 第一阶段 `--model` | 第二阶段 `--model` | 推荐 `--model_deep` | 第二阶段特征层 |
|---|---|---|---:|---|
| ResNet-50 | `ResNet` | `ResNet_CHW_SAFS_TMSL` | `50` | `layer1 layer2 layer3 layer4` |
| VanillaNet-5 | `VanillaNet` | `VanillaNet_CHW_SAFS_TMSL` | `5` | `layer1 layer2 layer3` |
| Swin-T | `SwinTransformer` | `SwinTransformer_CHW_SAFS_TMSL` | `0` | `layer1 layer2 layer3 layer4` |

深度编码说明：

- ResNet MUSCLE 分支支持 18、34、50、101、152；当前基础 ResNet 工厂分支实际可运行 18、50、101、152，建议直接使用论文配置 50；
- VanillaNet 基础分支支持 5–13，但 MUSCLE 分支只支持 5–8；论文配置为 5；
- Swin Transformer 使用 `0/1/2` 分别表示 Tiny/Small/Base；论文配置为 0（Swin-T）。

输入大小应保持 `256 256`。MUSCLE 模块中的空间维度按 256×256 输入预设，改成其他尺寸可能导致全连接层维度不匹配。

### 预训练模式

| `--pretrained` | 含义 | `--ckpt_path` |
|---:|---|---|
| `0` | 随机初始化 | 忽略 |
| `1` | 从指定本地文件或 URL 初始化 | 必填 |
| `2` | 使用模型代码内置的 ImageNet-1K 官方 URL | 忽略并自动下载 |

正式训练第一阶段使用 `--pretrained 2`；第二阶段使用 `--pretrained 1` 和第一阶段生成的 `*_best_model.pth`。这不是断点续训：只载入模型参数，优化器和 epoch 会重新开始。

### 单组命令示例：ISIC + ResNet-50

第一阶段（500 epoch）：

```powershell
$IsicRoot = Join-Path $PWD "data\ISIC_2018_Task_3"
$OutputRoot = Join-Path $PWD "outputs"

python main.py `
  --dataset ISIC_2018_Task_3 `
  --data_root $IsicRoot `
  --model ResNet `
  --model_deep 50 `
  --pretrained 2 `
  --exp_name stage1_isic_resnet50_seed1234 `
  --patch_size 256 256 `
  --batch_size 16 `
  --num_workers 8 `
  --val_num_workers 2 `
  --epochs 500 `
  --base_lr 0.01 `
  --output_dir $OutputRoot `
  --seed 1234 `
  --deterministic 1
```

第二阶段（200 epoch）：

```powershell
$Stage1Ckpt = Join-Path $OutputRoot "ISIC_2018_Task_3\ResNet_50_pretrained2\stage1_isic_resnet50_seed1234_256x256_16bs_500eps_01lr\ResNet_best_model.pth"

python main.py `
  --dataset ISIC_2018_Task_3 `
  --data_root $IsicRoot `
  --model ResNet_CHW_SAFS_TMSL `
  --model_deep 50 `
  --pretrained 1 `
  --ckpt_path $Stage1Ckpt `
  --need_layer_name_list layer1 layer2 layer3 layer4 `
  --annealing_step 50 `
  --exp_name stage2_isic_resnet50_muscle_seed1234 `
  --patch_size 256 256 `
  --batch_size 16 `
  --num_workers 8 `
  --val_num_workers 2 `
  --epochs 200 `
  --base_lr 0.01 `
  --output_dir $OutputRoot `
  --seed 1234 `
  --deterministic 1
```

## 正式训练命令

下面的 PowerShell 函数包含完整的第一、第二阶段命令。每次调用都会顺序完成一组“数据集 × 骨干”实验，并自动把第一阶段最佳权重传给第二阶段。

论文配置为：输入 256×256、batch size 16、第一阶段 500 epoch、第二阶段 200 epoch、SGD、初始学习率 0.01、momentum 0.9、poly 学习率衰减、随机种子 1234。`main.py` 当前固定 weight decay 为 0.0001；论文对 Swin Transformer 使用 0.001，如需严格复现该项需先在代码中将其参数化或修改优化器设置。

先设置路径并定义函数：

```powershell
$env:CUDA_VISIBLE_DEVICES = "0"
$OutputRoot = Join-Path $PWD "outputs"
$IsicRoot = Join-Path $PWD "data\ISIC_2018_Task_3"

function Invoke-TwoStageTraining {
  [CmdletBinding()]
  param(
    [Parameter(Mandatory)]
    [ValidateSet("ISIC_2018_Task_3", "APTOS", "KvasirV2", "Chaoyang", "CheXpert")]
    [string]$Dataset,

    [Parameter(Mandatory)]
    [ValidateSet("ResNet", "VanillaNet", "SwinTransformer")]
    [string]$Family,

    [Parameter(Mandatory)]
    [int]$Depth,

    [string]$CheXpertTask = ""
  )

  switch ($Family) {
    "ResNet" {
      $baseModel = "ResNet"
      $muscleModel = "ResNet_CHW_SAFS_TMSL"
      $modelTag = "resnet$Depth"
      $layers = @("layer1", "layer2", "layer3", "layer4")
    }
    "VanillaNet" {
      $baseModel = "VanillaNet"
      $muscleModel = "VanillaNet_CHW_SAFS_TMSL"
      $modelTag = "vanillanet$Depth"
      $layers = @("layer1", "layer2", "layer3")
    }
    "SwinTransformer" {
      $baseModel = "SwinTransformer"
      $muscleModel = "SwinTransformer_CHW_SAFS_TMSL"
      $modelTag = "swint"
      $layers = @("layer1", "layer2", "layer3", "layer4")
    }
  }

  $dataArgs = @()
  if ($Dataset -eq "ISIC_2018_Task_3") {
    $dataArgs += @("--data_root", $IsicRoot)
  }
  elseif ($Dataset -eq "CheXpert") {
    if ([string]::IsNullOrWhiteSpace($CheXpertTask)) {
      throw "CheXpert 必须通过 -CheXpertTask 指定 Pneumonia、Edema 或 Fracture"
    }
    if ($CheXpertTask -notin @("Pneumonia", "Edema", "Fracture")) {
      throw "不支持的 CheXpert 任务：$CheXpertTask"
    }
    $dataArgs += @("--CheXpert_type", $CheXpertTask)
    $modelTag = "${modelTag}_$($CheXpertTask.ToLowerInvariant())"
  }

  $stage1Exp = "stage1_${Dataset}_${modelTag}_seed1234"
  $stage2Exp = "stage2_${Dataset}_${modelTag}_muscle_seed1234"
  $stage1Relative = "$Dataset\${baseModel}_${Depth}_pretrained2\${stage1Exp}_256x256_16bs_500eps_01lr\${baseModel}_best_model.pth"
  $stage1Ckpt = Join-Path $OutputRoot $stage1Relative

  $stage1Args = @(
    "--dataset", $Dataset
  ) + $dataArgs + @(
    "--model", $baseModel
    "--model_deep", $Depth
    "--pretrained", 2
    "--exp_name", $stage1Exp
    "--patch_size", 256, 256
    "--batch_size", 16
    "--num_workers", 8
    "--val_num_workers", 2
    "--epochs", 500
    "--base_lr", 0.01
    "--output_dir", $OutputRoot
    "--seed", 1234
    "--deterministic", 1
  )

  & python main.py @stage1Args
  if ($LASTEXITCODE -ne 0) {
    throw "第一阶段训练失败，退出码：$LASTEXITCODE"
  }
  if (-not (Test-Path -LiteralPath $stage1Ckpt)) {
    throw "未找到第一阶段最佳权重：$stage1Ckpt"
  }

  $stage2Args = @(
    "--dataset", $Dataset
  ) + $dataArgs + @(
    "--model", $muscleModel
    "--model_deep", $Depth
    "--pretrained", 1
    "--ckpt_path", $stage1Ckpt
    "--need_layer_name_list"
  ) + $layers + @(
    "--annealing_step", 50
    "--exp_name", $stage2Exp
    "--patch_size", 256, 256
    "--batch_size", 16
    "--num_workers", 8
    "--val_num_workers", 2
    "--epochs", 200
    "--base_lr", 0.01
    "--output_dir", $OutputRoot
    "--seed", 1234
    "--deterministic", 1
  )

  & python main.py @stage2Args
  if ($LASTEXITCODE -ne 0) {
    throw "第二阶段训练失败，退出码：$LASTEXITCODE"
  }
}
```

### ISIC 2018 Task 3：三类模型

```powershell
Invoke-TwoStageTraining -Dataset ISIC_2018_Task_3 -Family ResNet -Depth 50
Invoke-TwoStageTraining -Dataset ISIC_2018_Task_3 -Family VanillaNet -Depth 5
Invoke-TwoStageTraining -Dataset ISIC_2018_Task_3 -Family SwinTransformer -Depth 0
```

### APTOS 2019：三类模型

确认 `datasets/APTOS/APTOS_dataset.py` 中的 `base_dir` 后运行：

```powershell
Invoke-TwoStageTraining -Dataset APTOS -Family ResNet -Depth 50
Invoke-TwoStageTraining -Dataset APTOS -Family VanillaNet -Depth 5
Invoke-TwoStageTraining -Dataset APTOS -Family SwinTransformer -Depth 0
```

### KvasirV2：三类模型

确认 `datasets/Kvasir/KvasirV2_dataset.py` 中的 `base_dir` 后运行：

```powershell
Invoke-TwoStageTraining -Dataset KvasirV2 -Family ResNet -Depth 50
Invoke-TwoStageTraining -Dataset KvasirV2 -Family VanillaNet -Depth 5
Invoke-TwoStageTraining -Dataset KvasirV2 -Family SwinTransformer -Depth 0
```

### Chaoyang：三类模型

确认 `datasets/Chaoyang/Chaoyang_dataset.py` 中的 `base_dir` 后运行：

```powershell
Invoke-TwoStageTraining -Dataset Chaoyang -Family ResNet -Depth 50
Invoke-TwoStageTraining -Dataset Chaoyang -Family VanillaNet -Depth 5
Invoke-TwoStageTraining -Dataset Chaoyang -Family SwinTransformer -Depth 0
```

### CheXpert：三个任务 × 三类模型

确认 `datasets/CheXpert/CheXpert_dataset.py` 中的 `base_dir` 和三个任务的 `split.csv` 后运行：

```powershell
foreach ($Task in @("Pneumonia", "Edema", "Fracture")) {
  Invoke-TwoStageTraining -Dataset CheXpert -Family ResNet -Depth 50 -CheXpertTask $Task
  Invoke-TwoStageTraining -Dataset CheXpert -Family VanillaNet -Depth 5 -CheXpertTask $Task
  Invoke-TwoStageTraining -Dataset CheXpert -Family SwinTransformer -Depth 0 -CheXpertTask $Task
}
```

如需并行执行不同实验，请分配不同 GPU 和独立终端，不要让多个进程写入相同的 `exp_name` 目录。在两个独立 PowerShell 窗口中分别执行，例如窗口 1：

```powershell
$env:CUDA_VISIBLE_DEVICES = "0"
Invoke-TwoStageTraining -Dataset ISIC_2018_Task_3 -Family ResNet -Depth 50 *>&1 |
  Tee-Object -FilePath "isic_resnet.log"
```

窗口 2：

```powershell
$env:CUDA_VISIBLE_DEVICES = "1"
Invoke-TwoStageTraining -Dataset ISIC_2018_Task_3 -Family SwinTransformer -Depth 0 *>&1 |
  Tee-Object -FilePath "isic_swint.log"
```

## 输出与结果查看

输出目录由以下字段组成：

```text
<output_dir>/
└── <dataset>/
    └── <model>_<model_deep>_<预训练标记>/
        └── <exp_name>_<H>x<W>_<batch>bs_<epochs>eps_<lr>lr/
            ├── <model>_best_model.pth
            ├── epoch_<N>_acc_<ACC>.pth
            ├── epoch_<50倍数>.pth
            ├── log.txt
            ├── log/                 # TensorBoard 事件
            ├── result_csv/          # 每个 epoch 的预测结果
            └── code/                # 本次实验的代码快照
```

预训练标记规则：`--pretrained 0` 无后缀，`1` 为 `_pretrained`，`2` 为 `_pretrained2`。

训练结束后程序会自动载入验证集准确率最高的模型并在测试集评估。查看 TensorBoard：

```powershell
tensorboard --logdir $OutputRoot --port 6006
```

然后访问 `http://localhost:6006`。关键指标包括 accuracy、sensitivity、specificity、precision、F1-score；多分类任务还会输出 quadratic Cohen's kappa 和混淆矩阵。

## 参数说明

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--dataset` | `CheXpert` | `ISIC_2018_Task_3`、`APTOS`、`CheXpert`、`KvasirV2` 或 `Chaoyang` |
| `--CheXpert_type` | `Edema` | CheXpert 标签列/任务名 |
| `--data_root` | `None` | 当前仅对 ISIC 生效 |
| `--patch_size H W` | `256 256` | 输入尺寸；MUSCLE 建议固定 256×256 |
| `--model` | `ResNet_CHW_SAFS_TMSL` | 模型工厂名称 |
| `--model_deep` | `50` | 模型深度或 Swin 尺寸编码 |
| `--pretrained` | `2` | 0 随机初始化；1 指定权重；2 内置 ImageNet 权重 |
| `--ckpt_path` | 空 | `--pretrained 1` 时必填，可为本地路径或 URL |
| `--need_replace_module` | `0` | 最终测试载入最佳模型时是否移除键名中的 `module.` |
| `--need_layer_name_list` | `layer1 ... layer4` | MUSCLE 使用的阶段特征名 |
| `--annealing_step` | `50` | 证据损失中退火系数从 0 增至 1 的 epoch 数 |
| `--exp_name` | `cls` | 实验名称，参与输出目录命名 |
| `--epochs` | `200` | 训练轮数 |
| `--batch_size` | `16` | 训练 batch size；验证/测试固定为 1 |
| `--num_workers` | `8` | 训练 DataLoader 进程数 |
| `--val_num_workers` | `2` | 验证/测试 DataLoader 进程数 |
| `--output_dir` | `../save_dir` | 权重、日志、CSV 和代码快照根目录 |
| `--deterministic` | `1` | 1 使用确定性 cuDNN 设置；0 优先性能 |
| `--base_lr` | `0.01` | 初始学习率 |
| `--seed` | `1234` | Python、NumPy、PyTorch 和 worker 随机种子 |

## 常见问题

### 找不到数据文件

先核对数据集目录结构和大小写。只有 ISIC 接收 `--data_root`；其余数据集要修改对应 Python 文件中的 `base_dir` 或建立默认路径软链接。

### `--pretrained 1` 报错

该模式必须同时提供 `--ckpt_path`。第二阶段应传入同一数据集、同一骨干和同一深度的第一阶段 `*_best_model.pth`，不能把 MUSCLE 权重当作基础骨干权重。

### 无法下载 ImageNet 权重

`--pretrained 2` 会访问 PyTorch 或 VanillaNet 官方地址。可提前下载，再改用：

```powershell
python main.py ... --pretrained 1 --ckpt_path "D:\weights\imagenet_checkpoint.pth"
```

仓库的 `pretrained_weights/resnet50-11ad3fa6.pth` 可直接用于 ResNet-50 第一阶段。

### CUDA OOM

优先减小 `--batch_size`，例如 16 改为 8、4 或 2。不要为了省显存改变 MUSCLE 的 `--patch_size 256 256`，因为当前空间维度是按该尺寸构建的。

### Windows DataLoader 或多进程报错

先把 `--num_workers 0 --val_num_workers 0` 跑通。本文命令兼容 Windows PowerShell 5.1 和 PowerShell 7；若从仓库根目录以外运行，还需先用 `Set-Location` 切换到包含 `main.py` 的目录。

### 多 GPU 权重含 `module.` 前缀

程序自动在多卡环境使用 `DataParallel`。如果最终测试载入时报键名不匹配，可尝试 `--need_replace_module 1`。第一阶段权重传给第二阶段仍不匹配时，需先将 checkpoint 键名中的 `module.` 去掉。

### 实验目录已存在

程序会覆盖该目录下的 `code/` 快照，并继续在同一目录写日志和结果，但不会恢复优化器状态。重新训练时请使用新的 `--exp_name`，避免混合两次实验结果。

## 引用

如果本项目对您的研究有帮助，请引用：

```bibtex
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

本项目采用 [MIT License](LICENSE)。
