# Exp6: 基于 U-Net 的道路场景语义分割实验

本项目使用 PyTorch 从零实现基础 U-Net，用于 CamVid 道路场景语义分割。输入为 RGB 道路图像，输出为每个像素对应的语义类别。项目支持 GPU 训练，会在 CUDA 可用时自动使用 GPU。

## 项目结构

```text
.
├─ data/
│  └─ camvid/
│     ├─ images/
│     │  ├─ train/
│     │  ├─ val/
│     │  └─ test/
│     ├─ masks/
│     │  ├─ train/
│     │  ├─ val/
│     │  └─ test/
│     └─ class_dict.csv
├─ src/
│  ├─ dataset.py
│  ├─ model_unet.py
│  ├─ train.py
│  ├─ evaluate.py
│  ├─ predict.py
│  ├─ check_dataset.py
│  └─ utils.py
├─ configs/
│  └─ camvid_unet.yaml
├─ outputs/
│  ├─ figures/
│  ├─ predictions/
│  └─ logs/
├─ checkpoints/
├─ README.md
├─ requirements.txt
└─ .gitignore
```

## 环境安装

建议使用 Python 3.9 或更高版本。

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

如果需要指定 CUDA 版本安装 PyTorch，请参考 PyTorch 官网命令替换 `torch` 和 `torchvision` 的安装方式。

## 数据准备

将 CamVid 数据集整理为以下目录：

```text
data/camvid/images/train/
data/camvid/images/val/
data/camvid/images/test/
data/camvid/masks/train/
data/camvid/masks/val/
data/camvid/masks/test/
data/camvid/class_dict.csv
```

`class_dict.csv` 需要包含类别名称和颜色映射，格式示例：

```csv
name,r,g,b
Sky,128,128,128
Building,128,0,0
Pole,192,192,128
```

mask 应为 RGB 彩色标签图，每种颜色对应一个语义类别。代码会根据 `class_dict.csv` 将彩色 mask 转换为类别索引。

## 数据集检查

训练前建议先检查 CamVid 数据目录、图像数量、mask 数量、匹配关系和样例尺寸：

```bash
python src/check_dataset.py --config configs/camvid_unet.yaml
```

检查脚本会保存一张 image-mask 对比图：

```text
outputs/figures/dataset_check.png
```

如果目录不存在、文件数量不一致，或图像与 mask 无法一一匹配，脚本会给出明确报错。

## 配置说明

主要参数在 [configs/camvid_unet.yaml](configs/camvid_unet.yaml) 中修改：

```yaml
data:
  root_dir: data/camvid
  image_size: [256, 256]

train:
  epochs: 50
  batch_size: 4
  learning_rate: 0.001
```

显存较小时可以减小 `batch_size` 或 `image_size`。

## 训练

```bash
python src/train.py --config configs/camvid_unet.yaml
```

训练过程会保存：

- 最优模型：`checkpoints/best_unet.pth`
- 最后一轮模型：`checkpoints/last_unet.pth`
- 训练日志：`outputs/logs/train_log.csv`
- loss 和 mIoU 曲线：`outputs/figures/training_curves.png`

## 评估

在测试集上评估 Pixel Accuracy 和 Mean IoU：

```bash
python src/evaluate.py --config configs/camvid_unet.yaml --checkpoint checkpoints/best_unet.pth --split test
```

也可以评估验证集：

```bash
python src/evaluate.py --config configs/camvid_unet.yaml --checkpoint checkpoints/best_unet.pth --split val
```

评估结果会保存到 `outputs/logs/test_metrics.json` 或 `outputs/logs/val_metrics.json`。

## 预测可视化

保存原图、真实 mask、预测 mask 的对比图：

```bash
python src/predict.py --config configs/camvid_unet.yaml --checkpoint checkpoints/best_unet.pth --split test --num-samples 8
```

输出文件位于：

- 预测彩色 mask：`outputs/predictions/*_pred_mask.png`
- 对比可视化图：`outputs/predictions/*_comparison.png`

## 评价指标

本实验实现了两个常用语义分割指标：

- Pixel Accuracy：所有像素中预测正确的比例
- Mean IoU：各类别交并比的平均值

对应代码位于 [src/utils.py](src/utils.py)。

## 模块说明

- [src/dataset.py](src/dataset.py)：CamVid 数据集读取、图像和 mask 预处理
- [src/model_unet.py](src/model_unet.py)：基础 U-Net 网络结构
- [src/train.py](src/train.py)：训练、验证、保存 checkpoint 和曲线
- [src/evaluate.py](src/evaluate.py)：加载模型并计算 Pixel Accuracy、Mean IoU
- [src/predict.py](src/predict.py)：预测并保存可视化结果
- [src/check_dataset.py](src/check_dataset.py)：检查数据集目录、数量、匹配关系和样例可视化
- [src/utils.py](src/utils.py)：配置读取、颜色映射、指标计算、绘图工具
