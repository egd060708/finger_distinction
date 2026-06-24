# Finger Distinction

指纹识别课程实验工程。当前包含两条路线：

1. 传统视觉方法：完成指纹 ROI 定位、方向场估计、增强、二值化、骨架细化、细节点提取和匹配，并输出各步骤效果图。
2. 深度学习方法：复用传统方法导出的稳定 ROI，构造同类/异类样本对，训练 Siamese CNN 直接输出两张指纹属于同一手指的概率。

详细路线文档：

- [传统算法实现与改进总结](docs/algorithm_evolution.md)
- [深度学习识别路线](docs/deep_learning_route.md)
- [实现计划](docs/implementation_plan.md)

## 环境

推荐使用 conda：

```powershell
conda env create -f environment.yml
conda activate finger-distinction
```

也可以在已有 Python 环境中安装依赖：

```powershell
pip install -r requirements.txt
```

传统流程主要依赖：

```text
numpy
scipy
scikit-image
Pillow
matplotlib
```

深度学习流程额外依赖：

```text
torch
torchvision
```

如果 base 环境中出现 `numpy.dtype size changed` 之类错误，通常是用户目录里的 pip 包覆盖了 conda 包。传统算法脚本已经主动屏蔽 user-site；也可以手动执行：

```powershell
$env:PYTHONNOUSERSITE=1
python scripts/gui_traditional.py
```

## 传统算法流程

启动 GUI：

```powershell
python scripts/gui_traditional.py
```

处理一个数据集子目录：

```powershell
python scripts/run_traditional.py --dataset datasets/FVC2004/DB1_B --max-fingers 3 --impressions 1 2 3
```

处理并匹配一对图片：

```powershell
python scripts/run_traditional.py --image-a datasets/FVC2004/DB1_B/101_1.tif --image-b datasets/FVC2004/DB1_B/101_2.tif
```

指定输出目录：

```powershell
python scripts/run_traditional.py --dataset datasets/FVC2004/DB1_B --output outputs/traditional/demo_db1
```

使用严格匹配模式：

```powershell
python scripts/run_traditional.py --image-a datasets/fingerprint_bitmaps/10_1.bmp --image-b datasets/fingerprint_bitmaps/10_2.bmp --match-mode strict --accept-threshold 0.27
```

评估 `fingerprint_bitmaps`：

```powershell
python scripts/evaluate_dataset.py --dataset datasets/fingerprint_bitmaps --impressions 1 2 3 4 --match-mode strict --thresholds 0.27
```

传统算法默认输出到：

```text
outputs/traditional/<timestamp>/
outputs/gui/<timestamp>/
```

主要输出包括：

```text
stages/*_original.png
stages/*_mask.png
stages/*_normalized_clahe.png
stages/*_orientation.png
stages/*_gabor_enhanced.png
stages/*_binary.png
stages/*_skeleton.png
minutiae/*_minutiae.png
matches/*_match.png
summary.csv
```

## 深度学习流程

深度学习路线的目标是减少传统算法中 `balanced` 和 `strict` 两套策略的取舍问题，让模型学习一个统一的同异类判别分数。

整体流程：

```text
原始指纹图像
  -> 传统方法定位并对齐 ROI
  -> 导出固定尺寸训练图像
  -> 构造 same/different 图像对
  -> 训练 Siamese CNN
  -> 输出 same probability
```

### 1. 导出 ROI 训练数据

```powershell
python scripts/export_deep_dataset.py --stage normalized --size 224
```

默认输出：

```text
data/processed/deep/
data/manifests/deep_samples.csv
data/manifests/deep_samples.report.json
```

可选 ROI 阶段：

```powershell
python scripts/export_deep_dataset.py --stage aligned
python scripts/export_deep_dataset.py --stage normalized
python scripts/export_deep_dataset.py --stage enhanced
```

### 2. 生成同类/异类样本对

```powershell
python scripts/make_deep_pairs.py --negative-multiplier 2
```

默认输出：

```text
data/manifests/deep_pairs.csv
data/manifests/deep_pairs.stats.json
```

样本划分按“手指身份”进行，而不是按图片随机划分，避免同一根手指同时出现在训练集和测试集。

身份规则：

```text
FVC / fingerprint_bitmaps:
  数据集子路径 / 文件名前缀

CrossMatch_Sample_DB / UareU_sample_DB:
  数据集子路径 / 人员编号_手指编号
```

示例：

```text
FVC2004/DB1_B/101_1.tif      -> FVC2004/DB1_B/101
FVC2004/DB2_B/101_1.tif      -> FVC2004/DB2_B/101
CrossMatch_Sample_DB/012_3_1 -> CrossMatch_Sample_DB/012_3
```

### 3. 训练 Siamese CNN

默认轻量模型：

```powershell
python scripts/train_siamese.py --backbone tiny --epochs 30 --batch-size 32
```

ResNet18 模型：

```powershell
python scripts/train_siamese.py --backbone resnet18 --epochs 40 --batch-size 16
```

默认输出：

```text
models/fingerprint_siamese.pt
models/fingerprint_siamese.report.json
```

当前实现不联网下载预训练权重，`resnet18` 默认从头训练。

### 4. 评估深度学习模型

```powershell
python scripts/evaluate_siamese.py --split test
```

重点关注：

```text
accuracy
same_accuracy
different_accuracy
precision
f1
tp / fp / tn / fn
```

其中：

```text
same_accuracy      = 同类识别准确率 / 正样本召回率
different_accuracy = 异类识别准确率 / 负样本正确拒绝率
```

课程目标可以写成：

```text
same_accuracy >= 90%
different_accuracy >= 90%
```

## 数据集

当前 `datasets` 下已可用的数据包括：

```text
CrossMatch_Sample_DB
fingerprint_bitmaps
FVC2000
FVC2002
FVC2004
UareU_sample_DB
```

深度学习脚本会递归扫描 `datasets` 下的 `tif/tiff/bmp/png/jpg/jpeg` 文件。

## 说明

传统 matcher 是课程实验级的简化细节点匹配器，用于展示完整流程、保存中间效果图，并分析传统方法在形变、旋转、局部缺失下的局限。

深度学习路线目前采用“传统 ROI + Siamese CNN”的组合。YOLO 更适合做 ROI 或核心区域检测，后续如果需要，可以用传统 ROI 生成伪标签，再人工校正一部分样本后训练 YOLO 替换 ROI 定位模块。

