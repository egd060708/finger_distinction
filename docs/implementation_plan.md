# 指纹识别实现路线

## 目标

本项目优先完成实验一要求的传统视觉指纹识别流程：图像预处理、增强、二值化、细化、端点/三叉点提取，并输出每个阶段的可视化结果，便于 GUI 演示和课程报告撰写。深度学习方案暂作为后续扩展，不作为当前主线。

## 当前数据

本仓库已有 `datasets/FVC2000`、`datasets/FVC2002`、`datasets/FVC2004`，每个年份下包含若干 FVC B 子库。FVC 文件名形如 `101_1.tif`，其中 `101` 是当前子库内的手指前缀，`1` 是采集序号。

标签判断需要同时考虑数据库文件夹和文件名前缀。只有同一文件夹下相同前缀的图片才属于同一个手指；不同文件夹即使前缀相同，也应视为不同手指。

## 传统算法管线

1. 读取灰度指纹图像。
2. 使用块方差进行前景分割，得到原始 ROI mask。
3. 根据前景主轴旋转指纹，使手指方向尽量统一。
4. 使用旋转后前景包围盒裁剪有效区域，并缩放/填充到统一画布，得到规范化 ROI。
5. 对规范化 ROI 做灰度归一化和 CLAHE 对比度增强。
6. 分块估计方向场，并输出方向场叠加图。
7. 使用方向引导的 Gabor 滤波增强脊线，作为报告展示图。
8. 对 CLAHE 图使用局部阈值提取暗脊线，并结合 ROI 去除背景。
9. 形态学清理孤立区域和小孔洞。
10. 骨架细化，得到单像素宽脊线。
11. 使用 crossing number 提取端点和三叉点。
12. 剔除边界附近、距离过近的伪细节点。
13. 使用细节点局部结构描述子与 RANSAC 几何验证得到细节点几何分。
14. 融合方向场一致性和脊线相关性，得到最终混合匹配分数。

当前提供两种匹配模式：

- `balanced`：默认模式，方向场和细节点共同贡献，适合 GUI 展示和观察同指匹配。
- `strict`：严格模式，分数更依赖“细节点几何分与方向场同时成立”，可显著降低误收。

## 输出内容

默认输出到 `outputs/traditional/<时间戳>/`：

- `stages/`：每张输入图的阶段结果。
- `minutiae/`：端点与三叉点叠加图。
- `matches/`：匹配连线可视化。
- `summary.csv`：匹配分数、标签和预测结果。
- `metrics.txt`：同指/异指均值、最佳阈值、混淆矩阵等。
- `score_distribution.png`：同指和异指分数分布图。

这些图片可以直接用于报告中的“预处理效果”“特征提取效果”“匹配结果分析”部分。

## 环境建议

推荐使用 conda：

```bash
conda env create -f environment.yml
conda activate finger-distinction
```

如果当前 Python 环境已经安装依赖，也可以直接运行：

```bash
pip install -r requirements.txt
```

## 当前实现入口

启动 GUI：

```bash
python scripts/gui_traditional.py
```

处理并匹配一个数据库的少量样本：

```bash
python scripts/run_traditional.py --dataset datasets/FVC2004/DB1_B --max-fingers 3 --impressions 1 2 3
```

处理单对图像：

```bash
python scripts/run_traditional.py --image-a datasets/FVC2004/DB1_B/101_1.tif --image-b datasets/FVC2004/DB1_B/101_2.tif
```

跨 FVC 子库轻量评估：

```bash
python scripts/evaluate_fvc.py --max-fingers 3 --impressions 1 2 3
```

评估 `fingerprint_bitmaps`：

```bash
python scripts/evaluate_dataset.py --dataset datasets/fingerprint_bitmaps --impressions 1 2 3 4 --match-mode strict --thresholds 0.27
```

在 `fingerprint_bitmaps` 全量 84 张图、3486 对 pair 上，严格模式阈值 `0.27` 的验证结果为 `97.42%` accuracy、`79.03%` precision、`38.89%` recall。阈值 `0.20` 时 accuracy 为 `90.85%`，recall 提升到 `69.84%`。

## 后续扩展

- 继续优化核心点/奇异点检测，用真正的指纹 core 替代当前主轴与包围盒规范化。
- 接入 SourceAFIS 或 NBIS 作为更强的传统匹配器基线。
- 在数据扩充后尝试 Siamese/Triplet 网络或 MinutiaeNet 风格的深度细节点检测。
