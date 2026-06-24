# 深度学习识别路线

## 目标

传统算法当前需要在 `balanced` 和 `strict` 两种策略之间取舍：前者更容易接受同类样本，后者更能抑制异类误接收。深度学习路线的目标是学习一个统一的同异类判别分数，使同类识别准确率和异类识别准确率都尽量达到 90% 以上。

## 总体流程

```text
原始指纹图像
  -> 传统方法定位并对齐 ROI
  -> 导出固定尺寸训练图像
  -> 构造同类/异类图像对
  -> Siamese CNN 训练验证模型
  -> 输出 same probability
```

第一版不使用 YOLO。YOLO 更适合目标检测，可以后续替换 ROI 定位模块；当前数据集没有 ROI 框标注，直接训练 YOLO 成本较高。现阶段先复用已有传统 ROI，可以更快形成可训练、可评估的闭环。

## 身份标签规则

正负样本构造必须避免把不同数据集或不同子库里的同名文件前缀误认为同一根手指。

当前实现采用：

```text
FVC / fingerprint_bitmaps:
  数据集子路径 / 文件名前缀

CrossMatch_Sample_DB / UareU_sample_DB:
  数据集子路径 / 人员编号_手指编号
```

例如：

```text
FVC2004/DB1_B/101_1.tif        -> FVC2004/DB1_B/101
FVC2004/DB2_B/101_1.tif        -> FVC2004/DB2_B/101
CrossMatch_Sample_DB/012_3_1   -> CrossMatch_Sample_DB/012_3
```

## 已实现脚本

### 1. 导出深度学习 ROI 数据

```powershell
python scripts/export_deep_dataset.py --stage normalized --size 224
```

默认输出：

```text
data/processed/deep/
data/manifests/deep_samples.csv
data/manifests/deep_samples.report.json
```

`--stage normalized` 使用传统流程中的 CLAHE 归一化 ROI。也可以切换：

```powershell
python scripts/export_deep_dataset.py --stage aligned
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

划分方式是按身份划分，而不是按图片划分，避免同一根手指同时出现在训练集和测试集。

### 3. 训练 Siamese CNN

```powershell
python scripts/train_siamese.py --backbone tiny --epochs 30 --batch-size 32
```

默认输出：

```text
models/fingerprint_siamese.pt
models/fingerprint_siamese.report.json
```

如果希望使用 ResNet18 骨干：

```powershell
python scripts/train_siamese.py --backbone resnet18 --epochs 40 --batch-size 16
```

当前实现不联网下载预训练权重，因此 `resnet18` 默认是从头训练。若后续希望使用 ImageNet 预训练权重，可以再扩展加载本地权重。

### 4. 单独评估模型

```powershell
python scripts/evaluate_siamese.py --split test
```

输出重点指标：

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

## 5. 三种预处理方案对比实验

### 5.1 提出问题的背景

在 Siamese CNN 训练之前，原始指纹图像需要经过预处理导出为固定尺寸的训练图像。传统流程中有不同的预处理策略可选，核心问题是：

> **不同预处理方式对模型最终识别能力有多大影响？哪种预处理最适合 Siamese 指纹验证任务？**

### 5.2 三种预处理方案

为回答上述问题，设计了三种预处理方案进行对照实验：

| 方案 | 预处理流程 | 特点 |
|------|-----------|------|
| **normalized** | CLAHE 归一化 ROI（无前景掩膜） | 保留完整矩形区域，不做前景/背景分离 |
| **deep_rect** | 前景矩形 ROI + CLAHE | 用前景 mask 定位指纹区域，裁切为矩形后 CLAHE 增强 |
| **deep_soft_mask** | 软掩膜 ROI + CLAHE | 在前景 mask 基础上做高斯羽化，平滑过渡前景/背景边界 |

统一参数：
- Backbone: Tiny（4 层 CNN + embedding_dim=128）
- 输入尺寸: 224×224 灰度图
- 训练 Epochs: 30（normalized, soft_mask）、~23（rect，训练中断后追加 10 轮，最佳在 epoch 3）
- 优化器: AdamW (lr=1e-3, weight_decay=1e-4)
- 损失函数: BCEWithLogitsLoss

### 5.3 三种方案测试集最终结果

> **评测时间**：2026-06-24，均为各模型最新 checkpoint

| 指标 | normalized_tiny | rect_tiny | soft_mask_tiny |
|------|:---:|:---:|:---:|
| **Accuracy** | **0.9095** 🥇 | 0.9089 🥈 | 0.8949 🥉 |
| **Same Acc（同类）** | 0.9000 | **0.9321** 🥇 | 0.9152 🥈 |
| **Diff Acc（异类）** | **0.9143** 🥇 | 0.8973 🥈 | 0.8848 🥉 |
| **Precision** | **0.8400** 🥇 | 0.8195 🥈 | 0.7989 🥉 |
| **F1 Score** | 0.8690 🥈 | **0.8722** 🥇 | 0.8531 🥉 |
| **平衡分** min(Same,Diff) | **0.9000** 🥇 | 0.8973 🥈 | 0.8848 🥉 |

### 5.4 混淆矩阵分析

| | normalized_tiny | rect_tiny | soft_mask_tiny |
|------|:---:|:---:|:---:|
| TP（正确接受同指） | 1008 | **1044** | 1025 |
| FP（误接受异指） | **192** | 230 | 258 |
| TN（正确拒绝异指） | **2048** | 2010 | 1982 |
| FN（漏检同指） | 112 | **76** | 95 |
| 正样本漏检率 | 10.0% | **7.3%** | 8.5% |
| 负样本误报率 | **8.6%** | 10.3% | 11.5% |

### 5.5 结论：为什么 normalized 综合最优？

#### 发现 1：ROI 提取引入了边界伪影，反而损害了异类区分

`deep_soft_mask` 的异类准确率（0.8848）和误报数（FP=258）都是最差的。软掩膜虽然避免了硬边界的锯齿，但引入的高斯羽化在边界附近产生了人工纹理——这些纹理对同指是一致的（所以 same acc 不差），但对异指却是干扰信号。CNN 可能学到了"边界过渡模式"而非真正的指纹特征。

`deep_rect` 去掉了软掩膜的羽化，改用纯矩形裁切，异类区分有所改善（diff=0.8973），但矩形 ROI 裁切位置在不同图像间不完全一致，仍有边界不一致性问题。

#### 发现 2：简单归一化反而保留了最多有效信息

`normalized` 不裁切前景，直接对整个对齐后的图像做 CLAHE 归一化。这样做：
- 没有边界伪影问题
- 保留了完整的全局脊线流向（方向场信息）
- 背景区域经过 CLAHE 归一化后变为均匀噪声，CNN 可以轻松忽略

结果：异类误报最少（FP=192），正负样本平衡度最高（min(same,diff)=0.9000）。

#### 发现 3：rect_tiny 偏向"接受型"，适合不同场景

`rect_tiny` 的正样本召回最高（same=0.9321）、漏检最少（FN=76），但代价是误报略多（FP=230）。这类似传统算法中 `balanced` 模式的角色——宁可多接受也要少漏检。

### 5.6 三种方案适用场景

| 场景 | 推荐方案 | 原因 |
|------|---------|------|
| 追求总体准确率 | **normalized_tiny** | 正负平衡最好，误报最少 |
| 高安全性（不可漏检） | **rect_tiny** | 同指识别率最高 93.2% |
| 研究基线 | **normalized_tiny** | 预处理最简单，结果最稳定 |

## 6. 深入分析：为什么简单的 normalized 反而最好？

### 6.1 核心悖论

直觉上，`deep_soft_mask` > `deep_rect` > `normalized` 应该是预处理质量的排序——软掩膜做了最多的"智能"处理（前景分离 + 羽化 + CLAHE），而 normalized 几乎什么都没做。但实验结果恰好相反。

> **预处理越复杂，异类区分能力越差。**

### 6.2 数据揭示的模式

将三种方案的 Same Acc 和 Diff Acc 放在一起看，规律非常清晰：

```text
              Same Acc    Diff Acc    Gap (Same - Diff)
normalized    0.9000      0.9143      -0.0143  ← 负样本甚至更好
rect          0.9321      0.8973      +0.0348
soft_mask     0.9152      0.8848      +0.0304
```

关键发现：

1. **ROI 方案（rect/soft_mask）的 Same Acc 都更高** — 说明 ROI 预处理确实帮助模型学到了"同一手指看起来一样"的信息。
2. **但 Diff Acc 都更低** — 说明 ROI 预处理损害了模型区分不同手指的能力。
3. **normalized 的 Diff > Same** — 这是唯一一个"拒绝异类比接受同类更准"的方案，说明它学到的是真正具有普适性的指纹特征，而非预处理带来的捷径特征。

### 6.3 根因分析：ROI 边界伪影 = 双刃剑

#### 软掩膜（soft_mask）的问题

软掩膜流程：前景 mask → 形态学闭运算 → 膨胀 → 高斯羽化 → 前景与背景加权混合。

经过这系列操作后，指纹图像在边界附近出现了**平滑的强度过渡带**。这个过渡带：

```text
指纹前景 ──[高斯羽化过渡]──→ 填充背景
    ↑                          ↑
  真实脊线                   ~65% 高斯模糊 + 35% 中值填充
```

- **对同指是加分项**：同一手指不同采集图像，经过相同的软掩膜处理后，边界过渡带的形状/位置/强度分布高度相似。CNN 学到了"过渡带模式匹配"这条捷径，Same Acc 因此被抬高到 0.9152。
- **对异指是干扰项**：不同手指的指纹区域形状不同，过渡带也不同。但 CNN 在训练时已经习惯了用过渡带来辅助判断，遇到异指时过渡带的差异反而成了**误导信号**——模型可能把"过渡带不同"当作"指纹不同"的证据，而非聚焦于脊线纹理本身。

#### 矩形 ROI（deep_rect）的问题

`deep_rect` 去掉了羽化，但对前景 mask 做了膨胀 + 裁切。问题在于：

1. **裁切边界不一致**：不同采集图像的前景 mask 大小/位置不同，裁切出的矩形区域也不同。同一手指不同采集的矩形 ROI 覆盖范围有差异，CNN 需要额外学习适应这种偏移。
2. **边缘仍存在不连续**：即使没有羽化，矩形裁切的硬边界处仍然有从指纹到纯黑/填充背景的跳变，这种跳变在不同图像间的位置不同，制造了不稳定特征。

#### normalized 为什么没有这些问题？

`normalized` 流程：对齐 ROI → 规范化到零均值单位方差 → CLAHE 自适应直方图均衡 → 缩放到 uint8。

关键区别：

1. **没有前景/背景分离**：整张图统一处理，不存在边界过渡带。
2. **背景被 CLAHE 均匀化**：CLAHE 在背景区域（低方差、低信息量）输出的几乎是平坦噪声，CNN 在训练早期就能学会忽略背景——不需要额外标签，梯度自然会引导卷积核聚焦于有脊线纹理的前景区域。
3. **保留了完整的全局脊线流向**：方向场是区分指纹的关键全局特征。normalized 保留了从图像一端到另一端的完整脊线流，ROI 裁切可能截断边缘的脊线。

### 6.4 本质总结

```text
┌─────────────────────────────────────────────────────┐
│  ROI 预处理本质上是在替 CNN 做"前景/背景分离"决策    │
│                                                     │
│  但 CNN 本身就有能力学会忽略均匀噪声区域              │
│  人工分离反而引入了边界伪影，成为 CNN 的捷径特征     │
│  捷径特征帮助了训练集，损害了泛化能力                 │
└─────────────────────────────────────────────────────┘
```

这与传统算法的逻辑完全不同：传统算法需要显式的前景分割来约束细节点搜索空间，而 CNN 的卷积核天然具有局部感受野，通过梯度下降可以自动学会关注有意义的纹理区域、忽略均匀背景。**给 CNN 更多原始信息（完整对齐图像），比替它做"智能裁剪"更好。**

## 7. 进一步优化方案

基于以上分析，提出以下优化方向，按优先级排序：

### 7.1 短期可落地（1-2 天）

#### 方案 A：Ensemble — normalized + rect

| 输入 | 模型 | 作用 |
|------|------|------|
| normalized 图像 | normalized_tiny | 提供低误报（diff=0.9143） |
| rect 图像 | rect_tiny | 提供高召回（same=0.9321） |

融合策略：
- **AND 模式**（高安全性）：两个模型都判 same 才接受，预期大幅降低 FP
- **OR 模式**（高召回）：任一模型判 same 即接受，预期进一步提升 same acc
- **加权平均**：`score = α × score_norm + (1-α) × score_rect`，扫 α 找最优

预期效果：Accuracy 有望达到 **0.92+**。

#### 方案 B：针对 rect/soft_mask 加强数据增强

ROI 方案的问题在于模型学到了边界伪影。可以尝试：
- **随机裁切偏移**（RandomResizedCrop）：让边界位置在训练中随机变化，迫使模型不能依赖固定边界
- **边界噪声注入**：在图像边缘随机添加高斯噪声，破坏边界伪影的一致性
- **MixUp/CutMix**：在训练中混合不同图像，进一步破坏边界捷径

### 7.2 中期方案（3-5 天）

#### 方案 C：ResNet18 骨干对比

当前实验仅用 Tiny（4 层 CNN，约 0.2M 参数）。ResNet18（约 11M 参数）有更强的特征提取能力，可能：
- 更好地学习旋转/平移不变性
- 自动学习类似"前景注意"的机制
- 更不容易过拟合到边界伪影

已有初步实验数据：
- `normalized_resnet18`（smoke test, 仅 1 epoch）：不具参考性
- 建议完整训练 40 epoch 后对比

#### 方案 D：更换损失函数 — Contrastive Loss / Triplet Loss

当前 BCEWithLogitsLoss 是逐对分类，模型只需学会"这对是 same 还是 diff"。对比损失可以显式优化嵌入空间：

```text
Contrastive Loss:
  L = y × D² + (1-y) × max(0, margin - D)²

Triplet Loss:
  L = max(0, D(anchor, positive) - D(anchor, negative) + margin)
```

优势：
- 直接优化嵌入向量的相对距离
- 更符合指纹验证的实际使用场景（1:N 检索）
- 天然适合 hard negative mining

#### 方案 E：注意力机制

在 Tiny 骨干中插入轻量级空间注意力（如 CBAM 或 SE block），帮助模型：
- 自动聚焦于脊线纹理丰富的区域
- 抑制背景噪声
- 不依赖人工 ROI 就能实现软注意力

### 7.3 长期方案（1 周以上）

#### 方案 F：多尺度 / 多区域融合

```text
输入图像 (224×224)
  ├─ 全图 normalized → CNN → embedding_global
  └─ 中心区域 crop → CNN → embedding_local
       ↓
  concat → fusion head → score
```

同时利用全局脊线流向和局部细节纹理，兼顾 normalized 的低误报和 rect 的高召回。

#### 方案 G：自监督预训练

使用 SimCLR 或 MoCo 在未标注指纹数据上预训练骨干网络，再在下游配对任务上微调。好处：
- 骨干网络先学到指纹纹理的通用表示
- 减少对预处理方式的依赖
- 在标注数据有限时尤其有效

### 7.4 优化路线图

```text
当前 best: normalized_tiny, Accuracy=0.9095, min(S,D)=0.9000
    │
    ├─ 第一步：Ensemble (方案 A)
    │   预期: Accuracy 0.92+, min(S,D) 0.91+
    │
    ├─ 第二步：ResNet18 完整训练 (方案 C)
    │   预期: Accuracy 0.93+, min(S,D) 0.92+
    │
    └─ 第三步：Contrastive Loss + 注意力 (方案 D+E)
        预期: Accuracy 0.94+, min(S,D) 0.93+
```

