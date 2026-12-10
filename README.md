# Astra

## CIFAR-100 分类头修复

`birdnn_snes` 采用 BIRDNN-FT 的激活差异定位思路和 Gen11 的按类统计，在已训练 ViT 中定位 `classifier.weight` 和 `classifier.bias` 中的可修改位置。它缓存分类头输入的 CLS 特征，将正确与错误样本的标准化激活均值差和同一类别内的差异结合，并按该类的漏判、误判数量加权。`--selection` 或 `--parameters` 可进一步限制允许的范围。

每个搜索块选出至多 `top_k` 个位置。SNES 对高斯分布做镜像采样，根据候选的加权分类间隔损失更新均值和尺度。可以选择两种参数化方式。

- `coordinate_mode="independent"` 为每个入选位置搜索独立系数，另有一个跨类别共享的漏判与误判对比系数。
- `coordinate_mode="class_directions"` 为每个入选类别搜索两个系数，分别控制漏判与误判的特征对比方向、已有分类权重的增益，另有一个共享对比系数。`whiten_contrast=true` 用训练 CLS 的正则化协方差校正相关特征对方向的影响。

`recovery_weight` 控制原错分组在损失中的权重。启用多个 `blocks` 时，每块根据上一块的诊断集最佳模型重新定位，所有修改仍受相对原始权重的 `--radius` 约束。整个过程仅使用前向计算。

默认在训练划分的诊断集上搜索，用完整验证集的 Top-1 回选，平局取交叉熵较低者。原模型也参与回选。`--max-evaluations` 限制诊断目标的评估次数，验证回选次数另记在 `validation_checks`，特征提取规模按样本数记录。预算不足一代时返回起点。

### 运行

在仓库根目录安装 `cifar100/requirements.txt` 中的依赖，使用 `cifar100.manage prepare-task` 生成的任务目录。下面的命令使用本次 `vit_ridge` 实验选定的参数，从 40,000 张训练图估计修复方向，将获选模型冻结到 `--output` 下的 `model/`，再进行最终评估。

```bash
python -m cifar100.run --method heuristics --algorithm birdnn_snes \
  --task "$TASK" --output "$OUTPUT" --device auto \
  --training-data train --seed 0 --max-evaluations 1135 --radius 0.018 \
  --algorithm-config cifar100/configs/birdnn_snes_vit_ridge.json
python -m cifar100.manage evaluate --run "$OUTPUT" --device auto
```

`--algorithm-config` 接受 JSON 文件，支持 `top_k`、`population`（至少为 4 的偶数）、`batch_size`（搜索小批量）、`sigma`（相对半径的初始尺度）、`blocks` 和 `recovery_weight`。命令行的 `--batch-size` 单独控制 ViT 特征提取。`selection.json` 记录各块定位坐标的并集，`summary.json` 记录实际改动数、搜索轨迹和验证结果，`evaluation.json` 给出冻结模型与起点的验证集、测试集对照。

### vit_ridge 实测结果

在分层留出的 10,000 张验证图上比较了 46 组配置与种子。按验证 Top-1 选出权重并冻结后，在 CIFAR-100 官方测试集上评估一次。

| 划分 | 图像数 | 起点 Top-1 | 修复后 Top-1 | 原错改对 | 原对改错 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 验证集 | 10,000 | 83.52% | 85.22% | 327 | 157 |
| 官方测试集 | 10,000 | 83.58% | 84.89% | 310 | 179 |

本次实际更新 55,743 个权重和 84 个偏置，涉及模型总参数的 0.065%。测试集交叉熵从 4.0292 变为 4.1200。完整划分指标、权重校验值和各组验证结果见[实验记录](cifar100/results/birdnn_snes_vit_ridge.json)。

全量实验用仓库 ViT 前向的 CuPy 实现提取 CLS，用 NumPy 搜索和评分。在 8 张验证图上另用原生 PyTorch 核对，修复模型的 Top-1 全部一致，logits 最大绝对误差为 0.00000221。上面的复现命令使用原生 PyTorch 提取特征。
