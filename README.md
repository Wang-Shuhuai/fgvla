# 2024_FGVLA 实验说明

本目录是 `2024_FGVLA` 方法在四个遥感图文检索数据集上的统一训练与测试入口。当前脚本已经支持：

1. 四数据集标注准备。
2. 训练集 noisy correspondence 微调，噪声比例覆盖 0%-90%。
3. 主实验、测试集噪声鲁棒性、zero-shot、场景错误率和错误案例可视化。

## 目录约定

方法目录：

```bash
/data0/home/lc/wsh/crossmodel/compared_method/hsw/hsw/2024_FGVLA
```

原始数据目录：

```text
hsw/Dataset/
  rsicd/annotations/{train,val,test}.json
  rsitmd/annotations/{train,val,test}.json
  ucm/annotations/{train,val,test}.json
  nwpu/annotations/{train,val,test}.json
```

整理后的标注目录：

```text
prepared_data/finetune/
```

训练噪声命名：

```text
rsicd_train.json          # nc00，干净训练集
rsicd_nc01_train.json     # 10% 训练 caption 随机打乱
...
rsicd_nc09_train.json     # 90% 训练 caption 随机打乱
rsicd_val.json            # 干净验证集
rsicd_test.json           # 干净测试集
```

注意：只有 `train` 会被打乱，`val/test` 永远保持原始干净对应关系。

## 数据准备

准备四个数据集和全部训练噪声版本：

```bash
bash exec/prepare_four_datasets.sh
```

只准备指定数据集：

```bash
python scripts/prepare_four_datasets.py --datasets rsicd rsitmd
```

只准备指定噪声等级：

```bash
python scripts/prepare_four_datasets.py --noise-levels 0 1 2 3 4 5
```

数据准备会生成：

- `prepared_data/finetune/<dataset>_train.json`
- `prepared_data/finetune/<dataset>_ncXX_train.json`
- `prepared_data/finetune/<dataset>_val.json`
- `prepared_data/finetune/<dataset>_test.json`
- `prepared_data/finetune/<dataset>_label_map.json`
- `prepared_data/noisy_json/`，保存噪声版本和被打乱 index

## 噪声微调训练

训练四个数据集在 0%-90% 噪声下的全部 checkpoint：

```bash
CARD=5 bash exec/run_all_four_datasets.sh
```

默认组合：

```text
datasets: rsicd rsitmd ucm nwpu
noise:    0 1 2 3 4 5 6 7 8 9
```

可缩小范围：

```bash
DATASETS="rsicd ucm" NOISE_LEVELS="0 1 2 3 4 5" CARD=0 bash exec/run_all_four_datasets.sh
```

默认会跳过已有 checkpoint，方便断点续跑：

```bash
SKIP_EXISTING=1 bash exec/run_all_four_datasets.sh
```

强制重训：

```bash
SKIP_EXISTING=0 bash exec/run_all_four_datasets.sh
```

checkpoint 输出：

```text
outputs/<dataset>_fgvla/checkpoint_last.pth          # nc00
outputs/<dataset>_fgvla_nc01/checkpoint_last.pth     # 10%
...
outputs/<dataset>_fgvla_nc09/checkpoint_last.pth     # 90%
```

FGVLA 默认会优先查找：

```text
checkpoint_best.pth
checkpoint_last.pth
best.pth
last.pth
```

如果这些都没有，会使用输出目录中最新的 `*.pth`。

## 统一测试

测试干净训练权重：

```bash
CARD=1 MODE=all bash exec/run_test_four_datasets.sh
```

测试指定训练噪声权重，例如 50% 噪声训练模型：

```bash
TRAIN_NOISE_LEVEL=5 CARD=0 MODE=all bash exec/run_test_four_datasets.sh
```

常用参数：

```bash
MODE=main        # 主实验
MODE=noisy       # 测试集 noisy correspondence
MODE=zero_shot   # 跨数据集 zero-shot
MODE=scene       # 场景错误率
MODE=visual      # 错误案例可视化
MODE=all         # 全部测试
RESET_RECORDS=1  # 清空本方法已有测试记录后重跑
BS=64            # 覆盖测试 batch size
```

## 测试内容

主实验基础性能：

- 数据集：RSICD、RSITMD、UCM、NWPU。
- I2T：Recall@1、Recall@5、Recall@10、I2T ASP。
- T2I：Recall@1、Recall@5、Recall@10、T2I ASP。
- 聚合指标：`rsum`、`i2t_mR`、`t2i_mR`、`mR`、`mASP`。

测试集噪声鲁棒性：

- 噪声比例：10%、20%、30%、40%、50%。
- 做法：只在测试映射层面随机打乱图文对应 index，不重新训练模型。
- 重点观察：Recall 大幅下降时，ASP 是否仍能保持较高水平。

Zero-shot 跨数据集迁移：

- 加载源域 checkpoint，直接在目标域 test split 推理。
- 四个数据集形成 12 个 source-to-target 组合。
- 不做任何微调。

细粒度场景错误率：

- 从图片文件名前缀解析场景类别。
- I2T 错误率：`1 - Recall@5`。
- T2I 错误率：`1 - Recall@5`。

可视化：

- I2T 错误率最高的 Top-5 场景，每个场景最多记录 30 个 query。
- T2I 错误率最高的 Top-5 场景，每个场景最多记录 30 个 query。
- Top-5 检索结果中，ground-truth 标绿，错误结果标红。

## 结果文件

统一测试结果写入：

```text
/data0/home/lc/wsh/crossmodel/compared_method/hsw/experiment_records/2024_FGVLA/
```

重点文件：

```text
main_results.csv
noisy_correspondence.csv
zero_shot_matrix.csv
scene_error_rate.csv
visualization_manifest.csv
matrices/
visualizations/
```

文件含义：

- `main_results.csv`：四数据集主实验指标。
- `noisy_correspondence.csv`：10%-50% 测试噪声下的 Recall、ASP 和聚合指标。
- `zero_shot_matrix.csv`：12 个跨数据集迁移组合。
- `scene_error_rate.csv`：每个场景的 I2T/T2I Recall@5 与错误率。
- `visualization_manifest.csv`：可视化 HTML 索引清单。
- `matrices/`：score matrix、rank matrix 和指标 JSON。
- `visualizations/`：I2T/T2I Top-5 错误案例 HTML。

## 最短流程

只训练干净模型并测试：

```bash
cd /data0/home/lc/wsh/crossmodel/compared_method/hsw/hsw/2024_FGVLA
DATASETS="rsicd rsitmd ucm nwpu" NOISE_LEVELS="0" CARD=0 bash exec/run_all_four_datasets.sh
CARD=0 MODE=all bash exec/run_test_four_datasets.sh
```

训练完整 0%-90% 噪声模型：

```bash
CARD=0 bash exec/run_all_four_datasets.sh
```
