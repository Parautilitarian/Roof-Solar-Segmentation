# experiments_A_to_F_complete_v2：针对训练不足的修改说明

本目录是 `experiments_A_to_F_complete` 的副本，原目录没有任何改动。v2 针对 formal_v1（种子 42）暴露的训练不足问题，修改了 A、B、B-continued、C、D、E、F 七个训练脚本，并新增两个公共模块。`common/` 下原有的四个文件（`unet_model.py`、`datasets_and_eval.py`、`xla_compat.py`、`__init__.py`）保持原样，F 记录的 common 哈希因此不变。

## 1. 改了什么

| 方面 | v1（formal_v1） | v2 默认值 | 相关参数 |
| --- | --- | --- | --- |
| 优化器 | SGD，lr 0.001，动量 0 | SGD，lr 0.01，动量 0.9，weight decay 1e-4 | `--lr` `--momentum` `--weight_decay` `--nesterov` |
| 学习率曲线 | 多项式衰减（power 0.9），无预热 | 前 500 步从 0.1×lr 线性升到 lr，之后同样的多项式衰减 | `--warmup_iters` `--warmup_start_factor` |
| 梯度 | 不记录 | 每步计算梯度范数并写入日志与 history；超过 5.0 时按比例裁剪 | `--grad_clip_norm`（≤0 只记录不裁剪） |
| 批大小 | 2（命令行传入） | 8 | `--batch_size`（改动时按比例改 `--lr`） |
| 训练步数 | 4000，每 200 步验证 | A、B、C、D、E：12000，每 500 步验证；B-continued、F：6000 | `--max_iters` `--val_interval` |
| 监督损失 | 交叉熵 | 交叉熵 ＋ 建筑类 soft Dice（主头与辅助头都加） | `--loss_type ce/ce_dice` `--dice_weight` `--ce_class_weights` |
| 归一化 | BatchNorm | 仍为 BatchNorm，可选 GroupNorm | `--norm_type BN/GN` `--gn_groups` |
| 伪标签阈值 | 统一 0.95 | 背景 0.95，建筑 0.8 | `--conf_thresh`（背景）`--conf_thresh_building` |
| 无监督损失起点 | 第 1 步开始，1000 步爬坡 | B、D：前 1500 步只做监督学习，之后 1500 步爬坡；B-continued、F：从第 1 步开始，1000 步爬坡 | `--unsup_start_iter` `--rampup_iters` |
| 伪标签监控 | 只记录比例 | λ_u>0 时，若有效伪标签中建筑占比连续 500 步低于 0.1%，日志打印警告，history 中 `pseudo_label_alert=true`（不中止训练） | `--pseudo_alert_min_ratio` `--pseudo_alert_patience` |
| SimCLR（C 第一阶段） | lr 0.001，动量 0，批大小同 `--batch_size` | lr 0.01，动量 0.9，预热 200 步；可单独设批大小以增加负样本 | `--simclr_lr` `--simclr_momentum` `--simclr_warmup_iters` `--simclr_batch_size` |
| 调参运行 | 无 | A、C、E 新增 `--tuning_run`：输出到 `seed_<s>/tuning/`，全程不打开任何 NC 数据 | `--tuning_run` |

把 `--momentum 0 --warmup_iters 0 --loss_type ce --conf_thresh_building 0.95 --unsup_start_iter 0 --rampup_iters 1000` 一起传入，就能得到与 v1 相同的学习率曲线、损失和伪标签规则（梯度裁剪可用 `--grad_clip_norm 0` 关闭）。

## 2. 新增文件

- `common/v2_schedules.py`：学习率与 λ_u 的计算、类别权重解析、伪标签监控器。不依赖 torch，便于单独测试。
- `common/v2_training.py`：命令行参数组、SGD 与调度配置、梯度范数与裁剪、分类别置信度筛选、soft Dice，以及 `UNetV2`（继承 `UNetWithFCNHead`，参数名与 v1 相同；`--norm_type BN --loss_type ce` 时与 v1 模型和损失完全一致）。
- `run_lr_sweep_AE.sh`：在 A、E 上做学习率搜索（只用 Vegas val）。
- `summarize_tuning.py`：汇总搜索结果。
- `tests/test_v2_schedules.py`：不需要 torch 的单元测试。
- `README_v2.md`：本文件。

## 3. 每个运行记录了什么

`run_config.json` 与检查点中的 `config` 新增：

- `training_spec = "v2-2026-12-05"`
- `optimizer_config`（含动量）、`scheduler_config`（含预热参数；B-continued 与 F 还有 `reset_stage_step=true`）
- `v2_training`：归一化、损失设置、梯度裁剪；Mean Teacher 组还有阈值、起点、爬坡、EMA
- `history.jsonl` 每条新增 `lr`、`grad_norm`；Mean Teacher 组新增 `pseudo_label_alert`

续训（`--resume`）时会逐项比对 `optimizer_config`、`scheduler_config`、`v2_training` 与新增参数，不一致直接报错。

## 4. 建议的运行顺序（不含过拟合测试）

**第 0 步：冒烟测试（每个脚本 20 步）。** v2 代码还没有在 TPU 上运行过，新增的计算（梯度范数、分类别阈值、Dice）会改变 XLA 计算图，正式运行前请先各跑一次 `--smoke_test`。现有的 `run_smoke_DE.sh`、`run_smoke_F.sh` 仍然可用，但 D 需要 v2 的 C 编码器，F 需要 v2 的 B 检查点。

**第 1 步：在 A、E 上搜索学习率（只看 Vegas val）。**

```bash
VEGAS_ROOT=/path/to/spacenet_vegas bash run_lr_sweep_AE.sh
# 默认 lr ∈ {0.003, 0.01, 0.03}，每次 2000 步，batch 8；可用 LRS、ITERS、BATCH_SIZE 等环境变量修改
python summarize_tuning.py /mnt/group/roof_solar/results/v2_lr_sweep
```

**第 2 步：固定配置。** 取 Vegas val 上最好的 lr；看 A、E 的 Vegas val 曲线是否在 `--max_iters` 之前进入平台期，必要时调整步数。之后所有组使用同一组 `--lr --batch_size --max_iters --warmup_iters --loss_type --norm_type`。

**第 3 步：正式运行。** 以 `OUT=/mnt/group/roof_solar/results/formal_v2`、`SPLIT=$VEGAS_ROOT/semi_splits.json` 为例：

```bash
python -u exp_A_supervised_fewshot.py --vegas_root $VEGAS_ROOT --nc_root $NC_ROOT --split_json $SPLIT --work_dir $OUT/exp_A --seed 42
python -u exp_E_full_supervised.py   --vegas_root $VEGAS_ROOT --nc_root $NC_ROOT --work_dir $OUT/exp_E --seed 42
python -u exp_B_vegas_semisup.py     --vegas_root $VEGAS_ROOT --nc_root $NC_ROOT --split_json $SPLIT --work_dir $OUT/exp_B --seed 42
python -u exp_C_simclr_pretrain_and_fewshot.py --vegas_root $VEGAS_ROOT --nc_root $NC_ROOT --split_json $SPLIT --work_dir $OUT/exp_C --seed 42
python -u exp_D_simclr_semisup.py    --vegas_root $VEGAS_ROOT --nc_root $NC_ROOT --split_json $SPLIT --work_dir $OUT/exp_D --seed 42 \
    --pretrained_encoder $OUT/exp_C/seed_42/formal/pretrain/simclr_encoder.pth
python -u exp_B_continued_control.py --vegas_root $VEGAS_ROOT --nc_root $NC_ROOT --split_json $SPLIT --work_dir $OUT/exp_B_continued --seed 42 \
    --init_checkpoint $OUT/exp_B/seed_42/formal/best_model.pth
python -u exp_F_nc_uda.py            --vegas_root $VEGAS_ROOT --nc_root $NC_ROOT --split_json $SPLIT --work_dir $OUT/exp_F --seed 42 \
    --init_checkpoint $OUT/exp_B/seed_42/formal/best_model.pth --b_continued_work_dir $OUT/exp_B_continued/seed_42/formal
```

第 1 步选出的 lr 等设置需要加到上面每一条命令里。B-continued 与 F 必须使用完全相同的 v2 参数和 `--max_iters`，F 会逐项核对并把结果写入 `b_continued_comparability_audit`。

也可以直接用 `run_formal_v2.sh` 一次跑完上面全部步骤（三个种子）：`SMOKE=1 bash run_formal_v2.sh` 做冒烟测试，`LR=<选定值> bash run_formal_v2.sh` 做正式运行，`SEEDS="42"` 可以只跑一个种子。脚本把 lr、batch、步数统一传给所有组，F 自动带上 `--b_continued_work_dir`；中断后用同一条命令重跑，已完成的运行会跳过，未完成的从 latest 检查点续跑。续跑时不要改 LR、BATCH_SIZE 等设置，各脚本会核对并拒绝不一致的续跑。

**第 4 步：补种子 43、44。**

## 5. 显存与时间

- batch 8 时，Mean Teacher 组每步要做 3 次前向（学生监督、教师弱增强、学生强增强），显存压力最大。若 B、D、F 或 B-continued 显存不足，先试 `--batch_size 4 --lr 0.005`；仍不足再考虑 `--norm_type GN`。所有对比组要同步修改。
- formal_v1 中 F 用 batch 2 跑 4000 步约 44 分钟。v2 默认 batch 8、12000 步，耗时会明显增加（大致为数小时，取决于 TPU 型号与批大小带来的加速），可借助 `--resume` 分段完成。

## 6. 兼容性与已知限制

- v1 检查点不能用于 v2 的 `--resume`；D 只接受 v2 的 C 编码器；B-continued 与 F 只接受 v2 的 B 检查点（`training_spec` 不符会报错）。
- `analysis/` 统计与作图包已经同步支持 v2，见第 8 节。
- `PACKAGE_MANIFEST.json`、`VALIDATION.json` 与 `docs/` 描述的是 v1。
- 没有实现：ImageNet 预训练编码器的新实验组；多 TPU 核心数据并行（`common/xla_compat.py` 仍限定单进程）；在 Vegas val 上选择预测阈值。
- `exp_PV_california_to_nc.py` 未改动。
- 续跑修复（2026-12-06）：TPU 上的 `xm.save` 会把 `random.getstate()` 的元组存成列表，原代码中 A、B、B-continued、C、D、E 续跑时 `random.setstate` 因此报 `TypeError: state vector must be a tuple`（v1 也有此问题，F 早已用 `restore_python_rng` 处理）。v2 已在这六个脚本中先把列表转回元组再恢复，随机数序列与不中断时一致。

## 7. 本次修改做过的检查（训练代码）

- 所有修改过或新增的 Python 文件通过 `py_compile`；用 ruff 的 pyflakes 规则检查，没有未定义名称（仅有未使用的 `UNetWithFCNHead` 导入，不影响运行）。
- `tests/test_v2_schedules.py` 8 项测试通过，其中确认：`warmup_iters=0` 时学习率与 v1 逐步一致；`unsup_start_iter=0` 时 λ_u 与 v1 逐步一致。
- 用替身 torch 模块导入七个脚本，确认参数解析、默认值、冒烟模式覆盖和配置生成正常。
- 没有在 TPU 或任何装有 torch、mmseg 的环境中运行训练；原有的 `tests/test_pipeline.py` 需要 torch 与 mmseg，未运行。

## 8. 分析包（analysis/）对 v2 的支持

v1 原目录里的分析包没有改动；本目录 `analysis/` 中的副本做了以下修改：

- **按训练版本核对。** 每个运行按自己的 `training_spec` 选择期望值：v1 运行对照 `expected_protocol`（lr 0.001、动量 0、无预热），v2 运行对照新增的 `expected_protocol_v2`（默认 lr 0.01、动量 0.9、预热 500 步、起始系数 0.1）。学习率搜索选定之后，在你的 `analysis_config.json` 里改 `expected_protocol_v2.optimizer.lr`（以及其他改过的值）即可，不用改代码。
- **v1 与 v2 不混用。** 新增 `collection_and_audit.publication_training_spec`：`"auto"`（默认）在收集到任一 v2 正式运行时只发表 v2，否则只发表 v1；也可以写死为 `"v1"` 或 `"v2-2026-12-05"`。另一版本的运行会以 `training_spec_mismatch` 排除，不会进入均值、配对差或重复运行判断。`analysis_config.local_formal_v1.json` 已设为 `"v1"`，用它仍能复现 formal_v1 的分析。
- **调参运行不发表。** `--tuning_run` 的输出（`mode=tuning`）会被识别并排除。
- **配对与合并更严格。** v2 的配对比较和跨种子合并还要求归一化、损失设置、梯度裁剪、`optimizer_config`、`scheduler_config`（忽略 B-continued 与 F 特有的 `reset_stage_step`）一致；F 对 B-continued 还要求 `conf_thresh_building` 与 `unsup_start_iter` 一致。
- **记录 v2 字段。** `normalized_runs.json` 记录 `training_spec`、`v2_training`；history 保留 `grad_norm` 与 `pseudo_label_alert`；`run_audit.csv` 新增 `training_spec`、`momentum`、`weight_decay`、`warmup_iters`、`norm_type`、`loss_type`、`dice_weight`、`grad_clip_norm`、`conf_thresh`、`conf_thresh_building`、`unsup_start_iter` 列；`statistics_summary.json` 与 `source_inventory.json` 记录本次发表的训练版本。
- **检查点重新评估。** `evaluate_checkpoints.py` 新增 `v2_runtime` 哈希档案（原四个 common 文件加两个 v2 模块）。`--runtime_dir` 指向本目录时自动使用该档案，也可用 `--runtime_profile` 指定；模型的归一化方式按检查点自己的配置构建，因此 GroupNorm 检查点也能评估。用旧的运行目录评估 GroupNorm 检查点会直接报错并提示改用本目录。
- **报告文字。** `evidence_notes.md` 与图 1 页脚在发表 v2 时改写为 v2 的优化器、调度、Mean Teacher 设置，并说明 v2 输出新增的字段。

检查：新增 `analysis/test_analysis_v2.py`（9 项，全部通过），覆盖纯 v2、纯 v1、混合目录、强制版本、学习率不符、调参运行、配对规则、完整流程与报告文字、v2 运行目录哈希。原有 `test_analysis.py` 结果与修改前相同：15 项中 1 项跳过（需要 torch），1 项失败；该失败在修改前就存在（图注里写的是 "planned experimental design"，测试期望 "planned design"），与本次修改无关。

如果以后再改 `common/v2_training.py` 或 `common/v2_schedules.py`，需要同步更新 `analysis/analysis_core.py` 里 `v2_runtime` 档案的 SHA-256，否则检查点重新评估会拒绝运行。
