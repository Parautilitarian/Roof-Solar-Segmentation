# v3.1：CA 光伏分割与 CT／NY 跨域评估

本目录是仓库里的训练包，路径为 `experiments/`。在本目录下运行下面的脚本；默认数据路径是 `../data/processed`。

本目录按《最终实验方案_U-Net半监督与CT_NY跨域评估_修订稿.txt》（副本见 `docs/`）修改 v3。修改前的 v3 打包在项目根目录 `experiments_A_to_F_complete_v3_backup_before_v3.1.zip`。模型仍是原生 MMSegmentation U-Net + FCNHead，SGD 等优化器设置与方案一致。

## 与 v3 相比的主要变化

| 方面 | v3.1 做法 |
| --- | --- |
| 训练与测试分离 | 训练脚本只读 CA train/val（F、B-BN 另读 CT/NY adapt 图片），不打开任何测试集和目标域 mask。所有设置固定后，`evaluate_final.py` 一次性评估 CA test、CT test、NY test |
| 选模口径 | A、C、E 维护同系数 EMA 权重副本，EMA 为主口径、原始权重为辅助；B、D 以 Teacher 为主、Student 为辅助；A 至 E 用 CA val 最佳。B-continued 与 F 主口径为最后一步 Teacher，CA val 最佳为次要口径 |
| 初始化 | 同种子下 A、B、E 初始权重相同；C 的非编码器参数与 A 相同；D 的非编码器参数与 B 相同 |
| 类别不平衡 | `--fg_crop_prob`：有标签分支按概率以光伏像素为中心裁剪（0 即均匀裁剪）；无标签分支和 SimCLR 一律均匀裁剪，不按 mask 选位置。监督损失可选 `ce`、`ce_dice`、类别权重 |
| 过拟合检查 | 取 L 中含光伏的前 4 张，裁块以离光伏质心最近的光伏像素为中心（原中心裁块在种子 42、43 下光伏像素为 0） |
| 新对照 | `exp_B_bn_adapt.py`（B-BN）：B 的 Teacher 不更新参数，只在 CT/NY adapt 上重估 BN 统计量；`exp_F_ct_ny_uda.py --target_domains CT|NY` 为可选的 F-CT、F-NY |
| 标签比例 | `--label_ratio`；`make_nested_splits.py` 生成嵌套的 10%、5% 划分（5% ⊂ 10% ⊂ 20%），不改动数据目录 |
| 调参 | `run_tuning_v3.sh`：只用 CA val 和种子 42；共享参数在 A 上定，Mean Teacher 参数在 B 上定，SimCLR 参数在 C 上定；`analysis/summarize_tuning.py` 记录候选范围与次数，并给出 A 与 E 的差距 |
| 指标与统计 | 像素指标按全测试集汇总；阵列级检出率（8 连通，覆盖 ≥50%，按 CA train 面积三分位分小中大）；空 mask 单独统计；CA test 分城市；CT/NY 等权宏平均；空间块自助法 1000 次的置信区间与同种子配对差值 |
| 可视化 | 典型样本在任何预测之前按固定种子选定；失败案例按 B（种子 42）的漏检、误检面积选窗口；整图缩略图加 512 像素原分辨率窗口，同一窗口并排比较 A、B、E 和 B、B-continued、B-BN、F |

## 运行速度相关的改动（不改变结果）

- **DataLoader 多进程**：`NUM_WORKERS`（默认每个训练数据流 8 个）、`persistent_workers`、预取。每个样本的随机裁剪与增强只由（流种子，抽样序号）决定，所以 worker 数不影响结果。
- **续跑不重放数据**：采样位置按步数直接算出，不再像 v3 那样把已跑过的 batch 重新解码一遍。
- **可选 `.npy` 缓存**：设置 `CACHE_DIR` 后，第一次解码 PNG 存成未压缩数组，之后用内存映射只读裁块所需的字节。磁盘约为每张 5000×5000 影像 75 MB 加每张 mask 25 MB。
- **批量滑窗推理**：`TILE_BATCH` 个窗口一次前向（固定形状，XLA 只编译一次），uint8 传到设备上再归一化；验证集解码由 `EVAL_WORKERS` 预取。预测规则不变（窗口 512、步长 256、阈值 0.5）。
- **辅助口径只在最后一步评估**：原始权重和 Student 默认只在最后一步评估（`--aux_eval every` 可改为每次验证都评估），每次验证的整图推理量减半。
- **减少主机同步**：损失和梯度范数留在设备上，每 `LOG_INTERVAL` 步（默认 20）才取回一次，同时做非有限值检查；检查失败时停止，不写检查点。标签合法性检查放在 DataLoader 进程里。
- **数据集构造不再解码所有 mask**：只读 PNG 头；全量像素审计由 `check_processed_data.py --pixels` 单独完成。

## 运行

```bash
python check_environment.py --device tpu
python check_processed_data.py                       # 三个数据域的清单检查
python check_processed_data.py --pixels --output DATA_CHECK_FULL.json   # 可选：全量像素审计

# 冒烟（每个阶段 20 步，种子 42）
SMOKE=1 bash run_formal_v3.sh

# 1) 调参：只用 CA val、种子 42；每个运行 200 步、只在最后一步验证（TUNE_ITERS，换步数要换 TUNE_ROOT），正式训练仍为 8000 步
PHASE=A bash run_tuning_v3.sh
LR=<选定> FG_CROP_PROB=<选定> LOSS_TYPE=<选定> PHASE=E_GAP bash run_tuning_v3.sh   # 据 A 与 E 的差距决定是否加 10%/5%
LR=... FG_CROP_PROB=... LOSS_TYPE=... PHASE=B bash run_tuning_v3.sh
LR=... FG_CROP_PROB=... LOSS_TYPE=... PHASE=C bash run_tuning_v3.sh

# 2) 正式训练（三个种子）；中断后用同一命令续跑
LR=... FG_CROP_PROB=... LOSS_TYPE=... CONF_PV=... UNSUP_WEIGHT=... EMA_DECAY=... SIMCLR_LR=... \
NUM_WORKERS=8 CACHE_DIR=/path/to/cache bash run_formal_v3.sh
# 可选：LABEL_RATIO=0.1 或 0.05（换一个 RUN_ROOT）；RUN_F_ABLATIONS=1 增加 F-CT、F-NY

# 3) 全部训练完成、设置固定后，一次性最终评估与统计
RUN_ROOT=./work_dirs/formal_v3.1 bash run_final_eval_v3.sh
```

归一化层默认 GroupNorm（`NORM_TYPE=GN`）：课程 TPU 上 BatchNorm 的滑动方差会变成负数，评估全为 NaN；B-BN 只在 `NORM_TYPE=BN` 时运行，GN 下自动跳过。可设置的环境变量见各脚本开头。`STAGES` 可只跑部分阶段（默认 `A B E C D BC F BBN`）。CT/NY 未就绪时，launcher 会跳过 F 和 B-BN，之后用同一命令重跑即可接上。`protocol_lock.json` 会在数据或设置改变时拒绝续跑；最终评估另有 `final_eval/eval_lock.json`，测试数据改变时拒绝继续。

## 可选：协议 3（实验 G，目标域少量标签微调）

不在 `run_formal_v3.sh` 里，是否运行由你决定；结果单独报告，不与协议 1、2 混在一起。设计见方案六"协议 3"。

```bash
# 前提：正式训练完成；要得到"微调前后"的差值，先运行 run_final_eval_v3.sh
RUN_ROOT=./work_dirs/formal_v3.1 bash run_finetune_v3.sh          # 默认 1000 步
FT_ITERS=2000 FT_ROOT=./work_dirs/formal_v3.1/finetune_2000 bash run_finetune_v3.sh   # 改步数要换 FT_ROOT
SMOKE=1 RUN_ROOT=<冒烟正式目录> bash run_finetune_v3.sh            # 冒烟：20 步，每个测试集评估 2 张
FT_STEPS=stats RUN_ROOT=./work_dirs/formal_v3.1 bash run_finetune_v3.sh   # 只重做统计
```

- `exp_G_target_finetune.py`：一次调用完成一个微调运行。读取 `RUN_ROOT` 中该起点的主口径模型（A、C、E、B、D 为 `best_model.pth`，B-continued、F 为 `final_model.pth`；scratch 为随机初始化），用固定的 k 张 adapt 标注图块微调，最后一步的 EMA 权重在测试集上评估。
- `run_finetune_v3.sh`：所有起点 10 张，B 与 scratch 另做 5、10、20 张；CT、NY 分别微调。主要开关：`FT_ITERS`、`FT_SOURCES`、`FT_MAIN_BUDGET`、`FT_CURVE_SOURCES`、`FT_CURVE_BUDGETS`、`FT_SAMPLING`（stratified 或 pv_only）、`FT_EVAL_CA`、`FT_EVAL_OTHER`。学习率等默认沿用正式实验 A 的 `run_config.json`。
- `analysis/compute_finetune_statistics.py`：微调前后对比、起点之间的差及其变化、标签量曲线、CT/NY 宏平均，置信区间与正式统计用同一套重采样单位。
- 输出在 `<RUN_ROOT>/finetune_v3.1/`：`G_<起点>_<CT|NY>_k<张数>/seed_*/formal/`（`final_model.pth`、`per_image/`、`metrics/`）、`target_label_subsets.json`（实际使用的标注图块）、`analysis/`（`overview.csv`、`summary.csv`、`comparisons.csv`、`ct_ny_macro.csv`、`per_seed.csv`、`statistics.json`）。

## 输出

- 训练：`<RUN_ROOT>/exp_*/seed_*/formal/`，包含 `best_model.pth`（主口径选模）、`final_model.pth`（最后一步，主口径加辅助口径权重）、`latest_model.pth`（续跑用）、`history.jsonl`（CA val）、`train_log.jsonl`；F 另有 `target_history.jsonl`（每步的域、无监督损失、伪标签有效比例、光伏比例、累计图片数）。
- 最终评估：`<RUN_ROOT>/final_eval/`，包含 `per_image/`、`metrics/`、`vis_selection.json`、`figures/`。
- 统计：`<RUN_ROOT>/analysis/`，包含 `summary.csv`、`per_seed.csv`、`comparisons.csv`、`ca_by_city.csv`、`ct_ny_macro.csv`、`statistics.json`。

## 当前数据（2026-12-07 检查，见 `DATA_CHECK.json`）

| 域 | 样本数 | 说明 |
| --- | --- | --- |
| CA | train 300、val 87、test 76 | 按城市的划分（方案三.2）；种子 42/43/44 均为 L 60、U 240 |
| CT | adapt 54、test 30 | 原 train 57 张中 3 张被 50 m 隔离规则剔除 |
| NY | adapt 297、test 336 | 西半为 adapt、东半为 test，降采样到 0.3048 m |

## 验证情况

- 这里的环境没有 torch，也没有 MMSegmentation，所以**训练与评估代码没有在这里实际运行**。
- `tests/test_v31_nontorch.py`（10 项）已在真实 CA/CT 数据上通过：可续跑采样、裁剪与几何对齐、含光伏的过拟合裁块、缓存读取、阵列统计、窗口选择、嵌套划分、统计脚本。
- `tests/test_v3.py` 用合成数据和 TinyModel 覆盖所有训练阶段、"训练不打开测试文件"、F 中断续跑的逐位一致、EMA 公式、弱强视图像素对齐、阈值、最终评估与统计，需要在装有 torch 的机器上运行：`python -m unittest discover -s tests -v`。
- 静态检查：全部文件可编译；未定义名称、模块属性和 import 名称的交叉检查均通过。
