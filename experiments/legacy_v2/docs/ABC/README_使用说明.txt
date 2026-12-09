SGD 更新版（2026-12-03）
实验 A 和 check_environment.py 均使用 SGD：lr=0.001、momentum=0、weight_decay=0.0001、foreach=False。
保留原 polynomial 调度(power=0.9，无 warmup)，每步仅一次更新。
删除临时图片统计、逐层梯度拷回 CPU、优化器二阶矩及参数扫描；保留基本损失/数据校验。
run_config 和 checkpoint 记录 optimizer_config、scheduler_config；不允许恢复旧 AdamW/缺少配置的运行。
请新建 work_dir，从头训练；Notebook 默认目录为 exp_A_mmseg_sgd。
更新原生模型包不需要重装依赖。此包仅有实验 A，B–F 要求见随附最终方案。
建议在 TPU 远程终端执行（数据路径按实际调整）：
python exp_A_supervised_fewshot.py --vegas_root "$HOME/roof_solar_data/spacenet_vegas" --work_dir /mnt/group/roof_solar/work_dirs/exp_A_mmseg_sgd_smoke --device tpu --seed 42 --batch_size 2 --img_size 256 --lr 0.001 --smoke_test
随后改用新的 work_dir 和 --overfit_test；正式训练另用新目录，加入 --nc_root 并移除诊断模式。
以下保留原包的模型、数据与环境说明；当前修改的验证情况以 VALIDATION.txt 为准。

MMSegmentation 原生 U-Net 替换包

1. 本次改了什么
common/unet_model.py 现在直接导入 MMSegmentation 1.2.2 的 EncoderDecoder，
内部由官方 UNet backbone、FCNHead 主头和 FCNHead 辅助头组成。
不再保留上一版自定义 BasicConvBlock、Decoder、FCNHead；无静默替代模型。
基础结构参考：
https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/configs/_base_/models/fcn_unet_s5-d16.py

默认 base_channels=64，5级编码器，InterpConv 上采样，主头 CE + 0.4*辅助头 CE。
明确调整：官方配置 SyncBN 改成 BN，以匹配单进程实验；标签始终两类。
奇数尺寸输入补齐至16倍数后前向，输出裁回原尺寸。
训练数据已完成 RGB/mean/std 处理，因此不再调用 mmseg DataPreprocessor 重复归一化。
训练循环继续使用现有 PyTorch/XLA 入口，不是 MMEngine Runner；
原生模块负责网络计算，现有循环使用 tensor-only CE，避开 XLA 下 metric/data sample 的额外逻辑。
评估沿用已修复的整图滑窗、CPU汇总，不是 MMSegmentation 自带测试 Runner。
因此可称“MMSegmentation 原生 U-Net 模型 + 自定义 XLA 训练循环”，不能声称完整 Runner 已迁移。

2. 如何替换
解压 ZIP，将 experiments_tpu_generated 下的文件放到 Drive：
MyDrive/project/experiments_tpu_generated/
三个 common 文件及训练入口、Notebook 一起替换。旧文件先备份。
重启 Colab 会话后打开新的 exp_A_supervised_fewshot.ipynb。
数据仍从 project/data/spacenet_vegas/、project/data/nc/ 的同名 tar.gz 或 *_processed.tar.gz 解压。
仍然严格读取 semi_splits.json，只使用 seed 对应的20% L，val选模，最后测试NC Charlotte。
无标签 NC 仅生成预测图，不伪造指标。smoke/overfit 模式不接触 NC。
新实验输出使用 exp_A_mmseg 目录，避免覆盖旧架构结果。
旧版自定义 U-Net checkpoint 不兼容：不得 --resume 旧 checkpoint，不得忽略缺失参数加载。
恢复会校验 architecture 字段。

3. 依赖是新增的必要条件
依赖版本：mmsegmentation==1.2.2，mmengine==0.10.7，编译版 mmcv>=2.0,<2.2。
不要同时安装 mmcv 和 mmcv-lite。MMSegmentation 导入多个模型时可能要求 mmcv._ext，
仅安装 mmcv-lite 并不保证 UNet 可导入。本包不伪造、屏蔽或 monkeypatch MMCV ops。
torch、torchvision（若上游需要）、MMCV binary、Python/CUDA版本必须匹配。
先在专用环境安装依赖，再执行：
python check_environment.py --device cpu
本脚本检查真正的 mmseg 类型、前向、主/辅助头反向及优化步骤。

GPU 环境（示例基线，不是当前 Colab 直接可执行的通用安装命令）：
使用独立 Python 3.10 环境，PyTorch 2.1.0 / torchvision 0.16.0 / CUDA 11.8、numpy<2。
MMCV 2.1.0 必须从对应 torch/CUDA 的官方 wheel 源安装，不能安装不匹配的 wheel。
参考安装与 wheel 选择：
https://mmcv.readthedocs.io/en/latest/get_started/installation.html
安装兼容的编译版 MMCV 后：
python -m pip install -r requirements_mmseg.txt
python check_environment.py --device cuda

TPU 环境：
保持课程提供的匹配 torch/torch_xla 不变，不要安装 GPU 示例的 torch wheel。
MMSegmentation 1.2.2 没有在本包中验证过官方 TPU 支持；保留 XLA 路径不等于已证明兼容。
需要可导入的编译版 MMCV（可尝试对当前 torch 构建 CPU ops），随后必须在 TPU 上验证。
如果没有兼容 wheel，以下仅是 Linux 上源码构建的候选方式，不保证适配课程 torch 版本：
MMCV_WITH_OPS=1 FORCE_CUDA=0 MAX_JOBS=2 python -m pip install --no-build-isolation --no-binary=mmcv mmcv==2.1.0
需要编译器和构建依赖；出现编译/API问题时应保留日志，不能跳过依赖检查直接训练。
正式进入TPU前必须执行：
python check_environment.py --device tpu
如果失败，应修复依赖/XLA兼容问题；本包不会回退自定义 U-Net 或 CPU 伪装成功。

4. 启动
课程 TPU 的申请仍由用户外部执行 ece661 compute start，训练文件不调用课程 API。
在课程 VM 上（代码目录中，数据路径替换为实际路径）：
python exp_A_supervised_fewshot.py --vegas_root /mnt/group/roof_solar/data/spacenet_vegas --nc_root /mnt/group/roof_solar/data/nc --work_dir /mnt/group/roof_solar/work_dirs/exp_A_mmseg_sgd --device tpu --seed 42 --smoke_test
Colab GPU 调试改 --device cuda；CPU 调试改 --device cpu。
先执行 check_environment.py，再跑20步冒烟、过拟合，最后移除 --smoke_test 正式训练。
默认 full run 是4000步，batch4，crop512；不保证当前GPU/TPU显存足够，应先测量。
种子输出隔离仍为 work_dir/seed_42/{smoke,overfit,formal}。

5. SimCLR 与后续实验
model.encoder 暴露原生 UNet 的 encoder ModuleList，而非整个带解码器的 backbone。
model.encode(images) 只执行原生下采样编码阶段，提供深层特征。
model.load_encoder_weights(state) 严格匹配同架构编码器参数。
此次没有添加 B–F 训练循环；无标签数据集等接口仍可复用。
新架构与旧架构结果应分别记录，A–F公平对照应使用同一版本的模型与训练设定。

6. 验证边界
本地执行结果见 VALIDATION.txt。上一版自定义模型的10项测试成功结果不适用于新原生模型。
本包不会把未运行的原生前向/反向或TPU训练报告成通过。
全部测试需在依赖安装完整后执行：python -m unittest discover -s tests -v
