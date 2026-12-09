全新 VM：先安装环境，再执行下方冒烟流程

适用 Ubuntu/Debian、Linux x86_64、Python 3.10–3.12。Python版本不符合时先准备兼容解释器，通过 PYTHON_BIN 指定；不要继续强行安装。
在已上传ZIP所在目录执行：
  sudo apt-get update
  sudo apt-get install -y python3 python3-venv python3-dev python3-pip build-essential libgl1 libglib2.0-0 unzip
  unzip experiments_DE_smoke_fresh_vm.zip
  cd experiments_DE_smoke
  bash setup_vm.sh
  source "$HOME/venvs/roof-solar-de/bin/activate"
  export PJRT_DEVICE=TPU
  python check_environment.py --device tpu

安装脚本基于项目 terminal.txt 的既有版本组合，约束 torch/XLA2.6.0、mmcv2.1.0、mmengine0.10.7、mmseg1.2.2，源码编译带CPU扩展的MMCV，不使用mmcv-lite或CUDA编译工具链。编译可能耗时较长；日志为install_logs/mmcv_install.log，实际依赖版本为installed_versions.txt。
安装脚本只装软件和检查导入，不申请TPU、不修改驱动、不运行训练。该组合仍需在这台VM上安装验证，不能保证所有系统环境都能直接编译成功。
若无sudo权限，需管理员预装系统依赖。课程TPU应已分配到当前VM，并在当前终端加载课程官方环境。
若报ACCELERATOR_TYPE缺失或设备不可见，应恢复当前课程分配的环境配置；不能猜测或复制旧实例TPU拓扑。PJRT_DEVICE=TPU只是选择后端，不能创建TPU。
安装脚本执行结束不会激活父终端，务必运行上面的source；新SSH会话也需要重新激活环境。
如果尚无C编码器checkpoint，先跑E。D必须等C的规范编码器导出准备好后运行。

依据：
https://docs.pytorch.org/xla/release/r2.6/contribute/configure-environment.html
https://docs.cloud.google.com/tpu/docs/run-calculation-pytorch
https://mmcv.readthedocs.io/en/latest/get_started/build.html
https://mmsegmentation.readthedocs.io/en/main/get_started.html
本包保留既有实验XLA接口，未迁移到新版TorchTPU。

--------------------
D/E VM 冒烟测试包

包含：生成的D/E（D已修复多余反斜杠）、BC最终版common、环境检查、依赖清单、模型配置及原方案/TPU记录。
不包含数据、C编码器权重、API对话、密钥或虚拟环境。D/E仅将换行规范为LF，未更改训练逻辑。

在已有B可运行的课程VM环境下：
  unzip experiments_DE_smoke.zip
  cd experiments_DE_smoke
  python -m compileall -q common exp_D_simclr_semisup.py exp_E_full_supervised.py
  python check_environment.py --device tpu
环境检查会执行小尺寸合成数据前向/反向；并非真实数据冒烟验证。不要自动升级torch/torch_xla；依赖清单仅供核对。

填写实际路径：
  export VEGAS_ROOT=/你的实际路径/spacenet_vegas
  export WORK_BASE=/mnt/group/roof_solar/work_dirs
Vegas根目录需有images/train、images/val、masks_mmseg/train、masks_mmseg/val、split.csv。

先运行E（不需要C权重或L/U清单）：
  bash run_smoke.sh E

再运行D：
  export ENCODER=/你的实际路径/exp_C/seed_42/smoke/pretrain/simclr_encoder.pth
  export SPLIT_JSON="$VEGAS_ROOT/semi_splits.json"
  bash run_smoke.sh D
D必须使用C规范编码器导出，不能用微调后的best_model.pth代替。没有导出时先在既有BC工程运行C pretrain_only；本包不包含或自动启动C。
默认seed42、base_channels64。若C用了其他值，设置SEED和BASE_CHANNELS并保持一致。
诊断可用C smoke导出；正式实验必须与正式C使用同一份预训练权重。

两个脚本均为batch2、crop512、SGD、staged、20步，第10/20步验证，不访问NC。D每个分支各2张。
在单芯片TPU依次运行，不同时启动D/E。每次启动器生成独立目录，保存console.log，不覆盖旧结果。
检查退出码0、20/20及验证完成，并检查seed_42/smoke下latest_model.pth、best_model.pth、history.jsonl、metrics_summary.json。
当前训练日志仅第1/20步输出，验证有阶段提示；编译等待不等于死锁。
重新执行启动器会开启新smoke；恢复需直接调用原训练脚本，沿用原work_dir和参数并指定--resume。

本地已检查Python语法、实际CLI、common导入符号、文件hash、ZIP完整性。未导入训练依赖或执行TPU训练。
REPAIR_GUIDE_DE.txt为API生成说明，不是已验证报告；其中C命令须在独立BC工程运行。
完整方案符合性、精度及恢复一致性待后续验证。本包用于本次冒烟测试。
