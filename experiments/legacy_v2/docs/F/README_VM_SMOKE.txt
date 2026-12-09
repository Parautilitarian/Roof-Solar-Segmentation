F VM 冒烟测试包
使用既有 B 能运行的课程 TPU VM 环境，不自动升级依赖。
设置 VEGAS_ROOT、NC_ROOT、B_CKPT 为实际绝对路径，然后 bash run_smoke.sh。
默认 seed42/base_channels64，必须与 B 匹配，可设置 SEED/BASE_CHANNELS。
SPLIT_JSON 默认 $VEGAS_ROOT/semi_splits.json，必须与 B 的文件一致。
B_CKPT 必须为 B best_model.pth，建议保留同目录 run_config/history/metrics_summary。
B smoke best 可用于诊断，不可用于正式 F。
NC 保留与 split.csv 一致的 images/train,val,test：Raleigh/Durham/Charlotte。
只读取 Raleigh 图像训练，Vegas val 选模，不读取 NC 标签或 Durham/Charlotte 像素。
每次新建独立目录，20步、10/20验证、每分支batch2、crop512、staged。
检查退出码0、Finished Experiment F training (smoke)、checkpoint/history/metrics_summary。
metrics_summary 的 nc_charlotte_protocol2_metrics 应为 null。

本包只修改 F 的 NumPy RNG 序列化/恢复，改为基础类型兼容 weights_only=True。
原 API 候选与生成进度未修改。附带 API 说明不是实测报告。
本地仅完成语法/CLI/ZIP和common来源检查。导入本机数值依赖时进程异常退出，未进行运行验证。
启动器将在 VM 运行 check_rng_checkpoint.py 验证保存读取与随机数重建，再进行真实数据smoke。
未运行 TPU，未全面审查 F，恢复一致性和正式评估仍待验证。
单芯片不同时运行多个实验。失败保留 console.log。

补充修复：环境元数据的 torch.__version__ 显式转换为 str，避免 TorchVersion 对象导致 weights_only=True 读取失败。元数据类型回归已用替身版本类检查，真实 torch 保存读取仍由 VM check_rng_checkpoint.py 验证。

恢复兼容修复：python_rng 外层及内部状态列表转回 tuple 后交给 random.setstate；原 tuple 与列表形式均已验证随机序列一致。TPU 恢复仍待运行验证。
