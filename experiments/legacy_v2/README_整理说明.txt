实验 A–F 与统计、绘图代码合集

整理日期：2026-12-05
用户已确认实验 A、B、C、D、E、F 完成 smoke test。本次仅整理文件，未重新运行 TPU smoke test 或正式训练。

目录说明
- 根目录：A、B、B-continued、C、D、E、F 共 7 个实验脚本，以及 A 的 Notebook。
- common/：训练公共模块；已确认 ABC、DE、F 三个实验包的同名模块字节完全一致。
- analysis/：新版统计、绘图、checkpoint 评估、报告生成代码、配置示例、测试及依赖说明。
- tests/：原有 pipeline 测试。
- docs/：各实验包的原有使用说明、修复记录、实验方案和历史验证记录。
- PACKAGE_MANIFEST.json：逐文件来源与 SHA-256。
- VALIDATION.json：本次整理的检查结果。

版本来源
A/B/B-continued/C 使用 experiments_BC_final/experiments_BC 中的打包版本；
D/E 使用 experiments_DE_smoke；F 使用 experiments_F_smoke。
根目录另有较早的 B/C 脚本，因此未采用那些散落版本。训练文件和公共依赖均原样复制。
原说明中的历史测试状态仅代表文档生成时状态；当前 A–F smoke test 完成情况以用户本次确认为准。

统计与绘图代码更新（2026-12-05）
已使用 generation_latest_F_20261205_065251_887067/report_poster_candidates.zip 全量替换 analysis/。
包含完整 make_figures.py、checkpoint 评估、报告生成、测试、依赖清单和 README_REPORT_POSTER.md。
旧 analysis/、旧验证记录和原整理说明已备份至：
../code_review/report_poster/backup_before_analysis_replace_20261205/
代码原样从 ZIP 提取；本次检查结果见 VALIDATION.json，包内 static_validation.json 为生成时记录。
使用分析工具请优先阅读 analysis/README_REPORT_POSTER.md。

使用
在本文件所在目录运行实验，参数参照 docs/ABC、docs/DE、docs/F 中说明。
DE smoke 启动器重命名为 run_smoke_DE.sh；F 启动器重命名为 run_smoke_F.sh。
原说明中的 bash run_smoke.sh 对应替换为上述名称。启动器位于根目录以保留原脚本相对路径行为。
setup_vm.sh 和 constraints_vm.txt 保留原内容。

统计分析前复制并修改 analysis/analysis_config.example.json 中的数据、结果和输出路径。
路径按当前工作目录解析；数据、训练结果和模型 checkpoint 不包含在此代码合集。
命令帮助：
  python analysis/collect_results.py --help
  python analysis/compute_statistics.py --help
示例（先配置真实路径）：
  python analysis/collect_results.py --config analysis/analysis_config.example.json
  python analysis/compute_statistics.py --config analysis/analysis_config.example.json

本次验证：新版所有 Python 文件通过语法检查，ZIP 文件逐字节一致。collect_results、compute_statistics、evaluate_checkpoints 的 --help 通过。绘图、报告入口及测试在当前本机 Python 环境中异常退出（exit code 3228369023），未完成运行验证；依赖导入诊断见 VALIDATION.json。未修改新包代码。
