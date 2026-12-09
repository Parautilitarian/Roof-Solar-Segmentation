# Experiments A–F: Training and Analysis Package

This folder brings together the U-Net segmentation experiments A–F, the B-continued control, and the statistics, plotting, and report-generation tools. It includes the shared training modules, configuration examples, environment checks, and supporting documentation.

The experiment owner confirmed that A–F completed smoke testing. Packaging did not rerun TPU training or smoke tests. Datasets, trained checkpoints, and experiment outputs are not included.

## Experiments

| Experiment | Entry point | Purpose |
| --- | --- | --- |
| A | `exp_A_supervised_fewshot.py` | Supervised few-shot baseline using labeled Vegas data. |
| B | `exp_B_vegas_semisup.py` | Semi-supervised Mean Teacher training on labeled and unlabeled Vegas data. |
| B-continued | `exp_B_continued_control.py` | Additional Vegas training from B's selected checkpoint; compute-matched control for F. |
| C | `exp_C_simclr_pretrain_and_fewshot.py` | SimCLR pretraining followed by supervised few-shot training. |
| D | `exp_D_simclr_semisup.py` | Semi-supervised training initialized with a pretrained SimCLR encoder. |
| E | `exp_E_full_supervised.py` | Fully supervised baseline. |
| F | `exp_F_nc_uda.py` | North Carolina unsupervised domain adaptation, initialized from B's selected checkpoint. |

The training package uses the native MMSegmentation U-Net model with custom PyTorch/XLA training loops. See the archived experiment plans in `docs/` for the full experimental protocol.

## Folder Layout

```text
experiments_A_to_F_complete/
├── README.md
├── exp_*.py                       # Seven training entry points
├── exp_A_supervised_fewshot.ipynb  # Experiment A notebook
├── common/                        # Shared model, datasets, evaluation, and XLA utilities
├── model_config_default.json
├── requirements_mmseg.txt
├── check_environment.py
├── check_rng_checkpoint.py
├── run_smoke_DE.sh
├── run_smoke_F.sh
├── setup_vm.sh
├── constraints_vm.txt
├── tests/                         # Original training-pipeline tests
├── analysis/
│   ├── analysis_core.py
│   ├── collect_results.py
│   ├── compute_statistics.py
│   ├── make_figures.py
│   ├── evaluate_checkpoints.py
│   ├── build_report_assets.py
│   ├── test_analysis.py
│   ├── analysis_config.example.json
│   ├── requirements-analysis.txt
│   ├── README_REPORT_POSTER.md
│   └── static_validation.json
├── docs/                          # Original instructions, repair notes, and plans
├── PACKAGE_MANIFEST.json           # Source locations and SHA-256 hashes
├── VALIDATION.json                 # Local packaging and validation results
└── analysis_test_output.txt        # Most recent local analysis-test outcome
```

## Training Environment and Entry Points

Run training commands from this folder. Use the compatible environment in which the experiments passed smoke testing. The packaged training requirements specify MMSegmentation 1.2.2, MMEngine 0.10.7, and compiled MMCV compatible with the installed PyTorch stack. For TPU runs, retain the matched PyTorch/PyTorch-XLA environment.

Environment checks and argument help:

```bash
python check_environment.py --device tpu
python exp_A_supervised_fewshot.py --help
python exp_F_nc_uda.py --help
```

Use `--device cpu` or `--device cuda` for the environment check when appropriate. Refer to `docs/ABC/`, `docs/DE/`, and `docs/F/` for experiment-specific arguments and checkpoint requirements. These are historical documents; statements about the contents or validation status of an older standalone package do not describe the entire consolidated folder.

The Linux/Bash smoke launchers have been renamed to avoid collisions:

| Command | Required environment variables |
| --- | --- |
| `bash run_smoke_DE.sh D` | `VEGAS_ROOT`, `ENCODER` (existing SimCLR encoder checkpoint) |
| `bash run_smoke_DE.sh E` | `VEGAS_ROOT` |
| `bash run_smoke_F.sh` | `VEGAS_ROOT`, `NC_ROOT`, `B_CKPT` (B's selected checkpoint) |

The launchers also support settings such as `WORK_BASE`, `SEED`, and `BASE_CHANNELS`. Replace references to `run_smoke.sh` in the original instructions with the corresponding renamed launcher above. Keep these launchers in the package root because they resolve the training scripts relative to their own location.

## Statistics, Figures, and Report Assets

The `analysis/` directory contains the replacement package supplied on December 5, 2026. Its detailed English guide is [README_REPORT_POSTER.md](analysis/README_REPORT_POSTER.md), including schemas, statistical safeguards, output definitions, and optional checkpoint evaluation.

Use a separate CPU analysis environment with Python 3.10 or later. From the package root:

```bash
python -m venv .venv_analysis
```

Activate it using the command for your shell:

```bash
# Linux/macOS
source .venv_analysis/bin/activate
```

```powershell
# Windows PowerShell
.\.venv_analysis\Scripts\Activate.ps1
```

Install the analysis dependencies:

```bash
python -m pip install -r analysis/requirements-analysis.txt
```

Create your configuration copy:

```bash
python -c "from pathlib import Path; import shutil; p=Path('analysis/analysis_config.json'); assert not p.exists(), 'Configuration already exists'; shutil.copyfile('analysis/analysis_config.example.json', p)"
```

Edit `analysis/analysis_config.json` to point to your actual result directories, Vegas and NC datasets, split file, and output directory. Relative paths are interpreted from the working directory; the commands below assume you remain in the package root. Absolute paths are useful when running from different directories.

Run the combined CPU analysis pipeline:

```bash
python analysis/build_report_assets.py all --config analysis/analysis_config.json
```

Or run individual stages:

```bash
python analysis/build_report_assets.py collect --config analysis/analysis_config.json
python analysis/build_report_assets.py statistics --config analysis/analysis_config.json
python analysis/build_report_assets.py plots --config analysis/analysis_config.json
python analysis/build_report_assets.py report-notes --config analysis/analysis_config.json
```

Use a new output directory for a new analysis run. See the detailed analysis guide for explicit overwrite options and stage-specific arguments.

Frozen-checkpoint inference is a separate, optional operation through `evaluate_checkpoints.py` or the `evaluate` subcommand. It requires a compatible training runtime and is not part of the CPU-only `all` pipeline. Follow the detailed analysis guide when choosing the runtime directory and checkpoint protocol.

## Validation Status

| Check | Recorded status |
| --- | --- |
| A–F smoke tests | Completed, as confirmed by the experiment owner; not rerun during packaging. |
| Copied source files | Verified against the recorded SHA-256 hashes. |
| Replacement analysis package | All 11 files extracted without code changes; bytes match the supplied ZIP. |
| Python syntax | Passed for the packaged Python files. |
| Analysis CLI help | Passed for `collect_results.py`, `compute_statistics.py`, and `evaluate_checkpoints.py`. |
| Plotting/report CLI and analysis tests | Runtime verification incomplete in the local Windows environment: NumPy and Matplotlib imports terminated with exit code `3228369023`. |
| Real-result analysis, checkpoint inference, and formal training | Not performed as part of consolidation or replacement. |

To run the supplied analysis tests in a working analysis environment:

```bash
cd analysis
python -m unittest test_analysis.py -v
```

See `VALIDATION.json` and `analysis_test_output.txt` for the local results. `analysis/static_validation.json` is the validation record supplied with the generated analysis package, not a record of successful local runtime tests.

## Provenance

Training sources:

- A, B, B-continued, and C: `experiments_BC_final/experiments_BC/`.
- D and E: `experiments_DE_smoke/`.
- F: `experiments_F_smoke/`.

The shared `common/` Python modules were byte-identical across these three source packages and were consolidated into one copy. Training code was preserved unchanged.

The current analysis source is:

```text
code_review/report_poster/generation_latest_F_20261205_065251_887067/report_poster_candidates.zip
```

The earlier analysis files and replacement-related metadata were backed up outside this folder at:

```text
../code_review/report_poster/backup_before_analysis_replace_20261205/
```

`PACKAGE_MANIFEST.json` records the provenance and hashes of the copied source files. Files authored during consolidation, such as this README, are not original archive contents.
