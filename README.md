# Few-Label Rooftop Solar Panel Segmentation and Cross-State Transfer

Yachen He and Bruce Chen  
Department of Electrical and Computer Engineering, Duke University  
ECE 661 course project

Pixel-level masks of rooftop solar panels exist for only a few U.S. regions, and panel pixels cover less than 0.1% of a typical aerial scene. This repository trains one U-Net (29.06M parameters, MMSegmentation) on California imagery and tests whether unlabeled images, or a handful of labels in a new state, recover accuracy in Connecticut and New York.

Three protocols share the architecture, loss, optimizer, and evaluation rule:

| Protocol | What changes | Result |
|---|---|---|
| 1. Direct transfer | California only. Mean Teacher uses 60 labeled and 240 unlabeled training tiles. SimCLR pretrains the encoder. A full-label run (300 tiles) is the reference. | Mean Teacher gains **+0.026** PV IoU on the California test set (95% interval [+0.001, +0.045]). SimCLR does not help, and with Mean Teacher it lowers New York IoU. Zero-shot PV IoU falls from 0.23–0.29 in California to 0.07–0.13 in Connecticut and 0.04–0.11 in New York. |
| 2. Unsupervised adaptation | The same number of extra Mean Teacher steps on unlabeled Connecticut and New York tiles, compared with extra steps on unlabeled California tiles. | Target images **lower** Connecticut IoU by 0.058 and New York IoU by 0.040. At a 0.95 confidence threshold, fewer than 0.0002% of the accepted pseudo-labels are panels, so the update mostly teaches background. |
| 3. Few target labels | Fine-tune on 5, 10, or 20 labeled target tiles. | Ten target tiles reach **0.336** PV IoU on Connecticut (from the full-label California model) and **0.154** on New York (from the adapted model). Training from scratch on New York stays at 0. |

PV IoU is pooled over all test pixels. Intervals are spatial-block bootstraps of a single seed (42). They describe this test set, not variation across retrainings. The manuscript is `paper/main.tex`, with a Markdown copy in `paper/manuscript.md`.

## Repository layout

| Path | Contents |
|---|---|
| `experiments/` | Training, evaluation, and analysis. Run the shell scripts from this directory. The training guide is `experiments/README.md`. |
| `data/` | Raw inputs, preparation notes, and archives of the processed California, Connecticut, and New York sets. |
| `notebooks/` | Domain preparation notebooks and the earlier API generation notebooks. |
| `results/formal_v3.2_final/` | Released run: logs, metrics, figures, and Protocol 3 fine-tuning (`finetune_v3.1/`). |
| `paper/` | NeurIPS-style manuscript, bibliography, figure script, and the formatting template. |
| `docs/plans/` | English experimental plan. |
| `docs/poster/` | Course poster and the spoken poster script. |
| `archive/code_review/` | Saved outputs from the API code-generation notebooks. |

## Requirements

Training expects Python with PyTorch, a matching MMCV build, and the packages in `experiments/requirements_mmseg.txt` (MMSegmentation 1.2.2, MMEngine 0.10.7). The reported run used a course TPU. GroupNorm (32 groups) replaces BatchNorm: on that TPU, BatchNorm running variances became negative and every evaluation was NaN.

Data preparation uses NumPy, Pillow, pandas, rasterio, shapely, pyproj, and matplotlib. New York needs a JPEG 2000 driver. Details are in `data/README.md`.

## Data

Processed images are archived, not unpacked. From the repository root:

```bash
tar -xf data/archives/processed_CA-001.tar
tar -xf data/archives/processed_CT_NY-002.tar
```

That restores `data/processed/CA`, `data/processed/CT`, and `data/processed/NY`. `data/processed/ct_solar/` is an earlier Connecticut export and is not the split used for training.

California annotations are in `data/CA/`. The GeoTIFF tiles are not in this checkout. Connecticut raw files are in `data/CT/`. New York raw imagery is not included; see `data/NY/README.md`. `data/NC/` holds building-footprint archives from an earlier task and is not part of this benchmark.

## Reproduce the reported run

Script defaults are not the reported settings. The released run fixed these values after BatchNorm failures made the tuning search unusable. From `experiments/`, with processed data in `../data/processed`:

```bash
python check_environment.py --device tpu
python check_processed_data.py

# 20 steps per stage
SMOKE=1 bash run_formal_v3.sh

# settings recorded in results/formal_v3.2_final/run_settings.log
LR=0.01 MOMENTUM=0.9 FG_CROP_PROB=0.5 LOSS_TYPE=ce \
EMA_DECAY=0.99 CONF_BG=0.95 CONF_PV=0.95 UNSUP_WEIGHT=1.0 \
RAMPUP_B=750 RAMPUP_ADAPT=500 SIMCLR_LR=0.01 BATCH_SIZE=4 \
MAIN_ITERS=4000 ADAPT_ITERS=4000 SIMCLR_ITERS=4000 VAL_INTERVAL=2000 \
SEEDS=42 NORM_TYPE=GN \
RUN_ROOT=../results/formal_v3.2_rerun \
bash run_formal_v3.sh

RUN_ROOT=../results/formal_v3.2_rerun bash run_final_eval_v3.sh
RUN_ROOT=../results/formal_v3.2_rerun bash run_finetune_v3.sh
```

Use a new `RUN_ROOT`. Pointing it at `results/formal_v3.2_final` resumes that directory and skips stages that already finished. Checkpoints are not in the repository. Metrics, per-image scores, and figures are.

`paper/make_paper_figures.py` reads `results/formal_v3.2_final/analysis` and `results/formal_v3.2_final/finetune_v3.1/analysis` and writes `paper/figures/`.

## Citation

```bibtex
@misc{he2026fewlabelpv,
  title  = {Few-Label Rooftop Solar Panel Segmentation and Cross-State Transfer Across {U.S.} Aerial Imagery},
  author = {He, Yachen and Chen, Bruce},
  year   = {2026},
  note   = {ECE 661 course project, Duke University}
}
```
