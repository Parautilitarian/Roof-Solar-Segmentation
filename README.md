# Roof Solar Segmentation

ECE 661 final project: label-efficient U-Net segmentation of rooftop solar arrays, trained on California and evaluated on Connecticut and New York.

## Layout

| Path | Contents |
|---|---|
| `data/` | Raw inputs, the earlier Connecticut export, and archives of the prepared CA, CT, and NY sets. See `data/README.md`. |
| `notebooks/` | Domain preparation notebooks and the earlier API generation notebooks. |
| `experiments/` | Training, evaluation, and analysis package. Run the shell scripts from this directory. |
| `results/formal_v3.2_final/` | Metrics, logs, and figures from the formal v3.2 run. |
| `docs/plans/` | Experimental plan (English text and bilingual PDF). |
| `docs/poster/` | Course poster. |
| `docs/Model_readme_v3.2.pdf` | Model notes for the v3.2 run. |
| `archive/code_review/` | Saved outputs from the API code-generation notebooks. |

## Prepared data

The sets used for training are archived. From the repository root:

```bash
tar -xf data/archives/processed_CA-001.tar
tar -xf data/archives/processed_CT_NY-002.tar
```

Those commands restore `data/processed/CA`, `data/processed/CT`, and `data/processed/NY`. `data/processed/ct_solar/` is a separate, earlier Connecticut export and is not the protocol split.

## Training

```bash
cd experiments
python check_processed_data.py
SMOKE=1 bash run_formal_v3.sh
```

Run details, environment variables, and the evaluation protocol are in `experiments/README.md`.
