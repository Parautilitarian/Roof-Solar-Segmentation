F VM smoke-test package
Use the course TPU VM environment in which B already runs. Do not upgrade dependencies automatically.
Set VEGAS_ROOT, NC_ROOT, and B_CKPT to real absolute paths, then run bash run_smoke.sh.
The default is seed 42 and base_channels 64. They must match B. SEED and BASE_CHANNELS can override them.
SPLIT_JSON defaults to $VEGAS_ROOT/semi_splits.json and must be the same file B used.
B_CKPT must be B's best_model.pth. Keep run_config, history, and metrics_summary from the same directory if you can.
B's smoke best checkpoint may be used for diagnosis. It must not be used for a formal F run.
NC keeps images/train, val, and test consistent with split.csv: Raleigh, Durham, and Charlotte.
Training reads only Raleigh images. Selection uses Vegas val. NC labels and Durham/Charlotte pixels are not read.
Each launch creates a new directory: 20 steps, validation at steps 10 and 20, batch 2 per branch, crop 512, staged.
Check exit code 0, the line "Finished Experiment F training (smoke)," and checkpoint, history, and metrics_summary.
nc_charlotte_protocol2_metrics in metrics_summary should be null.

This package changes only F's NumPy RNG serialization and restore, to basic types compatible with weights_only=True.
The original API candidate and generation progress were not edited. The attached API note is not a measured report.
Local checks covered syntax, the CLI, the ZIP, and the source of common. Importing the local numeric dependencies exited abnormally, so there was no runtime check.
The launcher runs check_rng_checkpoint.py on the VM to verify save, load, and RNG reconstruction, then runs a smoke test on real data.
The TPU was not used. F was not reviewed end to end. Resume equivalence and formal evaluation are still to be checked.
Do not run more than one experiment at a time on a single chip. If a run fails, keep console.log.

Additional fix: torch.__version__ in the environment metadata is converted to str, so a TorchVersion object does not make a weights_only=True load fail. The metadata-type regression was checked with a stand-in version class. A real torch save and load is still verified by check_rng_checkpoint.py on the VM.

Resume compatibility: the outer python_rng state and the inner state list are converted back to tuples before random.setstate. Both the original tuple form and the list form reproduced the same random sequence. TPU resume is still to be run.
