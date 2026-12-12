Fresh VM: install the environment first, then run the smoke procedure below

For Ubuntu/Debian, Linux x86_64, Python 3.10–3.12. If the Python version does not match, prepare a compatible interpreter and point PYTHON_BIN at it. Do not force the install.
From the directory that contains the uploaded ZIP:
  sudo apt-get update
  sudo apt-get install -y python3 python3-venv python3-dev python3-pip build-essential libgl1 libglib2.0-0 unzip
  unzip experiments_DE_smoke_fresh_vm.zip
  cd experiments_DE_smoke
  bash setup_vm.sh
  source "$HOME/venvs/roof-solar-de/bin/activate"
  export PJRT_DEVICE=TPU
  python check_environment.py --device tpu

The install script follows the version set already recorded in the project's terminal.txt: torch/XLA 2.6.0, mmcv 2.1.0, mmengine 0.10.7, mmseg 1.2.2. It builds MMCV from source with CPU extensions. It does not use mmcv-lite or a CUDA toolchain. Compilation can take a long time. The log is install_logs/mmcv_install.log. The installed versions are written to installed_versions.txt.
The install script only installs software and checks imports. It does not request a TPU, change drivers, or run training. This combination still has to be installed and checked on this VM. It is not guaranteed to compile on every system.
If you do not have sudo, an administrator must preinstall the system packages. The course TPU should already be attached to this VM, and the current shell should have loaded the official course environment.
If ACCELERATOR_TYPE is missing or the device is not visible, restore the environment that the course assigned to this VM. Do not guess or copy a TPU topology from an old instance. PJRT_DEVICE=TPU only selects a backend. It does not create a TPU.
The install script does not activate the environment in the parent shell. Run the source command above. A new SSH session must activate the environment again.
If there is no C encoder checkpoint yet, run E first. D must wait until C's canonical encoder export is ready.

References:
https://docs.pytorch.org/xla/release/r2.6/contribute/configure-environment.html
https://docs.cloud.google.com/tpu/docs/run-calculation-pytorch
https://mmcv.readthedocs.io/en/latest/get_started/build.html
https://mmsegmentation.readthedocs.io/en/main/get_started.html
This package keeps the existing experiment XLA interface. It was not migrated to the newer TorchTPU.

--------------------
D/E VM smoke-test package

Contents: generated D and E (D's extra backslash is fixed), the BC-final common modules, the environment check, the dependency list, the model config, and the original plan and TPU notes.
Not included: data, C encoder weights, API transcripts, secrets, or a virtual environment. D and E only had newlines normalized to LF. Training logic was not changed.

On a course VM where B already runs:
  unzip experiments_DE_smoke.zip
  cd experiments_DE_smoke
  python -m compileall -q common exp_D_simclr_semisup.py exp_E_full_supervised.py
  python check_environment.py --device tpu
The environment check runs a small synthetic forward and backward. It is not a smoke test on real data. Do not upgrade torch or torch_xla automatically. The dependency list is for checking versions, not for a blind install.

Set real paths:
  export VEGAS_ROOT=/your/actual/path/spacenet_vegas
  export WORK_BASE=/mnt/group/roof_solar/work_dirs
The Vegas root needs images/train, images/val, masks_mmseg/train, masks_mmseg/val, and split.csv.

Run E first. It does not need C weights or an L/U list:
  bash run_smoke.sh E

Then run D:
  export ENCODER=/your/actual/path/exp_C/seed_42/smoke/pretrain/simclr_encoder.pth
  export SPLIT_JSON="$VEGAS_ROOT/semi_splits.json"
  bash run_smoke.sh D
D must use C's canonical encoder export. Do not substitute the fine-tuned best_model.pth. If the export does not exist, run C with pretrain_only in the existing BC project first. This package does not contain C and does not start it.
The default is seed 42 and base_channels 64. If C used other values, set SEED and BASE_CHANNELS to match.
A C smoke export is enough for diagnosis. A formal experiment must use the same pretrained weights as the formal C run.

Both scripts use batch 2, crop 512, SGD, staged mode, 20 steps, and validation at steps 10 and 20. They do not touch NC. D uses 2 images per branch.
Run them one after another on a single-chip TPU. Do not start D and E at the same time. Each launcher creates its own directory, saves console.log, and does not overwrite old results.
Check exit code 0, that step 20 of 20 finished, that validation finished, and that seed_42/smoke contains latest_model.pth, best_model.pth, history.jsonl, and metrics_summary.json.
The training log prints only at steps 1 and 20. Validation prints a stage line. Waiting on compilation is not a deadlock.
Running the launcher again starts a new smoke directory. To resume, call the original training script with the original work_dir, the original arguments, and --resume.

Local checks covered Python syntax, the real CLI, imported symbols from common, file hashes, and ZIP integrity. Training dependencies were not imported, and no TPU training was run.
REPAIR_GUIDE_DE.txt is a note generated from the API. It is not a verified report. Its C commands must be run in the separate BC project.
Full agreement with the plan, accuracy, and resume equivalence are still to be checked. This package is for this smoke test.
