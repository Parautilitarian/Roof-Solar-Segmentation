#!/usr/bin/env bash
# Ubuntu/Debian x86_64; run after installing OS packages documented in README.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-$HOME/venvs/roof-solar-de}"
"$PYTHON_BIN" -c 'import sys,platform; assert (3,10)<=sys.version_info[:2]<=(3,12), "Use Python 3.10-3.12"; assert platform.machine()=="x86_64", "This setup targets Linux x86_64"'
"$PYTHON_BIN" -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
mkdir -p install_logs
set -o pipefail
python -m pip install --upgrade 'pip<26' 'setuptools<81' wheel
python -m pip install -c constraints_vm.txt 'numpy==1.26.4' 'torch==2.6.0' 'torch_xla[tpu]==2.6.0' -f https://storage.googleapis.com/libtpu-releases/index.html -f https://storage.googleapis.com/libtpu-wheels/index.html
python -m pip install -c constraints_vm.txt ninja psutil 'opencv-python-headless<4.12' 'mmengine==0.10.7' Pillow matplotlib scipy prettytable ftfy regex
MMCV_WITH_OPS=1 FORCE_CUDA=0 MAX_JOBS="${MAX_JOBS:-2}" python -m pip install -v -c constraints_vm.txt --no-build-isolation --no-binary=mmcv 'mmcv==2.1.0' 2>&1 | tee install_logs/mmcv_install.log
python -m pip install -c constraints_vm.txt 'mmsegmentation==1.2.2'
python -m pip check
python -c 'import torch, torch_xla, mmcv, mmcv._ext, mmengine, mmseg; from mmseg.models import UNet, FCNHead, EncoderDecoder; print("Imports OK", torch.__version__, torch_xla.__version__, mmcv.__version__, mmseg.__version__)'
python -m pip freeze > install_logs/installed_versions.txt
printf 'Packages installed. Activate with: source "%s/bin/activate"\n' "$VENV_DIR"
echo 'Next: restore your course TPU environment, export PJRT_DEVICE=TPU, then python check_environment.py --device tpu'
