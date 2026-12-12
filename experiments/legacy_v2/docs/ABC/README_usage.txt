SGD update (2026-12-03)
Experiment A and check_environment.py both use SGD: lr=0.001, momentum=0, weight_decay=0.0001, foreach=False.
The original polynomial schedule is kept (power=0.9, no warmup), with one update per step.
Temporary image statistics, per-layer gradient copies back to the CPU, and scans of optimizer second moments and parameters were removed. Basic loss and data checks remain.
run_config and checkpoints record optimizer_config and scheduler_config. Resuming an old AdamW run, or a run that lacks this config, is not allowed.
Create a new work_dir and train from scratch. The notebook's default directory is exp_A_mmseg_sgd.
Updating the native model package does not require reinstalling dependencies. This package contains only experiment A. Requirements for B–F are in the attached final plan.
Suggested command on a TPU remote shell (adjust data paths):
python exp_A_supervised_fewshot.py --vegas_root "$HOME/roof_solar_data/spacenet_vegas" --work_dir /mnt/group/roof_solar/work_dirs/exp_A_mmseg_sgd_smoke --device tpu --seed 42 --batch_size 2 --img_size 256 --lr 0.001 --smoke_test
Then use a new work_dir and --overfit_test. Formal training uses another new directory, adds --nc_root, and drops the diagnostic flags.
The model, data, and environment notes from the original package are kept below. VALIDATION.txt is the record for the current change.

Native MMSegmentation U-Net replacement

1. What changed
common/unet_model.py now imports EncoderDecoder from MMSegmentation 1.2.2.
Internally it is the official UNet backbone, an FCNHead main head, and an FCNHead auxiliary head.
The previous custom BasicConvBlock, Decoder, and FCNHead are gone. There is no silent fallback model.
Reference structure:
https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/configs/_base_/models/fcn_unet_s5-d16.py

Defaults: base_channels=64, a 5-level encoder, InterpConv upsampling, main-head CE + 0.4 * auxiliary-head CE.
The official SyncBN config is changed to BN so it matches a single-process experiment. There are always two classes.
Odd-sized inputs are padded to a multiple of 16 before the forward pass, and the output is cropped back.
Training data are already RGB and already normalized by mean and std, so mmseg DataPreprocessor is not called again.
The training loop is still the existing PyTorch/XLA entry point, not an MMEngine Runner.
The native module does the network computation. The existing loop uses tensor-only CE and avoids extra metric and data-sample logic under XLA.
Evaluation still uses the repaired full-image sliding window with CPU aggregation, not MMSegmentation's test Runner.
Call this "a native MMSegmentation U-Net plus a custom XLA training loop." Do not claim that the full Runner was migrated.

2. How to replace the package
Unzip and place the files under experiments_tpu_generated on Drive:
MyDrive/project/experiments_tpu_generated/
Replace the three common files, the training entry point, and the notebook together. Back up the old files first.
Restart the Colab session, then open the new exp_A_supervised_fewshot.ipynb.
Data are still unpacked from the tar.gz or *_processed.tar.gz archives under project/data/spacenet_vegas/ and project/data/nc/.
The code still reads semi_splits.json strictly, uses only the 20% L for that seed, selects on val, and tests NC Charlotte last.
Unlabeled NC produces prediction figures only. It does not invent metrics. Smoke and overfit modes do not touch NC.
New outputs use the exp_A_mmseg directory so they do not overwrite results from the old architecture.
Old custom U-Net checkpoints are incompatible. Do not --resume an old checkpoint, and do not load while ignoring missing parameters.
Resume checks the architecture field.

3. The new dependencies are required
Versions: mmsegmentation==1.2.2, mmengine==0.10.7, a compiled mmcv>=2.0,<2.2.
Do not install mmcv and mmcv-lite together. Importing several MMSegmentation models can require mmcv._ext.
Installing only mmcv-lite does not guarantee that UNet can be imported. This package does not fake, hide, or monkeypatch MMCV ops.
torch, torchvision (if an upstream package needs it), the MMCV binary, and the Python/CUDA versions must match.
Install dependencies in a dedicated environment, then run:
python check_environment.py --device cpu
The script checks the real mmseg types, a forward pass, backward through the main and auxiliary heads, and an optimizer step.

GPU environment (an example baseline, not a universal install command for the current Colab):
Use a separate Python 3.10 environment, PyTorch 2.1.0 / torchvision 0.16.0 / CUDA 11.8, and numpy<2.
MMCV 2.1.0 must be installed from the official wheel index for that torch/CUDA pair. Do not install a mismatched wheel.
Installation and wheel selection:
https://mmcv.readthedocs.io/en/latest/get_started/installation.html
After a compatible compiled MMCV is installed:
python -m pip install -r requirements_mmseg.txt
python check_environment.py --device cuda

TPU environment:
Keep the course torch/torch_xla pair. Do not install the GPU example's torch wheel.
MMSegmentation 1.2.2 has not been verified for official TPU support in this package. Keeping an XLA path is not proof of compatibility.
A compiled MMCV that can be imported is required (a CPU-ops build for the current torch is worth trying), and it must then be checked on the TPU.
If no compatible wheel exists, the following is only a candidate source build on Linux. It is not guaranteed to match the course torch:
MMCV_WITH_OPS=1 FORCE_CUDA=0 MAX_JOBS=2 python -m pip install --no-build-isolation --no-binary=mmcv mmcv==2.1.0
A compiler and build dependencies are required. If compilation or the API fails, keep the log. Do not skip the dependency check and start training.
Before any formal TPU run:
python check_environment.py --device tpu
If it fails, fix the dependency or XLA compatibility problem. This package will not fall back to the custom U-Net or pretend that CPU success is TPU success.

4. Launch
Requesting a course TPU is still done by the user, outside this package, with ece661 compute start. The training files do not call the course API.
On the course VM, from the code directory, with real data paths:
python exp_A_supervised_fewshot.py --vegas_root /mnt/group/roof_solar/data/spacenet_vegas --nc_root /mnt/group/roof_solar/data/nc --work_dir /mnt/group/roof_solar/work_dirs/exp_A_mmseg_sgd --device tpu --seed 42 --smoke_test
Colab GPU debugging uses --device cuda. CPU debugging uses --device cpu.
Run check_environment.py first, then a 20-step smoke test, then overfit, then remove --smoke_test for formal training.
The default full run is 4000 steps, batch 4, crop 512. That is not a guarantee that the current GPU or TPU has enough memory. Measure first.
Seed outputs remain isolated as work_dir/seed_42/{smoke,overfit,formal}.

5. SimCLR and later experiments
model.encoder exposes the encoder ModuleList of the native UNet, not the whole backbone with the decoder.
model.encode(images) runs only the native downsampling encoder and returns the deep features.
model.load_encoder_weights(state) strictly matches encoder parameters of the same architecture.
This package does not add the B–F training loops. Interfaces such as the unlabeled dataset can still be reused.
Record results from the new architecture separately from the old one. A fair A–F comparison should use one version of the model and one training setup.

6. What was and was not checked
Local results are in VALIDATION.txt. The previous custom model's 10 passing tests do not apply to the new native model.
This package does not report an unrun native forward or backward, or an unrun TPU training job, as passed.
After dependencies are fully installed, run every test with: python -m unittest discover -s tests -v
