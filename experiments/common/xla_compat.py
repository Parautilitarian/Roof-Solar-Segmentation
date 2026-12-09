"""Single-process devices. No course API, resource allocation, or credentials.

TPU is required by default. CPU/CUDA are explicit debugging choices.
Use the course VM's matching torch/torch_xla environment; this module does not
install packages or infer a TPU model from the device ordinal.
"""
import os
from pathlib import Path
import torch

_BACKEND = None
_XM = None
_XR = None
_XLA = None


def get_device(backend="tpu"):
    global _BACKEND, _XM, _XR, _XLA
    if backend not in {"tpu", "cpu", "cuda"}:
        raise ValueError("Choose tpu, cpu, or cuda explicitly")
    if backend == "tpu":
        try:
            import torch_xla as xla
            import torch_xla.runtime as xr
            import torch_xla.core.xla_model as xm
        except ImportError as exc:
            raise RuntimeError("TPU requires a matching torch/torch_xla environment") from exc
        if xr.device_type() != "TPU":
            raise RuntimeError(f"Expected TPU backend, got {xr.device_type()!r}")
        if xr.world_size() != 1:
            raise RuntimeError("This experiment supports one process only, not distributed training")
        _XLA, _XR, _XM = xla, xr, xm
        device = xla.device() if hasattr(xla, "device") else xm.xla_device()
        print(f"torch={torch.__version__}, torch_xla={xla.__version__}, backend=TPU", flush=True)
    elif backend == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA explicitly requested but unavailable")
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    _BACKEND = backend
    print(f"Device: {device}; single-process; hardware model is not inferred", flush=True)
    return device


def is_xla_available():
    return _BACKEND == "tpu"


def get_rank():
    return 0


def get_world_size():
    return 1


def is_master_process():
    return True


def master_print(*args, **kwargs):
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def mark_step():
    if _BACKEND == "tpu":
        if hasattr(_XLA, "sync"):
            _XLA.sync()
        else:
            _XM.mark_step()


def optimizer_step(optimizer, barrier=True):
    if _BACKEND == "tpu":
        _XM.optimizer_step(optimizer, barrier=barrier)
    else:
        optimizer.step()


def save_checkpoint(state, filepath, master_only=True):
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if _BACKEND == "tpu":
        _XM.save(state, str(temporary), master_only=master_only)
    else:
        torch.save(state, temporary)
    os.replace(temporary, path)


def wrap_loader(data_loader, device):
    if device.type == "xla":
        from torch_xla.distributed.parallel_loader import MpDeviceLoader
        return MpDeviceLoader(data_loader, device)
    return data_loader
