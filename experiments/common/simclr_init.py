"""Loading the exported SimCLR encoder for C fine-tuning and D (stdlib + torch)."""
import hashlib
from pathlib import Path

import torch

from common.protocol_v3 import data_signature
from common.v2_training import TRAINING_SPEC, check_same_norm


def load_simclr_encoder(path, args, split_hash):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SimCLR encoder checkpoint not found: {path}")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or "encoder_state_dict" not in data:
        raise ValueError("Expected the simclr_encoder.pth exported by experiment C pretraining")
    meta = data.get("config", {})
    if meta.get("stage") != "pretrain":
        raise ValueError("Loading a fine-tuned segmentation checkpoint as SimCLR encoder is prohibited")
    if meta.get("training_spec") != TRAINING_SPEC:
        raise ValueError(f"Encoder was produced by training_spec={meta.get('training_spec')!r}, expected {TRAINING_SPEC}")
    check_same_norm(meta, args, "SimCLR encoder export")
    expected = dict(seed=args.seed, split_sha256=split_hash, data_signature=data_signature(args.ca_root),
                    base_channels=args.base_channels, label_ratio=args.label_ratio)
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"SimCLR source mismatch: {key}")
    return data["encoder_state_dict"], hashlib.sha256(path.read_bytes()).hexdigest(), meta
