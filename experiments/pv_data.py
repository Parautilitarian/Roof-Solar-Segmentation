"""Solar-array task metadata and metrics. No training dependencies."""
import hashlib
import json
from pathlib import Path

TASK = 'solar_pv_array_segmentation'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def require_pv_dataset(root):
    root = Path(root)
    meta = json.loads((root / 'pv_dataset.json').read_text(encoding='utf-8'))
    if meta.get('task') != TASK or meta.get('classes') != ['background', 'solar_pv_array']:
        raise ValueError('Requires explicit solar PV labels; building/roof masks are not PV ground truth')
    if not meta.get('label_source'):
        raise ValueError('PV label provenance is required')
    return meta


def pv_metrics(tp, fp, fn, tn):
    def ratio(a, b):
        return a / b if b else 0.0
    return dict(pv_iou=ratio(tp, tp+fp+fn), pv_dice=ratio(2*tp, 2*tp+fp+fn),
                pv_precision=ratio(tp, tp+fp), pv_recall=ratio(tp, tp+fn),
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                zero_denominator_policy='return_zero')
