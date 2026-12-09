"""Array-level (connected component) statistics; NumPy plus SciPy or OpenCV."""
import numpy as np


def label_components(binary):
    """8-connected components. Returns (labels, count)."""
    binary = np.asarray(binary, dtype=bool)
    try:
        from scipy import ndimage
        labels, count = ndimage.label(binary, structure=np.ones((3, 3), dtype=bool))
        return labels, int(count)
    except ImportError:
        import cv2
        count, labels = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
        return labels, int(count) - 1


def component_areas(binary):
    labels, count = label_components(binary)
    if count == 0:
        return np.zeros(0, dtype=np.int64)
    return np.bincount(labels.ravel(), minlength=count + 1)[1:].astype(np.int64)


def size_bin(areas, thresholds):
    """0 small (<= t1), 1 medium (<= t2), 2 large."""
    t1, t2 = thresholds
    return np.where(areas <= t1, 0, np.where(areas <= t2, 1, 2))


def object_stats(reference, prediction, thresholds, valid=None, coverage=0.5):
    """Array-level detection counts for one image.

    A reference array counts as detected when at least `coverage` of its pixels are
    predicted PV; a predicted component counts as correct when at least `coverage`
    of its pixels are reference PV.
    """
    gt = np.asarray(reference, dtype=bool)
    pred = np.asarray(prediction, dtype=bool)
    if valid is not None:
        gt = gt & valid
        pred = pred & valid
    out = dict(n_ref=0, n_ref_detected=0, n_ref_by_bin=[0, 0, 0], detected_by_bin=[0, 0, 0],
               n_pred=0, n_pred_correct=0)
    ref_lab, n_ref = label_components(gt)
    if n_ref:
        flat = ref_lab.ravel()
        area = np.bincount(flat, minlength=n_ref + 1)[1:]
        hit = np.bincount(flat, weights=pred.ravel().astype(np.float64), minlength=n_ref + 1)[1:]
        detected = hit >= coverage * area
        bins = size_bin(area, thresholds)
        out["n_ref"] = int(n_ref)
        out["n_ref_detected"] = int(detected.sum())
        out["n_ref_by_bin"] = [int((bins == b).sum()) for b in range(3)]
        out["detected_by_bin"] = [int((detected & (bins == b)).sum()) for b in range(3)]
    pred_lab, n_pred = label_components(pred)
    if n_pred:
        flat = pred_lab.ravel()
        area = np.bincount(flat, minlength=n_pred + 1)[1:]
        hit = np.bincount(flat, weights=gt.ravel().astype(np.float64), minlength=n_pred + 1)[1:]
        out["n_pred"] = int(n_pred)
        out["n_pred_correct"] = int((hit >= coverage * area).sum())
    return out
