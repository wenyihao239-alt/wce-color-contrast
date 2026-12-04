"""Drop-in per-epoch Manifold-Dyn augmentation for YOLOv5 utils/dataloaders.py.

Insert after ``img, (h0, w0), (h, w) = self.load_image(index)`` in
``LoadImagesAndLabels.__getitem__``::

    if os.environ.get('WCE_DYNAMIC_MANIFOLD') == '1' and self.augment and random.random() < 0.8:
        img = wce_dynamic_manifold(img, self.im_files[index])

Then append this helper to the same module.  The source directory is the
calibrated ``S`` rendering; the helper reads the matching ``O`` frame from
``data/v2/O`` and blends in CIELAB with lambda ~ U(0,1), eta ~ U(0.3,1), plus a
row-normalised 3x3 CCM perturbation in linear sRGB (diag sigma=0.04,
off-diag sigma=0.02).
"""
import random

import cv2
import numpy as np

_S2L = None
_L2S = None


def _init_luts():
    global _S2L, _L2S
    cv2.setNumThreads(1)
    x = np.arange(256, dtype=np.float32) / 255.0
    _S2L = np.where(x <= 0.04045, x / 12.92,
                    ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)
    y = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
    z = np.where(y <= 0.0031308, y * 12.92,
                 1.055 * np.power(y, 1.0 / 2.4) - 0.055)
    _L2S = np.clip(z * 255.0, 0, 255).round().astype(np.uint8)


def wce_dynamic_manifold(img, im_file):
    """BGR uint8 in/out; returns a fresh manifold sample for this epoch."""
    if _S2L is None:
        _init_luts()
    o_path = im_file.replace('/S/images/', '/O/images/')
    if o_path == im_file:
        return img
    o = cv2.imread(o_path)
    if o is None:
        return img
    if o.shape[:2] != img.shape[:2]:
        o = cv2.resize(o, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    lab_s = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
    lab_o = cv2.cvtColor(o, cv2.COLOR_BGR2Lab)
    lam = random.uniform(0.0, 1.0)
    eta = random.uniform(0.3, 1.0)
    lab = lab_o.copy()
    lab[..., 0] = cv2.addWeighted(lab_o[..., 0], 1.0 - lam, lab_s[..., 0], lam, 0.0)
    lab[..., 1] = cv2.addWeighted(lab_o[..., 1], 1.0 - eta, lab_s[..., 1], eta, 0.0)
    lab[..., 2] = cv2.addWeighted(lab_o[..., 2], 1.0 - eta, lab_s[..., 2], eta, 0.0)
    rgb = cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)
    lin = _S2L[rgb]
    M = np.eye(3, dtype=np.float32)
    M += np.diag(np.random.normal(0.0, 0.04, 3).astype(np.float32))
    off = np.random.normal(0.0, 0.02, (3, 3)).astype(np.float32)
    np.fill_diagonal(off, 0.0)
    M += off
    M = M / M.sum(1, keepdims=True)
    lin = np.clip(lin @ M.T, 0.0, 1.0)
    idx = (lin * 4095.0).astype(np.uint16)
    return _L2S[idx]
