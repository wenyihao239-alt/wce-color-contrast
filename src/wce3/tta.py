"""Zero-retraining adaptation probes for frozen detectors.

Tier 2a: TTN  - mix source BN statistics with target-batch statistics.
Tier 2b: AQR  - architecture-agnostic per-channel quantile recalibration of
                intermediate activations (source quantiles -> target quantiles).
Tier 2c: input-side inverse photometric alignment (1-D quantile mapping).
"""
import numpy as np
import torch
import torch.nn as nn


# ------------------------------------------------------------------ TTN
class TTN:
    """Temporarily replace BN running statistics with a source/target mixture."""

    def __init__(self, model, gamma=0.5):
        self.model = model
        self.gamma = gamma
        self.handles = []
        self.saved = {}

    def _pre(self, mod, inp):
        x = inp[0]
        if x.dim() != 4:
            return
        with torch.no_grad():
            m = x.mean(dim=(0, 2, 3))
            v = x.var(dim=(0, 2, 3), unbiased=False)
        self.saved[id(mod)] = (mod.running_mean.clone(), mod.running_var.clone())
        g = self.gamma
        mod.running_mean.copy_((1 - g) * mod.running_mean + g * m)
        mod.running_var.copy_((1 - g) * mod.running_var + g * v)

    def _post(self, mod, inp, out):
        if id(mod) in self.saved:
            rm, rv = self.saved.pop(id(mod))
            mod.running_mean.copy_(rm)
            mod.running_var.copy_(rv)

    def __enter__(self):
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                self.handles.append(m.register_forward_pre_hook(self._pre))
                self.handles.append(m.register_forward_hook(self._post))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
        self.handles.clear()


# ------------------------------------------------------------------ AQR
def module_list(model, idxs=(4, 6, 8, 10, 13, 16, 19, 22)):
    seq = model.model
    out = []
    for i in idxs:
        if i < len(seq):
            out.append((i, seq[i]))
    return out


def _quantiles(x, q=64):
    """x: (N,C,H,W) -> (C,q) quantiles over N,H,W."""
    n, c, h, w = x.shape
    xc = x.permute(1, 0, 2, 3).reshape(c, -1).float()
    qs = torch.linspace(0, 1, q, device=x.device)
    return torch.quantile(xc, qs, dim=1).transpose(0, 1).contiguous()  # (C,q)


def _sample_channels(x, k=4096, seed=0):
    """x: (N,C,H,W) -> (C,<=k) evenly strided per-channel samples (CPU float32)."""
    n, c, h, w = x.shape
    xc = x.permute(1, 0, 2, 3).reshape(c, -1).float()
    m = xc.shape[1]
    if m > k:
        xc = xc[:, :: max(1, m // k)][:, :k]
    return xc.cpu()


def collect_source_quantiles(model, loader, device, q=64, max_images=512,
                             idxs=(4, 6, 8, 10, 13, 16, 19, 22)):
    """Stream per-channel activation samples on source images, then quantile."""
    layers = dict(module_list(model, idxs))
    store = {i: [] for i in layers}
    handles = []

    def make_hook(i):
        def hook(mod, inp, out):
            store[i].append(_sample_channels(out.detach(), 4096, i))
        return hook

    for i, m in layers.items():
        handles.append(m.register_forward_hook(make_hook(i)))
    n = 0
    model.eval()
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            x = batch.to(device)
            model(x)
            n += x.shape[0]
            print(f"  quantile batch {bi} n={n}", flush=True)
            if n >= max_images:
                break
    for h in handles:
        h.remove()
    out = {}
    for i, chunks in store.items():
        x = torch.cat(chunks, 1)  # (C, k*B)
        qs = torch.linspace(0, 1, q)
        out[i] = torch.quantile(x, qs, dim=1).transpose(0, 1).numpy().astype(np.float32)
    return out


class AQR:
    """Per-channel quantile alignment of intermediate activations."""

    def __init__(self, model, source_q, beta=1.0, q=64, idxs=(4, 6, 8, 10, 13, 16, 19, 22)):
        self.model = model
        self.beta = beta
        self.q = q
        self.source = {int(k): torch.from_numpy(v) for k, v in source_q.items()}
        self.handles = []
        self.layers = dict(module_list(model, idxs))

    def _hook(self, i):
        src = self.source[i]

        def hook(mod, inp, out):
            if not out.is_floating_point():
                return out
            q = self.q
            n, c, h, w = out.shape
            xc = out.permute(1, 0, 2, 3).reshape(c, -1)
            m = xc.shape[1]
            step = max(1, m // 8192)
            xs = xc[:, ::step][:, :8192]
            qs = torch.linspace(0, 1, q, device=out.device)
            tq = torch.quantile(xs.float(), qs, dim=1).transpose(0, 1)  # (C,q)
            # map target quantile knots -> source quantile knots
            idx = torch.searchsorted(tq.detach().contiguous(), xc.detach().contiguous()).clamp(1, q - 1)
            lo = torch.gather(tq, 1, idx - 1)
            hi = torch.gather(tq, 1, idx)
            wgt = ((xc - lo) / (hi - lo + 1e-6)).clamp(0, 1)
            s = src.to(out.device).float()
            mapped = torch.gather(s, 1, idx - 1) * (1 - wgt) + torch.gather(s, 1, idx) * wgt
            mapped = mapped.reshape(c, n, h, w).permute(1, 0, 2, 3)
            return (1 - self.beta) * out + self.beta * mapped.to(out.dtype)

        return hook

    def __enter__(self):
        for i, m in self.layers.items():
            if i in self.source:
                self.handles.append(m.register_forward_hook(self._hook(i)))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
        self.handles.clear()


# ------------------------------------------------------- input alignment
def _quantile_map(src_vals, tgt_vals, x, q=256):
    """Map x (target statistics) back to the source distribution."""
    qs = np.linspace(0, 1, q)
    a = np.quantile(src_vals, qs)
    b = np.quantile(tgt_vals, qs)
    # monotone in b; interpolate source value at the matched quantile
    return np.interp(x, b, a)


def fit_input_alignment(src_stats, tgt_stats, q=128):
    """src_stats/tgt_stats: dict with L/a/b samples (1-D arrays)."""
    out = {}
    for k in ("L", "a", "b"):
        s, t = np.asarray(src_stats[k]), np.asarray(tgt_stats[k])
        qs = np.linspace(0, 1, q)
        out[k] = (np.quantile(t, qs), np.quantile(s, qs))
    return out


def apply_input_alignment(rgb, align):
    """rgb float 0..255 -> photometrically aligned to the source domain."""
    from .color import lab_to_rgb, rgb_to_lab
    lab = rgb_to_lab(rgb)
    for j, k in enumerate(("L", "a", "b")):
        tq, sq = align[k]
        lab[..., j] = np.interp(lab[..., j], tq, sq)
    return np.clip(lab_to_rgb(lab, clip=True), 0, 255)
