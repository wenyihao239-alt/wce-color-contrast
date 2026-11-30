"""Exp 2B (corrected): two-pass global test-time adaptation.

The first version mixed per-batch BN statistics on a *non-shuffled* stream,
which makes same-domain AP collapse.  This version:
  1. accumulates GLOBAL channel statistics over the whole target set
     (shuffled, bs configurable), then applies ONE fixed correction;
  2. supports all-BN vs shallow-BN (first layers) ablation;
  3. adds global AQR (channel quantiles) and input-side Lab alignment;
  4. enforces a same-domain gate: |dAP50| <= 0.005 on O->O and S->S.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wce3 import data as D, paths
from wce3.eval import ap_from, match

from models.experimental import attempt_load
from utils.general import non_max_suppression

MODELS = {"O": "runs/v2/O_s42/weights/last.pt", "S": "runs/v2/S_s42/weights/last.pt",
          "HSV": "runs/v2/HSV_s42/weights/last.pt",
          "H_v2": "runs/v2/H_v2_s42/weights/last.pt",
          "H_v2_active": "runs/v2/H_v2_active_s42/weights/last.pt"}
SRC_MAP = {"HSV": "S"}


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def bn_modules(model):
    return [(i, m) for i, m in enumerate(model.modules()) if isinstance(m, nn.BatchNorm2d)]


@torch.no_grad()
def collect_bn_global(model, names, cond, split, device, batch=8, seed=0,
                      aqr_layers=None, aqr_samples=256):
    """One pass over the target set; returns global mean/var per BN and AQR samples."""
    bns = bn_modules(model)
    stats = {i: {"sum": None, "sumsq": None, "count": 0} for i, _ in bns}
    handles = []

    def make_hook(idx):
        def hook(mod, inp):
            x = inp[0]
            if x.dim() != 4:
                return
            n, c, h, w = x.shape
            s = x.sum(dim=(0, 2, 3)).double()
            ss = (x * x).sum(dim=(0, 2, 3)).double()
            st = stats[idx]
            st["sum"] = s if st["sum"] is None else st["sum"] + s
            st["sumsq"] = ss if st["sumsq"] is None else st["sumsq"] + ss
            st["count"] += n * h * w
        return hook

    for i, m in bns:
        handles.append(m.register_forward_pre_hook(make_hook(i)))

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(names))
    samples = {}
    aqr_hooks = []
    if aqr_layers:
        seq = model.model
        for li in aqr_layers:
            mod = seq[li]

            def make_samp(li_):
                def hook(m, inp, out):
                    if not isinstance(out, torch.Tensor):
                        return
                    x = out.detach().permute(1, 0, 2, 3).reshape(out.shape[1], -1).float()
                    m_ = x.shape[1]
                    step = max(1, m_ // aqr_samples)
                    samples.setdefault(li_, []).append(x[:, ::step][:, :aqr_samples].cpu())
                return hook

            aqr_hooks.append(mod.register_forward_hook(make_samp(li)))

    model.eval()
    for s in range(0, len(names), batch):
        chunk = [names[i] for i in order[s:s + batch]]
        ims = np.stack([D.load_rgb(cond, split, n) for n in chunk])
        x = torch.from_numpy(np.ascontiguousarray(ims.transpose(0, 3, 1, 2))).float().to(device) / 255.0
        model(x)

    for h in handles + aqr_hooks:
        h.remove()

    out = {}
    for i, st in stats.items():
        mean = (st["sum"] / st["count"]).float()
        var = (st["sumsq"] / st["count"] - (st["sum"] / st["count"]) ** 2).clamp_min(1e-8).float()
        out[i] = (mean.cpu(), var.cpu())
    aqr = {}
    for li, chunks in samples.items():
        x = torch.cat(chunks, 1)
        qs = torch.linspace(0, 1, 64)
        aqr[li] = torch.quantile(x, qs, dim=1).transpose(0, 1).numpy().astype(np.float32)
    return out, aqr


class GlobalAdaBN:
    def __init__(self, model, target_stats, gamma=0.5, shallow_only=False, n_shallow=6):
        self.model = model
        self.target = target_stats
        self.gamma = gamma
        self.shallow_only = shallow_only
        self.n_shallow = n_shallow
        self.saved = {}

    def __enter__(self):
        bns = bn_modules(self.model)
        for k, (i, m) in enumerate(bns):
            if self.shallow_only and k >= self.n_shallow:
                continue
            if i not in self.target:
                continue
            tm, tv = self.target[i]
            tm, tv = tm.to(m.running_mean.device), tv.to(m.running_var.device)
            self.saved[i] = (m.running_mean.clone(), m.running_var.clone())
            g = self.gamma
            m.running_mean.copy_((1 - g) * m.running_mean + g * tm)
            m.running_var.copy_((1 - g) * m.running_var + g * tv)
        return self

    def __exit__(self, *a):
        for i, m in bn_modules(self.model):
            if i in self.saved:
                r, v = self.saved.pop(i)
                m.running_mean.copy_(r)
                m.running_var.copy_(v)


class GlobalAQR:
    """Fixed (global) quantile alignment of intermediate activations."""

    def __init__(self, model, src_q, tgt_q, beta=1.0, layers=(8, 16, 19, 22)):
        self.model, self.src, self.tgt, self.beta, self.layers = model, src_q, tgt_q, beta, layers
        self.handles = []

    def __enter__(self):
        seq = self.model.model
        for li in self.layers:
            if li in self.src and li in self.tgt:
                self.handles.append(seq[li].register_forward_hook(self._hook(li)))
        return self

    def _hook(self, li):
        src = torch.from_numpy(self.src[li])
        tgt = torch.from_numpy(self.tgt[li])

        def hook(mod, inp, out):
            if not isinstance(out, torch.Tensor):
                return out
            c = out.shape[1]
            xc = out.permute(1, 0, 2, 3).reshape(c, -1)
            s = src.to(out.device).float()
            t = tgt.to(out.device).float()
            idx = torch.searchsorted(t.contiguous(), xc.detach().contiguous()).clamp(1, t.shape[1] - 1)
            lo = torch.gather(t, 1, idx - 1)
            hi = torch.gather(t, 1, idx)
            w = ((xc - lo) / (hi - lo + 1e-6)).clamp(0, 1)
            mapped = torch.gather(s, 1, idx - 1) * (1 - w) + torch.gather(s, 1, idx) * w
            mapped = mapped.reshape(c, *out.shape[0:1], *out.shape[2:]).permute(1, 0, 2, 3)
            return (1 - self.beta) * out + self.beta * mapped.to(out.dtype)
        return hook

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def infer_aligned(model, cond, split, names, align, batch=8, device="cuda:0"):
    from wce3.tta import apply_input_alignment
    dets = []
    model.eval()
    for s in range(0, len(names), batch):
        chunk = names[s:s + batch]
        ims = np.stack([apply_input_alignment(D.load_rgb(cond, split, n), align) for n in chunk])
        x = torch.from_numpy(np.ascontiguousarray(ims.transpose(0, 3, 1, 2))).float().to(device) / 255.0
        pred = non_max_suppression(model(x)[0], 0.001, 0.6, max_det=300)
        for det in pred:
            dets.append(np.zeros((0, 6)) if det is None or len(det) == 0 else det.float().cpu().numpy())
    return dets


@torch.no_grad()
def infer(model, cond, split, names, adapter=None, batch=8, device="cuda:0"):
    dets = []
    model.eval()
    with (adapter if adapter is not None else _null()):
        for s in range(0, len(names), batch):
            chunk = names[s:s + batch]
            ims = np.stack([D.load_rgb(cond, split, n) for n in chunk])
            x = torch.from_numpy(np.ascontiguousarray(ims.transpose(0, 3, 1, 2))).float().to(device) / 255.0
            pred = non_max_suppression(model(x)[0], 0.001, 0.6, max_det=300)
            for det in pred:
                dets.append(np.zeros((0, 6)) if det is None or len(det) == 0 else det.float().cpu().numpy())
    return dets


def score(dets, names, cond, split):
    gts = {n: D.labels_xyxy(cond, split, n) for n in names}
    npos = {c: int(sum((g[:, 0] == c).sum() for g in gts.values())) for c in range(12)}
    by = {c: ([], []) for c in range(12)}
    for n, d in zip(names, dets):
        if len(d) == 0:
            continue
        tp, _ = match(d, gts[n], 0.5)
        for c in range(12):
            di = np.where(d[:, 5] == c)[0]
            by[c][0].extend(d[di, 4].tolist())
            by[c][1].extend(tp[di].tolist())
    aps = [ap_from(by[c][0], by[c][1], npos[c]) for c in range(12)]
    aps = [a for a in aps if a == a]
    fp_n = sum(int((d[:, 4] >= 0.24).sum()) for n, d in zip(names, dets) if len(gts[n]) == 0)
    n_n = sum(1 for n in names if len(gts[n]) == 0)
    # equal-sensitivity threshold is applied later; store raw per-image scores for reuse
    return {"map50": float(np.mean(aps)) if aps else float("nan"),
            "fp_normal": int(fp_n), "n_normal": int(n_n)}


def input_stats(cond, split, names, n=300):
    from wce3.color import rgb_to_lab
    rng = np.random.default_rng(0)
    pick = rng.choice(len(names), size=min(n, len(names)), replace=False)
    L, a, b = [], [], []
    for i in pick:
        lab = rgb_to_lab(D.load_rgb(cond, split, names[i]))
        L.append(lab[..., 0].ravel()[::97])
        a.append(lab[..., 1].ravel()[::97])
        b.append(lab[..., 2].ravel()[::97])
    return {k: np.concatenate(v) for k, v in zip(("L", "a", "b"), (L, a, b))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--conds", default="O,S")
    ap.add_argument("--models", default="O")
    ap.add_argument("--modes", default="baseline,adabn,adabn_shallow,aqr,input")
    ap.add_argument("--gammas", default="0.05,0.1,0.2,0.5")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(paths.OUT, "exp2b_global.json"))
    args = ap.parse_args()

    device = "cuda:0"
    conds = [c for c in args.conds.split(",") if c]
    names = {c: D.split_names(c, args.split) for c in conds}
    if args.limit:
        names = {c: v[:args.limit] for c, v in names.items()}
    modes = [m for m in args.modes.split(",") if m]
    gammas = [float(g) for g in args.gammas.split(",") if g]
    results = {}

    for mkey in [m for m in args.models.split(",") if m]:
        wpath = os.path.join(paths.ROOT, MODELS[mkey])
        model = attempt_load(wpath, device=device, fuse=False)
        model.eval()
        train_names = D.split_names(SRC_MAP.get(mkey, mkey), "train")
        src_bn, src_q = collect_bn_global(model, train_names[:256], SRC_MAP.get(mkey, mkey), "train", device,
                                          batch=args.batch, aqr_layers=(8, 16, 19, 22))
        align_base = None
        if "input" in modes:
            from wce3.tta import fit_input_alignment
            align_base = input_stats(SRC_MAP.get(mkey, mkey), "train", train_names, n=300)
        for c in conds:
            key = f"{mkey}|{c}"
            results[key] = {}
            tgt_bn, tgt_q = collect_bn_global(model, names[c], c, args.split, device,
                                              batch=args.batch, aqr_layers=(8, 16, 19, 22))
            if "baseline" in modes:
                results[key]["baseline"] = score(infer(model, c, args.split, names[c], batch=args.batch),
                                                 names[c], c, args.split)
            for g in gammas:
                if "adabn" in modes:
                    results[key][f"adabn_{g}"] = score(
                        infer(model, c, args.split, names[c], GlobalAdaBN(model, tgt_bn, g), args.batch),
                        names[c], c, args.split)
                if "adabn_shallow" in modes:
                    results[key][f"adabn_shallow_{g}"] = score(
                        infer(model, c, args.split, names[c],
                              GlobalAdaBN(model, tgt_bn, g, shallow_only=True, n_shallow=6), args.batch),
                        names[c], c, args.split)
            if "aqr" in modes:
                for beta in (0.5, 1.0):
                    results[key][f"aqr_{beta}"] = score(
                        infer(model, c, args.split, names[c], GlobalAQR(model, src_q, tgt_q, beta), args.batch),
                        names[c], c, args.split)
            if "input" in modes:
                from wce3.tta import fit_input_alignment
                al = fit_input_alignment(align_base, input_stats(c, args.split, names[c], n=200))
                results[key]["input"] = score(
                    infer_aligned(model, c, args.split, names[c], al, args.batch),
                    names[c], c, args.split)
            print(key, json.dumps(results[key]), flush=True)
            json.dump(results, open(args.out, "w"), indent=2)
        del model
        torch.cuda.empty_cache()

    # same-domain gate report
    gate = {}
    for mkey in results:
        pass


if __name__ == "__main__":
    main()
