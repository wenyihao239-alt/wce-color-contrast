"""Unified retraining-free TTA comparison for the paper table.

Computes, under one protocol and on the same test split:
baseline, TTN (batch BN mixture, shuffled stream), shallow AdaBN (global,
gamma=0.2), global AQR (beta=1.0) and input-side 1D Lab alignment.

Existing corrected Exp2B results are reused where available; TTN and the H_v1
model pairs are computed here.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import exp2b_global as E
from wce3 import data as D, paths
from wce3.tta import TTN, fit_input_alignment

from models.experimental import attempt_load


def exp2b_lookup():
    out = {}
    for fn in sorted(os.listdir(paths.OUT)):
        if not fn.startswith("exp2b_") or not fn.endswith(".json") or "val" in fn:
            continue
        try:
            d = json.load(open(os.path.join(paths.OUT, fn), encoding="utf-8"))
        except Exception:
            continue
        for k, v in d.items():
            if "|" not in k:
                continue
            out.setdefault(k, {}).update(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="O:O,S:S,H:H,O:S,S:O,S:X,H:O,H:E")
    ap.add_argument("--weights", default="")
    ap.add_argument("--out", default=os.path.join(paths.OUT, "paper_tta.json"))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--gamma", type=float, default=0.2)
    ap.add_argument("--ttn-gamma", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    existing = exp2b_lookup()
    pairs = [tuple(p.split(":")) for p in args.pairs.split(",")]

    weights_map = {
        "O": os.path.join(paths.ROOT, "runs", "v2", "O_s42", "weights", "last.pt"),
        "S": os.path.join(paths.ROOT, "runs", "v2", "S_s42", "weights", "last.pt"),
        "H": os.path.join(paths.ROOT, "runs", "wave1", "H_s42", "weights", "last.pt"),
    }
    # local fallbacks
    for k in list(weights_map):
        if not os.path.exists(weights_map[k]):
            for cand in (os.path.join(paths.ROOT, "weights", f"{k}_s42.pt"),
                         os.path.join(paths.ROOT, "weights", f"wave1_{k}_s42.pt"),
                         os.path.join(paths.ROOT, "weights", f"{k}_s42_last.pt")):
                if os.path.exists(cand):
                    weights_map[k] = cand
                    break
    if args.weights:
        for item in args.weights.split(","):
            k, v = item.split("=", 1)
            weights_map[k] = v

    results = {}
    cache = {}
    for model_key, cond in pairs:
        w = weights_map.get(model_key)
        if not w or not os.path.exists(w):
            print("missing weight", model_key, w, flush=True)
            continue
        if model_key not in cache:
            m = attempt_load(w, device=device, fuse=False)
            m.eval()
            src_cond = model_key
            src_names = D.split_names(src_cond, "train")
            base_stats = E.input_stats(src_cond, "train", src_names, n=300)
            _, src_q = E.collect_bn_global(m, src_names[:256], src_cond, "train",
                                           device, batch=args.batch,
                                           aqr_layers=(8, 16, 19, 22))
            cache[model_key] = {"model": m, "src": src_cond, "src_q": src_q,
                                "align_base": base_stats}
        C = cache[model_key]
        m = C["model"]
        names = D.split_names(cond, "test")
        if args.limit:
            names = names[:args.limit]
        key = f"{model_key}|{cond}"
        row = {}
        ex = existing.get(key, {})

        # zero adaptation
        if "baseline" in ex:
            row["zero"] = ex["baseline"]
        else:
            row["zero"] = E.score(E.infer(m, cond, "test", names, batch=args.batch),
                                  names, cond, "test")
        # shallow AdaBN 0.2
        if "adabn_shallow_0.2" in ex:
            row["adabn_shallow"] = ex["adabn_shallow_0.2"]
        else:
            tgt_bn, _ = E.collect_bn_global(m, names, cond, "test", device,
                                            batch=args.batch)
            row["adabn_shallow"] = E.score(
                E.infer(m, cond, "test", names,
                        E.GlobalAdaBN(m, tgt_bn, args.gamma, shallow_only=True, n_shallow=6),
                        args.batch), names, cond, "test")
        # AQR 1.0
        if "aqr_1.0" in ex:
            row["aqr"] = ex["aqr_1.0"]
        else:
            tgt_bn, tgt_q = E.collect_bn_global(m, names, cond, "test", device,
                                                batch=args.batch,
                                                aqr_layers=(8, 16, 19, 22))
            row["aqr"] = E.score(
                E.infer(m, cond, "test", names,
                        E.GlobalAQR(m, C["src_q"], tgt_q, 1.0), args.batch),
                names, cond, "test")
        # input alignment
        if "input" in ex:
            row["input"] = ex["input"]
        else:
            from wce3.tta import fit_input_alignment
            al = fit_input_alignment(C["align_base"], E.input_stats(cond, "test", names, n=200))
            row["input"] = E.score(E.infer_aligned(m, cond, "test", names, al, args.batch),
                                   names, cond, "test")
        # TTN: batch BN mixture on a deterministically shuffled stream
        rng = np.random.default_rng(0)
        order = rng.permutation(len(names))
        names_sh = [names[i] for i in order]
        with TTN(m, args.ttn_gamma):
            dets = E.infer(m, cond, "test", names_sh, batch=args.batch)
        row["ttn"] = E.score(dets, names_sh, cond, "test")

        results[key] = row
        print(key, json.dumps({k: round(v["map50"], 4) for k, v in row.items()}), flush=True)
        json.dump(results, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
