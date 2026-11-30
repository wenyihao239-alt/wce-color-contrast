import numpy as np
import torch

p = r"E:\wce\rtdetr\rtdetr-l.pt"
d = torch.load(p, map_location="cpu", weights_only=False)
m = d.get("model")
sd = m.state_dict() if hasattr(m, "state_dict") else m
out = {}
for k, v in sd.items():
    try:
        out[k] = v.detach().cpu().float().numpy()
    except Exception:
        pass
np.savez(r"E:\wce\rtdetr\rtdetr_l_sd.npz", **out)
print("arrays", len(out))
print("first keys", list(out)[:5])
