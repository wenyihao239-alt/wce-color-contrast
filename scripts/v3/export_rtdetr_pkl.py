import pickle

import torch

d = torch.load(r"E:\wce\rtdetr\rtdetr-l.pt", map_location="cpu", weights_only=False)
m = d.get("model")
sd = m.state_dict() if hasattr(m, "state_dict") else m
out = {k: v.detach().cpu().float().numpy() for k, v in sd.items()}
with open(r"E:\wce\rtdetr\rtdetr_l_sd.pkl", "wb") as f:
    pickle.dump(out, f, protocol=4)
print("pickled", len(out))
