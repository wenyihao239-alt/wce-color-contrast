"""Local 4060 Ti work queue: discover finished runs on both hosts and evaluate them."""
import os
import re
import subprocess
import sys
import time

LOCAL = r"E:\wce"
EVAL = os.path.join(LOCAL, "v3_out", "eval")
ENV = dict(os.environ, WCE_ROOT=LOCAL, PYTHONPATH=os.path.join(LOCAL, "wce_v3"))
PY = sys.executable
ROOT = "/mnt/data2/wyh/wce"

HOSTS = [("192.168.10.3", ROOT), ("192.168.10.65", ROOT)]
PAT = re.compile(r"^(?P<cond>.+)_s(?P<seed>\d+)$")

FAILED = {}


def scan(host, root):
    out = []
    for tree, prefix in (("runs/wave1", "wave1"),):
        cmd = f"ls -d {root}/{tree}/*/train_done 2>/dev/null"
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", host, cmd],
                           capture_output=True, text=True)
        for line in r.stdout.splitlines():
            name = line.strip().split("/")[-2]
            m = PAT.match(name)
            if not m:
                continue
            out.append((prefix, name, m.group("cond"), m.group("seed")))
    return out


def have(tag):
    return os.path.exists(os.path.join(EVAL, tag + ".json")) and \
        os.path.exists(os.path.join(EVAL, tag + "_val.json"))


def fetch(host, name, prefix):
    tree = "runs/wave1" if prefix == "wave1" else "runs/wave1_rtdetr"
    base = f"{ROOT}/{tree}/{name}/weights/last.pt"
    local_w = os.path.join(LOCAL, "weights", f"{prefix}_{name}.pt")
    if os.path.exists(local_w) and os.path.getsize(local_w) > 10_000_000:
        return local_w
    r = subprocess.run(["scp", "-q", f"{host}:{base}", local_w])
    if r.returncode != 0 or os.path.getsize(local_w) < 10_000_000:
        return None
    return local_w


def evaluate(host, prefix, name, cond, seed):
    tag = f"{prefix}_{name}"
    key = tag
    if FAILED.get(key, 0) >= 2:
        return False
    w = fetch(host, name, prefix)
    if w is None:
        FAILED[key] = FAILED.get(key, 0) + 1
        return False
    ok = True
    for split in ("test", "val"):
        suffix = "" if split == "test" else "_val"
        out = os.path.join(EVAL, tag + suffix + ".json")
        if os.path.exists(out):
            continue
        cmd = [PY, os.path.join(LOCAL, "wce_v3", "scripts", "eval_condition.py"),
               "--weights", w, "--cond", cond, "--split", split,
               "--tag", tag + suffix, "--batch", "8", "--device", "cuda:0",
               "--out", out]
        r = subprocess.run(cmd, env=ENV, capture_output=True, text=True)
        print(f"[{time.strftime('%H:%M:%S')}] {tag} {split} rc={r.returncode}", flush=True)
        if r.returncode != 0 or not os.path.exists(out):
            ok = False
            print((r.stdout or "")[-400:], flush=True)
            print((r.stderr or "")[-400:], flush=True)
    if not ok:
        FAILED[key] = FAILED.get(key, 0) + 1
    return ok


def priority(item):
    _host, _prefix, _name, _cond, seed = item
    # newest protocol first: seed 3407, then manifold, then the rest
    return (0 if seed == "3407" else 1 if "CalibManifold" in _name else 2, seed)


while True:
    jobs = []
    for host, root in HOSTS:
        for prefix, name, cond, seed in scan(host, root):
            if not have(f"{prefix}_{name}"):
                jobs.append((host, prefix, name, cond, seed))
    jobs.sort(key=priority)
    did = False
    for host, prefix, name, cond, seed in jobs:
        if evaluate(host, prefix, name, cond, seed):
            did = True
    if not jobs:
        time.sleep(300)
    elif not did:
        time.sleep(120)
