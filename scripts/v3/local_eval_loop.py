"""Local (Win11 / 4060 Ti) evaluation loop.

Polls node_03 for finished wave-1 checkpoints, copies the weight, runs the
strict evaluator on test then val, and finally builds the summary.
Runs unattended overnight with batch=8 and no dataloader workers.
"""
import os
import subprocess
import sys
import time

LOCAL = r"E:\wce"
PY = sys.executable
SCRIPT = os.path.join(LOCAL, "wce_v3", "scripts", "eval_condition.py")
WEIGHTS = os.path.join(LOCAL, "weights")
EVAL = os.path.join(LOCAL, "v3_out", "eval")
REMOTE = "192.168.10.3"
RROOT = "/mnt/data2/wyh/wce"
os.makedirs(WEIGHTS, exist_ok=True)
os.makedirs(EVAL, exist_ok=True)
env = dict(os.environ, WCE_ROOT=LOCAL, PYTHONPATH=os.path.join(LOCAL, "wce_v3"))


def ssh(cmd):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", REMOTE, cmd],
                          capture_output=True, text=True).stdout


def done_runs():
    out = ssh(f"ls {RROOT}/runs/wave1/*/train_done 2>/dev/null")
    names = []
    for line in out.split():
        parts = line.strip("/").split("/")
        if len(parts) >= 2:
            names.append(parts[-2])
    return sorted(set(names))


COND_MAP = {"HSV": "S", "H_v1": "H"}


def cond_of(name):
    c = name.split("_s")[0]
    return COND_MAP.get(c, c)


def evaluate(name, split):
    suffix = "" if split == "test" else f"_{split}"
    json_path = os.path.join(EVAL, f"wave1_{name}{suffix}.json")
    if os.path.exists(json_path):
        return True
    w = os.path.join(WEIGHTS, f"{name}.pt")
    if not os.path.exists(w):
        r = subprocess.run(["scp", "-q", f"{REMOTE}:{RROOT}/runs/wave1/{name}/weights/last.pt", w])
        if r.returncode != 0:
            print("scp failed", name, flush=True)
            return False
    tag = f"wave1_{name}" if split == "test" else f"wave1_{name}_val"
    cmd = [PY, SCRIPT, "--weights", w, "--cond", cond_of(name), "--split", split,
           "--tag", tag, "--batch", "8", "--device", "cuda:0", "--out", json_path]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    tail = (r.stdout or "").strip().splitlines()
    print(f"[{time.strftime('%H:%M:%S')}] {name} {split} rc={r.returncode} {tail[-1:] if tail else ''}",
          flush=True)
    if r.returncode != 0:
        print((r.stderr or "")[-600:], flush=True)
    return os.path.exists(json_path)


def main():
    while True:
        runs = done_runs()
        for n in runs:
            for split in ("test", "val"):
                if not os.path.exists(os.path.join(
                        EVAL, f"wave1_{n}{'' if split == 'test' else '_val'}.json")):
                    evaluate(n, split)
        if len(runs) >= 18 and len(os.listdir(EVAL)) >= 18:
            print("all wave-1 runs evaluated", flush=True)
            break
        time.sleep(120)

    subprocess.run([PY, os.path.join(LOCAL, "wce_v3", "scripts", "summary_table.py")], env=env)
    print("summary written", flush=True)


if __name__ == "__main__":
    main()
