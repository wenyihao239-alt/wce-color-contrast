"""Launch multi-seed eval for finished dynamic-Manifold runs on idle GPUs."""
import os
import subprocess
import time

ROOT = "/mnt/data2/wyh/wce"
PY = "/mnt/data2/wyh/wce/venv/bin/python"
SEEDS = [42, 1024, 2025, 3407]
CONDS = ["O", "S", "L", "X", "H", "E"]
LOG = os.path.join(ROOT, "v3_out/dyn_watch.log")
MARK = os.path.join(ROOT, "v3_out/ops_markers")


def log(msg):
    with open(LOG, "a") as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")


def gpu_free():
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used",
                        "--format=csv,noheader"], capture_output=True, text=True)
    gpus = []
    for line in q.stdout.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 3:
            gpus.append((int(p[0]), p[1], int(p[2].split()[0])))
    qa = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid",
                         "--format=csv,noheader"], capture_output=True, text=True)
    busy = {x.strip() for x in qa.stdout.splitlines() if x.strip()}
    for idx, uuid, mem in gpus:
        if mem < 600 and uuid not in busy:
            return idx
    return None


def launch_eval(g, seed):
    out = open(os.path.join(ROOT, f"v3_out/logs/dyn_eval_s{seed}.log"), "w")
    env = dict(os.environ, WCE_ROOT=ROOT, PYTHONPATH=os.path.join(ROOT, "v3"),
               CUDA_VISIBLE_DEVICES=str(g))
    subprocess.Popen(
        ["bash", os.path.join(ROOT, "v3/scripts/ms_cross.sh"), str(g),
         f"ManifoldDyn:{seed}"],
        cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
        start_new_session=True, env=env)


def launch_val(g):
    out = open(os.path.join(ROOT, "v3_out/logs/dyn_eval_s42_val.log"), "w")
    env = dict(os.environ, WCE_ROOT=ROOT, PYTHONPATH=os.path.join(ROOT, "v3"),
               CUDA_VISIBLE_DEVICES=str(g))
    subprocess.Popen(
        [PY, "v3/scripts/eval_condition.py",
         "--weights", os.path.join(ROOT, "runs/wave1/ManifoldDyn_s42/weights/last.pt"),
         "--cond", "S", "--split", "val", "--tag", "ms_ManifoldDyn_s42_S_val",
         "--batch", "8", "--device", "cuda:0",
         "--out", os.path.join(ROOT, "v3_out/eval/ms_ManifoldDyn_s42_S_val.json")],
        cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
        start_new_session=True, env=env)


def main():
    for seed in SEEDS:
        done = os.path.exists(os.path.join(
            ROOT, f"runs/wave1/ManifoldDyn_s{seed}/train_done"))
        if not done:
            continue
        need = [c for c in CONDS
                if not os.path.exists(os.path.join(
                    ROOT, f"v3_out/eval/ms_ManifoldDyn_s{seed}_{c}.json"))]
        if not need:
            continue
        marker = os.path.join(MARK, f"dyn_eval_{seed}")
        if os.path.exists(marker):
            continue
        g = gpu_free()
        if g is None:
            log(f"eval s{seed}: {len(need)} cells pending, no free GPU")
            return
        os.makedirs(MARK, exist_ok=True)
        open(marker, "w").write(time.strftime("%F %T"))
        launch_eval(g, seed)
        log(f"eval s{seed} launched on GPU{g} ({len(need)} cells)")
        return

    # validation pass for the seed-42 in-domain IUT threshold
    val_json = os.path.join(ROOT, "v3_out/eval/ms_ManifoldDyn_s42_S_val.json")
    marker = os.path.join(MARK, "dyn_eval_s42_val")
    if (os.path.exists(os.path.join(ROOT, "runs/wave1/ManifoldDyn_s42/train_done"))
            and not os.path.exists(val_json) and not os.path.exists(marker)):
        g = gpu_free()
        if g is not None:
            os.makedirs(MARK, exist_ok=True)
            open(marker, "w").write(time.strftime("%F %T"))
            launch_val(g)
            log(f"val s42 launched on GPU{g}")
            return
    log("eval watcher: nothing pending")


if __name__ == "__main__":
    main()
