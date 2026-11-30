"""One-shot local evaluation tick (run by Windows Task Scheduler)."""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import local_eval_loop as L


def ensure_images(cond):
    local_dir = os.path.join(L.LOCAL, "data", "v2", cond, "images", "test")
    if os.path.isdir(local_dir) and len(os.listdir(local_dir)) >= 100:
        return True
    remote = f"{L.RROOT}/data/v2/{cond}/images/test"
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", L.REMOTE, f"test -d {remote}"])
    if r.returncode != 0:
        return False
    tar = os.path.join(os.environ.get("TEMP", r"C:\Windows\Temp"), f"{cond}_test.tar")
    subprocess.run(["ssh", "-o", "BatchMode=yes", L.REMOTE,
                    f"cd {L.RROOT}/data/v2 && tar cf /tmp/{cond}_test.tar {cond}/images/test"])
    r = subprocess.run(["scp", "-q", f"{L.REMOTE}:/tmp/{cond}_test.tar", tar])
    if r.returncode != 0:
        return False
    os.makedirs(os.path.join(L.LOCAL, "data", "v2", cond, "images"), exist_ok=True)
    subprocess.run(["tar", "-xf", tar, "-C", os.path.join(L.LOCAL, "data", "v2")])
    return True


def main():
    for cond in ("H_v2_active", "H_v2_active-nomask"):
        ensure_images(cond)
    runs = L.done_runs()
    if not runs:
        print("no finished runs")
        return
    for n in runs:
        for split in ("test", "val"):
            suffix = "" if split == "test" else "_val"
            if not os.path.exists(os.path.join(L.EVAL, f"wave1_{n}{suffix}.json")):
                L.evaluate(n, split)
    print("tick done", len(runs))


if __name__ == "__main__":
    main()
