"""Live experiment dashboard on http://localhost:8080 (auto-refresh 20 s)."""
import glob
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

LOCAL = r"E:\wce"
EVAL = os.path.join(LOCAL, "v3_out", "eval")
CACHE = {"html": "<h1>loading…</h1>", "t": 0}


def sh(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
        return r.stdout.strip()
    except Exception as e:
        return f"ERR {e}"


def gpu(host=None):
    cmd = ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu,power.draw",
           "--format=csv,noheader"]
    if host:
        return sh(["ssh", "-o", "BatchMode=yes", host] + cmd)
    return sh(cmd)


def runs(host, root):
    cmd = (f"for d in {root}/runs/wave1/*/; do n=$(basename $d); "
           f"e=0; [ -f $d/results.csv ] && e=$(wc -l < $d/results.csv); "
           f"m=''; [ -f $d/train_done ] && m='DONE'; echo \"$n $e $m\"; done; "
           f"echo ---RT---; for d in {root}/runs/wave1_rtdetr/*/; do n=$(basename $d); "
           f"e=0; [ -f $d/results.csv ] && e=$(wc -l < $d/results.csv); "
           f"m=''; [ -f $d/train_done ] && m='DONE'; echo \"$n $e $m\"; done")
    if host:
        return sh(["ssh", "-o", "BatchMode=yes", host, cmd])
    return sh(["bash", "-lc", cmd])


def evals():
    rows = []
    for p in glob.glob(os.path.join(EVAL, "*.json")):
        name = os.path.basename(p)[:-5]
        if name.endswith("_val"):
            continue
        try:
            o = json.load(open(p))["overall"]
        except Exception:
            continue
        rows.append((name, o["map50"], o["fp_normal"], o["n_normal"]))
    rows.sort(key=lambda r: -r[1])
    return rows


def build():
    parts = []
    parts.append("<html><head><meta http-equiv='refresh' content='20'>"
                 "<style>body{font-family:Menlo,Consolas,monospace;background:#111;color:#ddd;padding:18px}"
                 "table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #333;padding:4px 8px}"
                 "h2{color:#6cf;margin-top:22px}pre{background:#1b1b1b;padding:10px;border:1px solid #333}</style></head><body>")
    parts.append(f"<h1>WCE live dashboard</h1><p>updated {time.strftime('%F %T')} (auto refresh 20 s)</p>")

    for title, host in [("node_03", None), ("node_65", "192.168.10.65")]:
        parts.append(f"<h2>{title} GPUs</h2><pre>{gpu(host)}</pre>")

    parts.append("<h2>local 4060 Ti</h2><pre>" + gpu(None).splitlines()[0] + "</pre>")

    for title, host, root in [("node_03 runs", None, "/mnt/data2/wyh/wce"),
                              ("node_65 runs", "192.168.10.65", "/mnt/data2/wyh/wce")]:
        txt = runs(host, root)
        parts.append(f"<h2>{title}</h2><pre>{txt}</pre>")

    parts.append("<h2>evaluated checkpoints (test, local)</h2><table><tr><th>run</th><th>AP50</th><th>FP norm</th></tr>")
    for n, ap, fp, nn in evals()[:40]:
        parts.append(f"<tr><td>{n}</td><td>{ap:.4f}</td><td>{fp}/{nn}</td></tr>")
    parts.append("</table>")
    parts.append("</body></html>")
    return "\n".join(parts)


def loop():
    while True:
        try:
            CACHE["html"] = build()
            CACHE["t"] = time.time()
        except Exception as e:
            CACHE["html"] = f"<h1>error</h1><pre>{e}</pre>"
        time.sleep(20)


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body = CACHE["html"].encode("utf-8", "replace")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    threading.Thread(target=loop, daemon=True).start()
    print("dashboard on http://localhost:8080", flush=True)
    HTTPServer(("0.0.0.0", 8080), H).serve_forever()
