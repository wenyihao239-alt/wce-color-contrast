import base64
import io
import os
import subprocess

from PIL import Image
from pypdf import PdfReader

BASE = r"E:\wce\v3_out"
EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
FIG = os.path.join(BASE, "figures", "fig2_main_results.png")


def run(name, body):
    html = ('<html><head><style>@page{size:A4;margin:15mm}'
            'img{max-width:100%;display:block}</style></head><body>'
            '<h1>Test</h1>' + body + '<p>after</p></body></html>')
    p = os.path.join(BASE, f"t_{name}.html")
    open(p, "w", encoding="utf-8").write(html)
    pdf = os.path.join(BASE, f"t_{name}.pdf")
    if os.path.exists(pdf):
        os.remove(pdf)
    cmd = [EXE, "--headless=new", "--disable-gpu", "--no-sandbox",
           "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
           "file:///" + p.replace("\\", "/")]
    subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if not os.path.exists(pdf):
        print(name, "no pdf")
        return
    r = PdfReader(pdf)
    print(name, "pages", len(r.pages), "imgs", sum(len(pg.images) for pg in r.pages))


# 1x1 png
buf = io.BytesIO()
Image.new("RGB", (8, 8), (200, 30, 30)).save(buf, "PNG")
run("tiny", '<img src="data:image/png;base64,' +
    base64.b64encode(buf.getvalue()).decode() + '">')

# jpeg from the real figure
im = Image.open(FIG).convert("RGB")
im.thumbnail((1300, 1300))
buf = io.BytesIO()
im.save(buf, "JPEG", quality=85)
print("jpeg bytes", buf.tell(), "dims", im.size)
run("jpeg", '<img src="data:image/jpeg;base64,' +
    base64.b64encode(buf.getvalue()).decode() + '">')

# file path reference
run("path", '<img src="figures/fig2_main_results.png">')
