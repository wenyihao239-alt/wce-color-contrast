"""Render the English report to PDF: downscale figures, inline as JPEG, print with headless Chrome/Edge."""
import base64
import io
import os
import re
import subprocess

import markdown
from PIL import Image

BASE = r"E:\wce\v3_out"
MD = os.path.join(BASE, "EXPERIMENT_REPORT_EN.md")
HTML = os.path.join(BASE, "EXPERIMENT_REPORT_EN.html")
PDF = os.path.join(BASE, "EXPERIMENT_REPORT_EN.pdf")
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]

body = markdown.markdown(open(MD, encoding="utf-8").read(),
                         extensions=["tables", "sane_lists", "fenced_code"])


def inline(m):
    src = m.group(1)
    if src.startswith(("http", "data:")):
        return m.group(0)
    p = os.path.join(BASE, src.replace("/", os.sep))
    if not os.path.exists(p):
        print("missing", p)
        return m.group(0)
    im = Image.open(p).convert("RGB")
    if im.width > 1300:
        im = im.resize((1300, int(im.height * 1300 / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f'src="data:image/jpeg;base64,{b64}"'


body = re.sub(r'src="([^"]+)"', inline, body)

CSS = """
@page { size: A4; margin: 17mm 15mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10pt; line-height: 1.42; color: #1a1a1a; }
h1 { font-size: 18pt; margin: 0 0 8pt 0; line-height: 1.25; }
h2 { font-size: 13pt; margin: 15pt 0 5pt 0; border-bottom: 1px solid #d5d5d5;
     padding-bottom: 2pt; page-break-after: avoid; }
h3 { font-size: 11pt; margin: 11pt 0 3pt 0; page-break-after: avoid; }
p { margin: 4pt 0; }
table { border-collapse: collapse; width: 100%; margin: 5pt 0 9pt 0; font-size: 8.4pt;
        page-break-inside: avoid; }
th, td { border: 0.5pt solid #bbb; padding: 2pt 3pt; vertical-align: top; }
th { background: #eef2f7; }
tr:nth-child(even) td { background: #fafafa; }
img { max-width: 100%; display: block; margin: 5pt auto 9pt auto; page-break-inside: avoid; }
blockquote { border-left: 3pt solid #c9d6e3; margin: 6pt 0; padding: 3pt 8pt; background: #f7f9fb; }
code { font-family: Consolas, monospace; font-size: 8.6pt; background: #f2f2f2; }
hr { border: none; border-top: 0.6pt solid #ddd; margin: 9pt 0; }
ul, ol { margin: 3pt 0 5pt 18pt; }
li { margin: 1.5pt 0; }
"""

html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Experiments after the Research Plan</title><style>{CSS}</style></head>
<body>{body}</body></html>"""
open(HTML, "w", encoding="utf-8").write(html)
print("html", len(html))

if os.path.exists(PDF):
    os.remove(PDF)

ok = False
for exe in BROWSERS:
    if not os.path.exists(exe):
        continue
    cmd = [exe, "--headless=new", "--disable-gpu", "--no-sandbox",
           "--no-first-run", "--disable-extensions",
           "--allow-file-access-from-files", "--virtual-time-budget=5000",
           "--no-pdf-header-footer", "--print-to-pdf-no-header",
           f"--print-to-pdf={PDF}", "file:///" + HTML.replace("\\", "/")]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    except subprocess.TimeoutExpired:
        print("timeout with", os.path.basename(exe))
        continue
    if os.path.exists(PDF) and os.path.getsize(PDF) > 50000:
        print("ok", os.path.basename(exe), os.path.getsize(PDF))
        ok = True
        break

if ok:
    d = open(PDF, "rb").read()
    print("images", d.count(b"/Subtype /Image"),
          "pages", d.count(b"/Type /Page") - d.count(b"/Type /Pages"))
