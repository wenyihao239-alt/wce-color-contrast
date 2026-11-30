"""Markdown -> styled HTML (file-referenced images) for Word/Pdf conversion."""
import os
import re

import markdown

BASE = r"E:\wce\v3_out"
MD = os.path.join(BASE, "EXPERIMENT_REPORT_EN.md")
HTML = os.path.join(BASE, "EXPERIMENT_REPORT_EN.html")

body = markdown.markdown(open(MD, encoding="utf-8").read(),
                         extensions=["tables", "sane_lists", "fenced_code"])

# Word-friendly tables
body = body.replace("<table>", '<table border="1" cellspacing="0" cellpadding="3" '
                               'style="border-collapse:collapse;font-size:9pt;">')
# Scale figures to page width (Word honours the width attribute)
body = re.sub(r'<img([^>]*?)src="([^"]+)"([^>]*?)>',
              lambda m: f'<img{m.group(1)}src="{m.group(2)}"{m.group(3)} width="620">',
              body)

CSS = """
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10pt; line-height: 1.35; }
h1 { font-size: 18pt; }
h2 { font-size: 13.5pt; border-bottom: 1px solid #cccccc; }
h3 { font-size: 11.5pt; }
p { margin: 4pt 0; }
table { border-collapse: collapse; width: 100%; }
th { background-color: #eef2f7; }
th, td { border: 1px solid #bbbbbb; padding: 2pt 3pt; }
blockquote { border-left: 3px solid #c9d6e3; padding-left: 6pt; color: #333333; }
code { font-family: Consolas, monospace; }
"""

html = f"""<html><head><meta charset="utf-8">
<style>{CSS}</style></head><body>{body}</body></html>"""
open(HTML, "w", encoding="utf-8").write(html)
print("html", len(html))
