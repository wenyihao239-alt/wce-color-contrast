"""Markdown (experiment report) -> LaTeX, sections 1-8 only, figures and tables."""
import os
import re

BASE = r"E:\wce\v3_out"
MD = os.path.join(BASE, "EXPERIMENT_REPORT_EN.md")
TEX = os.path.join(BASE, "v3report.tex")

UNI = {
    "±": r"$\pm$", "≤": r"$\leq$", "≥": r"$\geq$", "→": r"$\rightarrow$",
    "×": r"$\times$", "≈": r"$\approx$", "−": r"$-$", "Δ": r"$\Delta$",
    "·": r"$\cdot$", "²": r"$^2$", "…": r"\ldots{}", "–": "--", "—": "---",
    "“": "``", "”": "''", "’": "'", "α": r"$\alpha$", "λ": r"$\lambda$",
    "η": r"$\eta$", "σ": r"$\sigma$", "β": r"$\beta$", "τ": r"$\tau$",
    "μ": r"$\mu$", "‰": r"\textperthousand{}", "§": r"\S{}",
    "÷": r"$\div$", "∈": r"$\in$", "⇒": r"$\Rightarrow$",
}


def esc(s):
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in (("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}")):
        s = s.replace(a, b)
    s = s.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")
    return s


def inline(s):
    parts = re.split(r"(\*\*.+?\*\*|`[^`]+`|\*[^*]+\*)", s)
    out = []
    for p in parts:
        if not p:
            continue
        if p.startswith("**") and p.endswith("**") and len(p) > 4:
            out.append(r"\textbf{" + esc(p[2:-2]) + "}")
        elif p.startswith("`") and p.endswith("`") and len(p) > 2:
            out.append(r"\texttt{" + esc(p[1:-1]) + "}")
        elif p.startswith("*") and p.endswith("*") and len(p) > 2:
            out.append(r"\emph{" + esc(p[1:-1]) + "}")
        else:
            out.append(esc(p))
    t = "".join(out)
    for a, b in UNI.items():
        t = t.replace(a, b)
    return t


def split_row(line):
    cells = line.strip().strip("|").split("|")
    return [c.strip() for c in cells]


def is_sep(line):
    return bool(re.match(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$", line.strip()))


def table_tex(header, sep, rows):
    align = []
    for c in split_row(sep):
        c = c.strip()
        if c.startswith(":") and c.endswith(":"):
            align.append("c")
        elif c.endswith(":"):
            align.append("r")
        else:
            align.append("l")
    ncol = len(header)
    align = (align + ["l"] * ncol)[:ncol]
    spec = "".join(align)
    body = [r"\begin{adjustbox}{max width=\linewidth}",
            r"\begin{tabular}{" + spec + "}", r"\toprule",
            " & ".join(inline(c) for c in header) + r" \\", r"\midrule"]
    for r in rows:
        cells = split_row(r)
        cells = (cells + [""] * ncol)[:ncol]
        body.append(" & ".join(inline(c) for c in cells) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]
    return body


def main():
    lines = open(MD, encoding="utf-8").read().splitlines()
    # cut at section 9
    cut = None
    for i, l in enumerate(lines):
        if re.match(r"^##\s*9\.", l):
            cut = i
            break
    if cut is not None:
        lines = lines[:cut]

    out = []
    title = "Experiments after the Research Plan"
    in_list = None
    i = 0
    while i < len(lines):
        l = lines[i]
        s = l.strip()

        if not s:
            if in_list:
                out.append(r"\end{%s}" % in_list)
                in_list = None
            i += 1
            continue

        if s == "---":
            if in_list:
                out.append(r"\end{%s}" % in_list)
                in_list = None
            out.append(r"\medskip")
            i += 1
            continue

        m = re.match(r"^(#+)\s+(.*)$", s)
        if m:
            if in_list:
                out.append(r"\end{%s}" % in_list)
                in_list = None
            level = len(m.group(1))
            text = m.group(2)
            if level == 1:
                title = text
            else:
                txt = inline(text)
                if level == 2:
                    out.append(r"\section*{" + txt + "}")
                    out.append(r"\addcontentsline{toc}{section}{" + txt + "}")
                elif level == 3:
                    out.append(r"\subsection*{" + txt + "}")
                else:
                    out.append(r"\subsubsection*{" + txt + "}")
            i += 1
            continue

        m = re.match(r"^!\[(.*?)\]\((.*?)\)\s*$", s)
        if m:
            if in_list:
                out.append(r"\end{%s}" % in_list)
                in_list = None
            alt, path = m.group(1), m.group(2).replace("/", os.sep)
            stem = os.path.splitext(os.path.basename(path))[0]
            from PIL import Image
            src = os.path.join(BASE, path)
            jdir = os.path.join(BASE, "figures_jpg")
            os.makedirs(jdir, exist_ok=True)
            jpg = os.path.join(jdir, stem + ".jpg")
            if not os.path.exists(jpg):
                im = Image.open(src).convert("RGB")
                im.save(jpg, "JPEG", quality=90, optimize=True)
            rel = "figures_jpg/" + stem + ".jpg"
            out.append(r"\begin{figure}[H]\centering")
            out.append(r"\includegraphics[width=\linewidth]{" + rel + "}")
            if alt:
                out.append(r"\caption*{" + inline(alt) + "}")
            out.append(r"\end{figure}")
            # drop a following blockquote caption that repeats "Figure N:"
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith("> Figure"):
                i = j
            i += 1
            continue

        if s.startswith("|"):
            if in_list:
                out.append(r"\end{%s}" % in_list)
                in_list = None
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            if len(block) >= 2 and is_sep(block[1]):
                out += table_tex(split_row(block[0]), block[1], block[2:])
            else:
                for b in block:
                    out.append(inline(b))
            out.append(r"\medskip")
            continue

        if s.startswith(">"):
            if in_list:
                out.append(r"\end{%s}" % in_list)
                in_list = None
            quote = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip()[1:].strip())
                i += 1
            out.append(r"\begin{quote}\small " + " ".join(inline(q) for q in quote) + r"\end{quote}")
            continue

        m = re.match(r"^[-*]\s+(.*)$", s)
        if m:
            if in_list != "itemize":
                if in_list:
                    out.append(r"\end{%s}" % in_list)
                out.append(r"\begin{itemize}")
                in_list = "itemize"
            out.append(r"\item " + inline(m.group(1)))
            i += 1
            continue

        m = re.match(r"^\d+\.\s+(.*)$", s)
        if m:
            if in_list != "enumerate":
                if in_list:
                    out.append(r"\end{%s}" % in_list)
                out.append(r"\begin{enumerate}")
                in_list = "enumerate"
            out.append(r"\item " + inline(m.group(1)))
            i += 1
            continue

        if in_list:
            out.append(r"\end{%s}" % in_list)
            in_list = None
        out.append(inline(s))
        out.append(r"\par")
        i += 1

    if in_list:
        out.append(r"\end{%s}" % in_list)

    header = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[a4paper,margin=20mm]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{adjustbox}
\usepackage{float}
\usepackage{caption}
\usepackage{enumitem}
\usepackage{microtype}
\usepackage[hidelinks]{hyperref}
\captionsetup{font=small,labelfont=bf,skip=4pt}
\setlist{nosep,leftmargin=*}
\setlength{\parskip}{2pt}
\setlength{\parindent}{0pt}
\renewcommand{\arraystretch}{1.15}
\title{\vspace{-1.2cm}\textbf{""" + inline(title) + r"""}}
\date{}
\begin{document}
\maketitle
\vspace{-1.0cm}
"""
    footer = "\n\\end{document}\n"
    open(TEX, "w", encoding="utf-8").write(header + "\n".join(out) + footer)
    print("tex written", len(header) + len("\n".join(out)), "chars")


if __name__ == "__main__":
    main()
