"""Markdown (experiment report) -> LaTeX with numbered, centred floats."""
import os
import re

BASE = r"E:\wce\v3_out"
MD = os.path.join(BASE, "EXPERIMENT_REPORT_EN.md")
TEX = os.path.join(BASE, "v3report.tex")
JPG = os.path.join(BASE, "figures_jpg")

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
    return [c.strip() for c in line.strip().strip("|").split("|")]


def is_sep(line):
    return bool(re.match(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$", line.strip()))


def make_jpg(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    os.makedirs(JPG, exist_ok=True)
    out = os.path.join(JPG, stem + ".jpg")
    if not os.path.exists(out):
        from PIL import Image
        Image.open(os.path.join(BASE, path)).convert("RGB").save(out, "JPEG", quality=92, optimize=True)
    return "figures_jpg/" + stem + ".jpg"


def take_textbf(s):
    pre = r"\textbf{"
    if not s.startswith(pre):
        return None
    i = len(pre)
    depth = 1
    while i < len(s):
        ch = s[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[len(pre):i]
        i += 1
    return None


def main():
    lines = open(MD, encoding="utf-8").read().splitlines()
    for i, l in enumerate(lines):
        if re.match(r"^##\s*9\.", l):
            lines = lines[:i]
            break

    out = []
    title = "Experiments after the Research Plan"
    in_list = None
    fig_no = 0
    tab_no = 0
    last_para = None
    cur = [None, None]
    seen_caps = {}
    pending = {"cap": None, "para": None}
    i = 0

    def close_list():
        nonlocal in_list
        if in_list:
            out.append(r"\end{%s}" % in_list)
            in_list = None

    while i < len(lines):
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        if s == "---":
            close_list()
            out.append(r"\bigskip\hrule\medskip")
            i += 1
            continue

        m = re.match(r"^(#+)\s+(.*)$", s)
        if m:
            close_list()
            level = len(m.group(1))
            text = m.group(2)
            text = re.sub(r"^\d+(\.\d+)*\.?\s+", "", text)
            txt = inline(text)
            if level == 1:
                title = text
            elif level == 2:
                out.append(r"\section{" + txt + "}")
                cur[0] = text
                cur[1] = None
            elif level == 3:
                out.append(r"\subsection{" + txt + "}")
                cur[1] = text
            else:
                out.append(r"\subsubsection{" + txt + "}")
            last_para = None
            pending = {"cap": None, "para": None}
            i += 1
            continue

        m = re.match(r"^!\[(.*?)\]\((.*?)\)\s*$", s)
        if m:
            close_list()
            alt, path = m.group(1), m.group(2)
            rel = make_jpg(path)
            cap = alt
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith("> Figure"):
                cap = re.sub(r"^>\s*Figure\s*\d+\s*:\s*", "", lines[j].strip())
                i = j
            fig_no += 1
            out.append(r"\begin{figure}[H]")
            out.append(r"\centering")
            out.append(r"\includegraphics[width=0.96\linewidth]{" + rel + "}")
            out.append(r"\caption{" + inline(cap) + r"}")
            out.append(r"\label{fig:" + str(fig_no) + "}")
            out.append(r"\end{figure}")
            last_para = None
            i += 1
            continue

        if s.startswith("|"):
            close_list()
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            if len(block) < 2 or not is_sep(block[1]):
                for b in block:
                    out.append(inline(b))
                continue
            header = split_row(block[0])
            rows = block[2:]
            ncol = len(header)
            align = []
            for c in split_row(block[1]):
                c = c.strip()
                if c.startswith(":") and c.endswith(":"):
                    align.append("c")
                elif c.endswith(":"):
                    align.append("r")
                else:
                    align.append("l")
            align = (align + ["l"] * ncol)[:ncol]
            spec = "".join(align)
            cap = None
            if pending["cap"]:
                cap = pending["cap"]
                if pending["para"] is not None and len(out) >= 2 \
                        and out[-1] == r"\par" and out[-2] is pending["para"]:
                    out.pop()
                    out.pop()
                last_para = None
            pending = {"cap": None, "para": None}
            if not cap:
                base = cur[1] or cur[0] or "Results"
                n = seen_caps.get(base, 0) + 1
                seen_caps[base] = n
                cap = base if n == 1 else f"{base} ({n})"
                cap = inline(cap)
            tab_no += 1
            out.append(r"\begin{table}[H]")
            out.append(r"\centering")
            out.append(r"\scriptsize" if ncol >= 7 else (r"\footnotesize" if ncol >= 5 else r"\small"))
            if cap:
                out.append(r"\caption{" + cap + r"}")
            out.append(r"\begin{adjustbox}{max width=\linewidth}")
            out.append(r"\begin{tabular}{" + spec + "}")
            out.append(r"\toprule")
            out.append(" & ".join(r"\textbf{" + inline(c) + "}" for c in header) + r" \\")
            out.append(r"\midrule")
            for r in rows:
                cells = split_row(r)
                cells = (cells + [""] * ncol)[:ncol]
                out.append(" & ".join(inline(c) for c in cells) + r" \\")
            out.append(r"\bottomrule")
            out.append(r"\end{tabular}")
            out.append(r"\end{adjustbox}")
            out.append(r"\end{table}")
            last_para = None
            continue

        if s.startswith(">"):
            close_list()
            quote = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip()[1:].strip())
                i += 1
            out.append(r"\begin{quote}\small " + " ".join(inline(q) for q in quote) + r"\end{quote}")
            last_para = None
            continue

        m = re.match(r"^[-*]\s+(.*)$", s)
        if m:
            if in_list != "itemize":
                close_list()
                out.append(r"\begin{itemize}")
                in_list = "itemize"
            out.append(r"\item " + inline(m.group(1)))
            last_para = None
            i += 1
            continue

        m = re.match(r"^\d+\.\s+(.*)$", s)
        if m:
            if in_list != "enumerate":
                close_list()
                out.append(r"\begin{enumerate}")
                in_list = "enumerate"
            out.append(r"\item " + inline(m.group(1)))
            last_para = None
            i += 1
            continue

        close_list()
        para = inline(s)
        out.append(para)
        out.append(r"\par")
        last_para = para
        tb = take_textbf(para)
        pending = {"cap": tb.rstrip(": ") if tb else None, "para": para if tb else None}
        i += 1

    close_list()

    header = r"""\documentclass[10.5pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[a4paper,top=20mm,bottom=22mm,left=20mm,right=20mm]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{adjustbox}
\usepackage{float}
\usepackage{caption}
\usepackage{enumitem}
\usepackage{microtype}
\usepackage{titlesec}
\usepackage{fancyhdr}
\usepackage[hidelinks]{hyperref}
\captionsetup{font=small,labelfont=bf,labelsep=colon,justification=centering,skip=5pt}
\captionsetup[table]{position=top,skip=4pt}
\titleformat{\section}{\large\bfseries}{\thesection}{0.6em}{}
\titleformat{\subsection}{\normalsize\bfseries}{\thesubsection}{0.5em}{}
\titlespacing*{\section}{0pt}{11pt}{4pt}
\titlespacing*{\subsection}{0pt}{9pt}{3pt}
\setlist{nosep,leftmargin=1.4em}
\setlength{\parskip}{3pt}
\setlength{\parindent}{0pt}
\renewcommand{\arraystretch}{1.18}
\setlength{\tabcolsep}{4pt}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\footnotesize Experiments after the Research Plan}
\fancyhead[R]{\footnotesize\thepage}
\renewcommand{\headrulewidth}{0.3pt}
\title{\vspace{-1.2cm}\textbf{""" + inline(title.split(":", 1)[0]) + r"""}\\[5pt]
\large """ + inline(title.split(":", 1)[1].strip() if ":" in title else "") + r"""}
\author{}
\date{}
\begin{document}
\maketitle
\thispagestyle{plain}
\vspace{-0.5cm}
"""
    footer = "\n\\end{document}\n"
    open(TEX, "w", encoding="utf-8").write(header + "\n".join(out) + footer)
    print("tex", len(header) + len("\n".join(out)), "figs", fig_no, "tables", tab_no)


if __name__ == "__main__":
    main()
