"""Render the final Markdown report as a submission-ready PDF with pdflatex."""

from pathlib import Path
import shutil
import subprocess
import tempfile

from markdown_it import MarkdownIt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Final Report.md"


def escape(value: str) -> str:
    value = value.replace("−", "-").replace("–", "-").replace("’", "'")
    value = value.replace("×", "x").replace("→", "->")
    value = value.replace("\\", r"\textbackslash{}")
    for old, new in {
        "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
        "_": r"\_", "{": r"\{", "}": r"\}",
    }.items():
        value = value.replace(old, new)
    return value


def inline(tokens) -> str:
    parts = []
    for token in tokens:
        kind = token.type
        if kind == "text":
            parts.append(escape(token.content))
        elif kind == "code_inline":
            parts.append(r"\texttt{" + escape(token.content) + "}")
        elif kind == "strong_open":
            parts.append(r"\textbf{")
        elif kind == "em_open":
            parts.append(r"\emph{")
        elif kind in ("strong_close", "em_close"):
            parts.append("}")
        elif kind == "link_open":
            url = token.attrGet("href") or ""
            # Relative repo paths are useful as visible evidence names in a printout.
            parts.append(r"\href{\detokenize{" + url + "}}{")
        elif kind == "link_close":
            parts.append("}")
        elif kind in ("softbreak", "hardbreak"):
            parts.append(r"\\ " if kind == "hardbreak" else " ")
        else:
            raise ValueError(f"Unhandled inline token: {kind}")
    return "".join(parts)


def build() -> None:
    tokens = MarkdownIt("commonmark").enable("table").parse(SOURCE.read_text())
    body = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.type == "heading_open":
            content = inline(tokens[i + 1].children)
            if token.tag == "h1":
                body.append(r"\begin{center}{\LARGE\bfseries " + content + r"}\end{center}")
            else:
                if content == "6. Future work":
                    body.append(r"\clearpage")
                command = {"h2": "section*", "h3": "subsection*"}[token.tag]
                body.append("\\" + command + "{" + content + "}")
            i += 3
        elif token.type == "paragraph_open":
            body.append(inline(tokens[i + 1].children) + "\n")
            i += 3
        elif token.type == "table_open":
            rows = []
            i += 1
            while tokens[i].type != "table_close":
                if tokens[i].type == "tr_open":
                    row = []
                    i += 1
                    while tokens[i].type != "tr_close":
                        if tokens[i].type in ("th_open", "td_open"):
                            row.append(inline(tokens[i + 1].children))
                            i += 3
                        else:
                            i += 1
                    rows.append(row)
                i += 1
            width = len(rows[0])
            if width == 6:
                rows[0] = ["Condition", "n", "Field F1", "95\\% CI", "Schema", "Latency"]
                columns = r"p{0.26\linewidth}p{0.04\linewidth}p{0.10\linewidth}p{0.18\linewidth}p{0.12\linewidth}p{0.12\linewidth}"
                size = r"\footnotesize"
            else:
                columns = r"p{0.28\linewidth}p{0.63\linewidth}"
                size = r"\small"
            body += [r"\begin{center}", size, r"\begin{tabular}{" + columns + "}", r"\hline"]
            for index, row in enumerate(rows):
                line = " & ".join(row) + r" \\"
                body.append(" & ".join(r"\textbf{" + cell + "}" for cell in row) + r" \\" if index == 0 else line)
                body.append(r"\hline")
            body += [r"\hline", r"\end{tabular}", r"\end{center}"]
            i += 1
        else:
            raise ValueError(f"Unhandled block token: {token.type}")

    latex = r"""\documentclass[10pt,letterpaper]{article}
\usepackage[margin=0.82in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{xcolor}
\usepackage{hyperref}
\hypersetup{colorlinks=true,linkcolor=blue!45!black,urlcolor=blue!45!black}
\usepackage{microtype}
\usepackage{parskip}
\usepackage{fancyhdr}
\pagestyle{fancy}
\fancyhf{}
\fancyfoot[L]{Aashish Panthi | Insurance Claims Extraction}
\fancyfoot[R]{\thepage}
\renewcommand{\headrulewidth}{0pt}
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.25}
\setlength{\parskip}{5pt}
\begin{document}
""" + "\n".join(body) + "\n" + r"\end{document}" + "\n"
    with tempfile.TemporaryDirectory(prefix="claims-final-report-") as directory:
        tex = Path(directory) / "Final Report.tex"
        tex.write_text(latex)
        for _ in range(2):
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
                cwd=directory, check=True, stdout=subprocess.DEVNULL,
            )
        shutil.copy2(tex.with_suffix(".pdf"), ROOT / "Final Report.pdf")
    print(ROOT / "Final Report.pdf")


if __name__ == "__main__":
    build()
