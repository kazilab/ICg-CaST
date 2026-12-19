#!/usr/bin/env python
"""Build the user handbook (HTML and PDF) from its single Markdown source.

The source is ``src/icg_cast/data/handbook/handbook.md``. It is also shown on
the documentation site (``docs/handbook.md`` includes it) and in the
Streamlit app's Handbook tab. This script writes two files next to the
source, so they ship as package data:

- ``ICg-CaST_handbook.html``: self-contained, with images and styles embedded;
- ``ICg-CaST_handbook.pdf``: built through LaTeX.

    python scripts/build_handbook.py --pandoc pandoc --pdf-engine tectonic
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from icg_cast._branding import VERSION
from icg_cast.benchmark.identity import BENCHMARK_VERSION

HANDBOOK = Path(__file__).resolve().parents[1] / "src" / "icg_cast" / "data" / "handbook"
TITLE = "ICg-CaST user handbook"
CSS = """
:root { --ink:#1b1b1b; --muted:#5f5e58; --rule:#e2e1dc; --accent:#1f5f99; --code:#f4f3ef; --bg:#ffffff; }
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) { --ink:#e8e6e1; --muted:#a8a69f; --rule:#3a3936; --accent:#7fb2e5; --code:#26251f; --bg:#161614; }
}
html { background: var(--bg); }
body { margin: 0 auto; max-width: 48rem; padding: 2.5rem 1rem 4rem; color: var(--ink); background: var(--bg);
       font: 16px/1.6 -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }
header#title-block-header { border-bottom: 1px solid var(--rule); margin-bottom: 1.5rem; }
h1.title { font-size: 2rem; margin: 0 0 .25rem; border-bottom: 0; padding-bottom: 0; }
p.subtitle, p.date { color: var(--muted); margin: .1rem 0; }
h1, h2, h3 { line-height: 1.25; }
h1 { font-size: 1.5rem; margin-top: 2.5rem; border-bottom: 1px solid var(--rule); padding-bottom: .3rem; }
h2 { font-size: 1.2rem; margin-top: 1.8rem; }
a { color: var(--accent); }
nav#TOC { border: 1px solid var(--rule); border-radius: 8px; padding: .75rem 1.25rem; margin: 1.5rem 0; }
nav#TOC > ul { padding-left: 1rem; } nav#TOC ul ul { padding-left: 1.2rem; }
code { font: .9em ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background: var(--code);
       padding: .1em .3em; border-radius: 4px; }
pre { background: var(--code); padding: .9rem 1rem; border-radius: 8px; overflow-x: auto; line-height: 1.45; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: .92rem; }
th, td { text-align: left; vertical-align: top; padding: .4rem .6rem; border-bottom: 1px solid var(--rule); }
thead th { border-bottom: 2px solid var(--ink); }
figure { margin: 1.5rem 0; } figure img { max-width: 100%; height: auto; background: #fff; border-radius: 6px; }
figcaption { color: var(--muted); font-size: .9rem; margin-top: .4rem; }
html { scroll-padding-top: 1.5rem; }
body { overflow-wrap: anywhere; }
header#title-block-header { border-top: 5px solid var(--accent); padding: 1.3rem 0 1rem; }
h1, h2, strong, thead th { color: var(--accent); }
pre code { color: var(--ink); }
@media (max-width: 40rem) { table { table-layout: fixed; } }
nav#TOC a { text-decoration: none; }
nav#TOC a:hover, nav#TOC a:focus-visible { text-decoration: underline; }
@media print {
  body { max-width: none; } nav#TOC { break-after: page; }
  h1, h2, h3 { break-after: avoid; } tr, pre, figure { break-inside: avoid; }
}
"""


PDF_HEADER = r"""
\definecolor{navy}{HTML}{12344D}
\definecolor{teal}{HTML}{006D69}
\definecolor{slate}{HTML}{486582}
\definecolor{hairline}{HTML}{BFD4DE}
\makeatletter
\def\ps@guide{%
  \def\@oddhead{\small\color{slate}\textbf{ICg-CaST}\hfill User handbook}%
  \def\@oddfoot{\small\color{slate}Synthetic methods research\hfill\thepage}%
  \let\@evenhead\@oddhead\let\@evenfoot\@oddfoot}
\renewcommand{\maketitle}{%
  \thispagestyle{empty}
  {\color{teal}\rule{\linewidth}{2pt}}\par
  \vspace{8mm}
  {\color{navy}\Huge\bfseries ICg-CaST\par}
  \vspace{3mm}
  {\Large\color{teal}User handbook\par}
  \vspace{3mm}
  {\color{slate}Synthetic cohorts, baseline models and ICg-Bench\par}
  {\small\color{slate}\@date\par}
  \vspace{7mm}
  {\color{hairline}\rule{\linewidth}{.6pt}}\par
}
\renewcommand{\section}{\@startsection{section}{1}{0pt}{-2ex}{1ex}{\Large\bfseries\color{navy}}}
\renewcommand{\subsection}{\@startsection{subsection}{2}{0pt}{-2ex}{1ex}{\large\bfseries\color{teal}}}
\makeatother
\AtBeginDocument{\pagestyle{guide}\raggedright\linespread{1.07}\selectfont
  \setlength{\parskip}{8pt}\renewcommand{\arraystretch}{1.2}}
"""


def _edition(md: str) -> str:
    """Check that the version shown in the app matches the package being built."""
    prefix = f"**ICg-CaST {VERSION} · ICg-Bench {BENCHMARK_VERSION} · "
    line = md.splitlines()[2]
    if not line.startswith(prefix) or not line.endswith("**"):
        raise ValueError(f"Update the handbook edition to start with {prefix!r}")
    return line[2:-2]


def _pdf_source(body: str) -> str:
    """Group related sections for print without exposing TeX in the app."""
    starts = r"(?m)^(?=#{2,3} (?:1|2|3\.1|3\.2|4|4\.3|4\.5|5|6|8|9)\.?\s)"
    return re.sub(starts, lambda _: "\\clearpage\n\n", body)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pandoc", default="pandoc")
    parser.add_argument("--pdf-engine", default="tectonic")
    args = parser.parse_args(argv)
    src = (HANDBOOK / "handbook.md").read_text(encoding="utf-8")
    edition = _edition(src)
    # Only the app and Sphinx need the Markdown title. Pandoc supplies its own.
    body = "\n".join(src.splitlines()[3:]).lstrip() + "\n"
    common = [
        args.pandoc,
        "-f",
        "markdown",
        "--shift-heading-level-by=-1",
        "--toc",
        "--resource-path",
        str(HANDBOOK),
        "-M",
        f"title={TITLE}",
        "-M",
        "lang=en",
    ]
    html = HANDBOOK / "ICg-CaST_handbook.html"
    pdf = HANDBOOK / "ICg-CaST_handbook.pdf"
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        source = tmp / "handbook.md"
        source.write_text(body, encoding="utf-8")
        (tmp / "handbook.css").write_text(CSS, encoding="utf-8")
        subprocess.run(
            [
                *common,
                str(source),
                "--toc-depth=2",
                "-M",
                f"subtitle={edition}",
                "-t",
                "html5",
                "--standalone",
                "--embed-resources",
                "--css",
                str(tmp / "handbook.css"),
                "-o",
                str(tmp / html.name),
            ],
            check=True,
        )
        source.write_text(_pdf_source(body), encoding="utf-8")
        (tmp / "guide.tex").write_text(PDF_HEADER, encoding="utf-8")
        subprocess.run(
            [
                *common,
                str(source),
                "--toc-depth=2",
                "-M",
                f"date={edition}",
                "-t",
                "pdf",
                f"--pdf-engine={args.pdf_engine}",
                "--include-in-header",
                str(tmp / "guide.tex"),
                "-V",
                "geometry:margin=2.2cm",
                "-V",
                "fontsize=11pt",
                "-V",
                "papersize=a4",
                "-V",
                "colorlinks=true",
                "-V",
                "linkcolor=[HTML]{006D69}",
                "-V",
                "urlcolor=[HTML]{006D69}",
                "-V",
                "toccolor=[HTML]{12344D}",
                "-V",
                "mainfont=DejaVuSerif.ttf",
                "-V",
                "mainfontoptions=BoldFont=DejaVuSerif-Bold.ttf",
                "-V",
                "mainfontoptions=ItalicFont=DejaVuSerif-Italic.ttf",
                "-V",
                "mainfontoptions=BoldItalicFont=DejaVuSerif-BoldItalic.ttf",
                "-V",
                "monofont=DejaVuSansMono.ttf",
                "-V",
                "monofontoptions=Scale=0.82",
                "-o",
                str(tmp / pdf.name),
            ],
            check=True,
        )
        # Publish only after both converters succeed.
        lines = (tmp / html.name).read_text(encoding="utf-8").splitlines()
        html.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8", newline="\n")
        pdf.write_bytes((tmp / pdf.name).read_bytes())
    for path in (html, pdf):
        print(f"wrote {path} ({path.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
