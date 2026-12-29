"""Render Markdown to PDF (Markdown -> HTML -> headless Chrome). Image paths resolve relative
to the Markdown file.

Usage: python infra/article_pdf.py [SRC.md [OUT.pdf]]
(default: docs/article/mini_athanor_article.md)
"""

import subprocess
import sys
from pathlib import Path

import markdown

docs = Path(__file__).resolve().parents[1] / "docs" / "article"
src = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else docs / "mini_athanor_article.md"
out_pdf = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else src.with_suffix(".pdf")
md = src.read_text()
body = markdown.markdown(md, extensions=["tables", "fenced_code"])
css = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: Georgia, 'DejaVu Serif', serif; font-size: 11pt; line-height: 1.5;
       color: #0b0b0b; max-width: 170mm; margin: auto; }
h1 { font-size: 22pt; line-height: 1.2; margin-bottom: 4pt; }
h2 { font-size: 15pt; margin-top: 18pt; border-bottom: 1px solid #e4e3df; padding-bottom: 3pt; }
h3 { font-size: 12.5pt; margin-top: 14pt; }
h1 + p em { color: #52514e; font-size: 12pt; }
code, pre { font-family: 'DejaVu Sans Mono', monospace; font-size: 9pt; }
pre { background: #f4f3f0; padding: 8pt 10pt; border-radius: 4px; white-space: pre-wrap;
      page-break-inside: avoid; }
table { border-collapse: collapse; margin: 8pt 0; font-size: 10pt; page-break-inside: avoid; }
th, td { border-bottom: 1px solid #e4e3df; padding: 4pt 8pt; text-align: left; }
th { border-bottom: 2px solid #c3c2b7; }
img { max-width: 100%; display: block; margin: 10pt auto; page-break-inside: avoid; }
figure { margin: 10pt 0; page-break-inside: avoid; }
figcaption { text-align: center; color: #52514e; font-size: 9pt; }
hr { border: none; border-top: 1px solid #e4e3df; margin: 18pt 0; }
"""
title = next((ln[2:] for ln in md.splitlines() if ln.startswith("# ")), src.stem)
head = f"<meta charset='utf-8'><title>{title}</title><style>{css}</style>"
html = f"<!doctype html><html><head>{head}</head><body>{body}</body></html>"
out_html = src.with_name(src.stem + ".tmp.html")
out_html.write_text(html)
subprocess.run(
    [
        "google-chrome",
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={out_pdf}",
        out_html.as_uri(),
    ],
    check=True,
    capture_output=True,
    timeout=120,
)
out_html.unlink()
print("wrote", out_pdf)
