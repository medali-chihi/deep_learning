"""Construit un rapport PDF à partir d'un fichier Markdown (tableaux, images locales intégrées en base64).

Markdown -> HTML (markdown-it, mise en page A4) -> PDF avec Microsoft Edge / Chrome en mode headless.

Usage :
    python tools/build_report.py reports/t5/RAPPORT_T5.md reports/t5/RAPPORT_T5.pdf
"""
import base64
import re
import shutil
import subprocess
import sys
from pathlib import Path

from markdown_it import MarkdownIt

CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
body { font-family: "Segoe UI", Calibri, Arial, sans-serif; font-size: 10.2pt; line-height: 1.42; color: #1a1a1a; }
h1 { font-size: 19pt; color: #0b3d91; margin: 0 0 4pt 0; }
h2 { font-size: 13.5pt; color: #0b3d91; border-bottom: 1.5px solid #2bb3a6; padding-bottom: 2pt; margin-top: 16pt;
     page-break-after: avoid; }
h3 { font-size: 11pt; color: #0b3d91; margin-top: 10pt; page-break-after: avoid; }
p, li { text-align: justify; }
table { border-collapse: collapse; margin: 6pt 0 8pt 0; font-size: 8.4pt; width: 100%; page-break-inside: avoid; }
th { background: #0b3d91; color: white; padding: 3pt 4pt; text-align: left; }
td { border-bottom: 1px solid #d6d6d6; padding: 2.5pt 4pt; }
tr:nth-child(even) td { background: #f4f7fb; }
img { max-width: 100%; display: block; margin: 6pt auto; page-break-inside: avoid; }
figure { margin: 4pt 0 8pt 0; page-break-inside: avoid; }
figcaption, .caption { font-size: 8.6pt; color: #555; text-align: center; margin-top: -2pt; }
code { font-family: Consolas, monospace; font-size: 8.8pt; background: #f2f2f2; padding: 0 2px; }
pre { background: #f6f6f6; padding: 6pt; font-size: 8.4pt; white-space: pre-wrap; }
blockquote { border-left: 3px solid #2bb3a6; margin: 6pt 0; padding: 2pt 8pt; background: #f3fbfa; }
.pagebreak { page-break-before: always; }
.cover { text-align: center; margin-top: 70mm; }
.cover h1 { font-size: 24pt; }
.small { font-size: 8.6pt; color: #555; }
"""


def embed_images(html: str, base: Path) -> str:
    def rep(m):
        src = m.group(1)
        p = (base / src).resolve()
        if not p.exists():
            return m.group(0)
        data = base64.b64encode(p.read_bytes()).decode()
        return m.group(0).replace(src, f"data:image/png;base64,{data}")
    return re.sub(r'<img src="([^"]+)"', rep, html)


def browser() -> str:
    for c in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              shutil.which("msedge") or "", shutil.which("google-chrome") or "", shutil.which("chromium") or ""]:
        if c and Path(c).exists():
            return c
    raise FileNotFoundError("Edge / Chrome introuvable pour l'impression PDF")


def main(md_path: str, pdf_path: str) -> None:
    md = Path(md_path)
    body = MarkdownIt("commonmark", {"html": True}).enable("table").render(md.read_text(encoding="utf-8"))
    html = f"<!DOCTYPE html><html lang='fr'><head><meta charset='utf-8'><style>{CSS}</style></head>" \
           f"<body>{embed_images(body, md.parent)}</body></html>"
    html_path = Path(pdf_path).with_suffix(".html")
    html_path.write_text(html, encoding="utf-8")
    pdf = Path(pdf_path).resolve()
    subprocess.run([browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html_path.resolve().as_uri()], check=True, capture_output=True,
                   timeout=180)
    print(f"{pdf} ({pdf.stat().st_size / 1024:.0f} Ko)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
