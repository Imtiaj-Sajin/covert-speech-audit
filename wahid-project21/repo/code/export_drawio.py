"""Export framework.drawio to a tightly cropped PDF (and PNG preview) with the draw.io web viewer.

    python code/export_drawio.py framework.drawio archive/paper_final/framework.pdf preview.png
"""
import html
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
src, pdf_out = Path(sys.argv[1]), Path(sys.argv[2])
png_out = Path(sys.argv[3]) if len(sys.argv) > 3 else None
cfg = json.dumps({"highlight": "none", "nav": False, "resize": True, "toolbar": "",
                  "xml": src.read_text(encoding="utf8"), "math": True})
tmp = Path(tempfile.mkdtemp())
page = tmp / "fw.html"
page.write_text('<!doctype html><html><head><meta charset="utf-8"><style>body{margin:0;background:#fff}'
                '</style></head><body><div class="mxgraph" data-mxgraph="' + html.escape(cfg) + '"></div>'
                '<script src="https://viewer.diagrams.net/js/viewer-static.min.js"></script></body></html>',
                encoding="utf8")
raw = tmp / "raw.pdf"
subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--virtual-time-budget=15000",
                "--no-pdf-header-footer", f"--print-to-pdf={raw}", page.as_uri()], capture_output=True)
d = pymupdf.open(raw)
p = d[0]
r = pymupdf.Rect()
for dr in p.get_drawings():
    q = dr["rect"]
    if q.width < 0.9 * p.rect.width and q.height < 0.9 * p.rect.height:
        r |= q
for b in p.get_text("blocks"):
    r |= pymupdf.Rect(b[:4])
r = pymupdf.Rect(r.x0 - 3, r.y0 - 3, r.x1 + 3, r.y1 + 3)
out = pymupdf.open()
n = out.new_page(width=r.width, height=r.height)
n.show_pdf_page(n.rect, d, 0, clip=r)
out.save(pdf_out)
if png_out:
    out[0].get_pixmap(dpi=150).save(png_out)
print("exported", pdf_out, r)
