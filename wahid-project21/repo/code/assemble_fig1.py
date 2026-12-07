"""Assemble Figure 1 from its vector panels: a (paradigm) across the top, b (sources) and c (decoding) below.

    python code/assemble_fig1.py
"""
import os

import fitz

D = os.path.join(os.path.dirname(__file__), "..", "paper_jne")
PT = 72


def main():
    out = fitz.open()
    page = out.new_page(width=7.2 * PT, height=4.9 * PT)
    for name, rect in [("fig1a_paradigm.pdf", (0, 0, 7.2, 2.45)),
                       ("fig1b_sources.pdf", (0, 2.45, 3.6, 4.9)),
                       ("fig1c_timecourse.pdf", (3.6, 2.45, 7.2, 4.9))]:
        src = fitz.open(os.path.join(D, name))
        page.show_pdf_page(fitz.Rect(*[v * PT for v in rect]), src, 0)
    out.save(os.path.join(D, name_out + ".pdf"))
    page.get_pixmap(dpi=200).save(os.path.join(D, name_out + "_preview.png"))
    print("saved", name_out)


if __name__ == "__main__":
    import sys
    name_out = sys.argv[1] if len(sys.argv) > 1 else "fig_concept_new"
    main()
