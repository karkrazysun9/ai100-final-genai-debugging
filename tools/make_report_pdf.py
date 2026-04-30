from pathlib import Path
from textwrap import wrap
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch

def main(inp="report/report.md", outp="report/report.pdf"):
    src = Path(inp).read_text(encoding="utf-8").splitlines()
    out = Path(outp)
    out.parent.mkdir(parents=True, exist_ok=True)

    c = canvas.Canvas(str(out), pagesize=letter)
    width, height = letter

    c.setFont("Courier", 10)
    left = 0.75 * inch
    top = height - 0.75 * inch
    bottom = 0.75 * inch
    line_h = 12
    max_chars = 105

    y = top
    for line in src:
        lines = wrap(line, width=max_chars, replace_whitespace=False, drop_whitespace=False) or [""]
        for ln in lines:
            if y < bottom:
                c.showPage()
                c.setFont("Courier", 10)
                y = top
            c.drawString(left, y, ln)
            y -= line_h

    c.save()
    print(f"Wrote {out}")

if __name__ == "__main__":
    main()
