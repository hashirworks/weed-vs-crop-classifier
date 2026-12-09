"""Turn Viva_Guide.md into a Word file (headings, bullets, table, bold)."""
import re
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt

ROOT = Path(__file__).parent.parent
doc = Document()
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(doc.sections[0], side, Inches(0.8))
doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(11)


def add_text(paragraph, text):
    for i, part in enumerate(re.split(r"\*\*", text.replace("`", ""))):
        paragraph.add_run(part).bold = i % 2 == 1


rows = []
for line in (ROOT / "Viva_Guide.md").read_text(encoding="utf-8").splitlines() + [""]:
    if line.startswith("|"):
        if not line.startswith("|---"):
            rows.append([c.strip() for c in line.strip("|").split("|")])
        continue
    if rows:
        table = doc.add_table(rows=len(rows), cols=len(rows[0]))
        table.style = "Table Grid"
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                add_text(table.cell(i, j).paragraphs[0], value)
        rows = []
    if line.startswith("# "):
        doc.add_heading(line[2:], 0)
    elif line.startswith("## "):
        doc.add_heading(line[3:], 1)
    elif line.startswith("- "):
        add_text(doc.add_paragraph(style="List Bullet"), line[2:])
    elif re.match(r"\d+\. ", line):
        add_text(doc.add_paragraph(style="List Number"), line.split(" ", 1)[1])
    elif line.strip():
        add_text(doc.add_paragraph(), line)
doc.save(ROOT / "Viva_Guide.docx")
print("saved")
