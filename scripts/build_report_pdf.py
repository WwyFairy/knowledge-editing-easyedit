from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "report" / "final_report.md"
OUTS = [ROOT / "report" / "final_report.pdf", ROOT / "report" / "report.pdf"]


def register_fonts() -> None:
    font_path = Path(r"C:\Windows\Fonts\msyh.ttc")
    bold_path = Path(r"C:\Windows\Fonts\msyhbd.ttc")
    if font_path.exists() and bold_path.exists():
        pdfmetrics.registerFont(TTFont("MSYH", str(font_path)))
        pdfmetrics.registerFont(TTFont("MSYH-Bold", str(bold_path)))
    else:
        pdfmetrics.registerFont(TTFont("MSYH", str(Path(r"C:\Windows\Fonts\simsun.ttc"))))
        pdfmetrics.registerFont(TTFont("MSYH-Bold", str(Path(r"C:\Windows\Fonts\simsun.ttc"))))


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline(text: str) -> str:
    text = esc(text)
    text = re.sub(r"`([^`]+)`", r'<font name="Courier">\1</font>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    return text


def build_story() -> list:
    styles = getSampleStyleSheet()
    base = ParagraphStyle("BaseCN", parent=styles["BodyText"], fontName="MSYH", fontSize=9.2, leading=14, spaceAfter=5)
    h1 = ParagraphStyle(
        "H1CN", parent=base, fontName="MSYH-Bold", fontSize=16, leading=22, alignment=TA_CENTER, spaceAfter=12
    )
    h2 = ParagraphStyle("H2CN", parent=base, fontName="MSYH-Bold", fontSize=12.5, leading=17, spaceBefore=8, spaceAfter=6)
    h3 = ParagraphStyle("H3CN", parent=base, fontName="MSYH-Bold", fontSize=10.5, leading=15, spaceBefore=6, spaceAfter=4)
    code_style = ParagraphStyle(
        "CodeCN", parent=base, fontName="Courier", fontSize=7.2, leading=9, leftIndent=8, backColor=colors.whitesmoke
    )

    story = []
    lines = SRC.read_text(encoding="utf-8").splitlines()
    in_code = False
    code: list[str] = []
    i = 0

    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            if not in_code:
                in_code = True
                code = []
            else:
                story.append(Preformatted("\n".join(code), code_style))
                story.append(Spacer(1, 4))
                in_code = False
            i += 1
            continue

        if in_code:
            code.append(line)
            i += 1
            continue

        if not line.strip():
            story.append(Spacer(1, 3))
            i += 1
            continue

        if line.startswith("# "):
            story.append(Paragraph(inline(line[2:].strip()), h1))
            i += 1
            continue
        if line.startswith("## "):
            story.append(Paragraph(inline(line[3:].strip()), h2))
            i += 1
            continue
        if line.startswith("### "):
            story.append(Paragraph(inline(line[4:].strip()), h3))
            i += 1
            continue

        if line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|\s*-+", lines[i]):
                    cells = [inline(cell.strip()) for cell in lines[i].strip("|").split("|")]
                    block.append(cells)
                i += 1
            if block:
                data = [[Paragraph(cell, base) for cell in row] for row in block]
                table = Table(data, repeatRows=1, hAlign="LEFT")
                table.setStyle(
                    TableStyle(
                        [
                            ("FONTNAME", (0, 0), (-1, -1), "MSYH"),
                            ("FONTNAME", (0, 0), (-1, 0), "MSYH-Bold"),
                            ("FONTSIZE", (0, 0), (-1, -1), 7.0),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
                            ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("LEFTPADDING", (0, 0), (-1, -1), 3),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                        ]
                    )
                )
                story.append(table)
                story.append(Spacer(1, 6))
            continue

        if line.startswith("- "):
            # Use an ASCII marker for PDF compatibility. Some ReportLab/font
            # combinations render the bullet character as '?'.
            story.append(Paragraph("- " + inline(line[2:].strip()), base))
            i += 1
            continue

        if re.match(r"^\d+\.\s+", line):
            story.append(Paragraph(inline(line.strip()), base))
            i += 1
            continue

        story.append(Paragraph(inline(line.strip()), base))
        i += 1

    return story


def main() -> None:
    register_fonts()
    for out in OUTS:
        story = build_story()
        target = out
        if out.exists():
            try:
                with out.open("ab"):
                    pass
            except PermissionError:
                target = out.with_name(out.stem + "_fixed" + out.suffix)
        doc = SimpleDocTemplate(
            str(target),
            pagesize=A4,
            rightMargin=1.5 * cm,
            leftMargin=1.5 * cm,
            topMargin=1.5 * cm,
            bottomMargin=1.5 * cm,
        )
        doc.build(story)
        print(target)


if __name__ == "__main__":
    main()
