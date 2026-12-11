"""Shared look for the report-section PDFs (reportlab + Arial for Turkish letters)."""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Table,
                                TableStyle)

FONTS = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Arial", FONTS / "arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", FONTS / "arialbd.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Italic", FONTS / "ariali.ttf"))
pdfmetrics.registerFont(TTFont("Arial-BoldItalic", FONTS / "arialbi.ttf"))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold",
                              italic="Arial-Italic", boldItalic="Arial-BoldItalic")

INK, MUTED = colors.HexColor("#191919"), colors.HexColor("#666666")
ACCENT = INK  # headings: bold black
RULE, SHADE = colors.HexColor("#c2c2c2"), colors.HexColor("#f2f4f7")

S = {
    "title": ParagraphStyle("title", fontName="Arial-Bold", fontSize=16, leading=20, textColor=ACCENT),
    "meta": ParagraphStyle("meta", fontName="Arial", fontSize=9.5, leading=13, textColor=MUTED),
    "h1": ParagraphStyle("h1", fontName="Arial-Bold", fontSize=13, leading=17, textColor=ACCENT,
                         spaceBefore=14, spaceAfter=6, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="Arial-Bold", fontSize=11, leading=14, textColor=INK,
                         spaceBefore=10, spaceAfter=4, keepWithNext=1),
    "h3": ParagraphStyle("h3", fontName="Arial-BoldItalic", fontSize=10.5, leading=14, textColor=INK,
                         spaceBefore=8, spaceAfter=3, keepWithNext=1),
    "caption": ParagraphStyle("caption", fontName="Arial", fontSize=9, leading=12, textColor=MUTED,
                              spaceBefore=3, spaceAfter=9),
    "body": ParagraphStyle("body", fontName="Arial", fontSize=10.5, leading=15, textColor=INK,
                           alignment=TA_JUSTIFY, spaceAfter=7),
    "eq": ParagraphStyle("eq", fontName="Arial", fontSize=10.5, leading=15, textColor=INK,
                         leftIndent=24, spaceBefore=2, spaceAfter=8),
    "cell": ParagraphStyle("cell", fontName="Arial", fontSize=9.5, leading=12.5, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="Arial-Bold", fontSize=9.5, leading=12.5, textColor=INK),
    "todo": ParagraphStyle("todo", fontName="Arial-Italic", fontSize=10, leading=14,
                           textColor=MUTED, spaceAfter=7),
    "ref": ParagraphStyle("ref", fontName="Arial", fontSize=9.5, leading=13, textColor=INK,
                          leftIndent=14, firstLineIndent=-14, spaceAfter=5),
    "note": ParagraphStyle("note", fontName="Arial-Italic", fontSize=9, leading=12, textColor=MUTED,
                           spaceBefore=6),
}


def P(text, style="body"):
    return Paragraph(text, S[style])


def bullets(items):
    return ListFlowable([ListItem(P(t), leftIndent=14, value="•") for t in items],
                        bulletType="bullet", start="•", leftIndent=14, bulletFontName="Arial")


def table(rows, widths):
    """rows[0] is the header; cells are strings (may contain markup)."""
    data = [[P(c, "cellb" if i == 0 else "cell") for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SHADE),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, RULE),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, RULE),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def build(path, story, footer_text, title, author="Nazlı Can Gürbüz"):
    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Arial", 8.5)
        canvas.setFillColor(MUTED)
        canvas.drawRightString(A4[0] - 2.2 * cm, 1.3 * cm, str(doc.page))
        canvas.restoreState()

    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                      topMargin=2 * cm, bottomMargin=2 * cm, title=title, author=author
                      ).build(story, onFirstPage=footer, onLaterPages=footer)
