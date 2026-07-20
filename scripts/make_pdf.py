"""Render report/report.md to report/report.pdf with embedded figures (reportlab).

A small, dependency-light markdown subset: front matter, #/##/### headings,
paragraphs, ![caption](path) images, - bullets, 1. numbers, **bold**, *italic*,
`code`. No external PDF engine needed.
"""
from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                ListFlowable, ListItem)

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report" / "report.md"
OUT = ROOT / "report" / "report.pdf"
BASE = REPORT.parent

# Embed DejaVu (shipped with matplotlib) so the PDF is self-contained and renders
# in any viewer, not reliant on the reader's built-in base-14 fonts.
import matplotlib
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
_FD = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DJ", str(_FD / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DJ-b", str(_FD / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DJ-i", str(_FD / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DJ-bi", str(_FD / "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFontFamily("DJ", normal="DJ", bold="DJ-b", italic="DJ-i", boldItalic="DJ-bi")
pdfmetrics.registerFont(TTFont("DJmono", str(_FD / "DejaVuSansMono.ttf")))

styles = getSampleStyleSheet()
body = ParagraphStyle("body", parent=styles["BodyText"], fontName="DJ", fontSize=10,
                      leading=14, alignment=TA_JUSTIFY, spaceAfter=6)
h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontName="DJ-b", fontSize=15,
                    spaceBefore=12, spaceAfter=6)
h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontName="DJ-b", fontSize=12,
                    spaceBefore=8, spaceAfter=4)
cap = ParagraphStyle("cap", parent=body, fontName="DJ", fontSize=8.5,
                     textColor="#555555", alignment=1, spaceAfter=10)
title_s = ParagraphStyle("title", parent=styles["Title"], fontName="DJ-b", fontSize=19, leading=23)
sub_s = ParagraphStyle("sub", parent=styles["Normal"], fontName="DJ", fontSize=10.5,
                       textColor="#444444", spaceAfter=2)


def inline(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"`(.+?)`", r'<font face="DJmono" size="9">\1</font>', text)
    return text


def parse_front_matter(lines):
    meta = {}
    if lines and lines[0].strip() == "---":
        i = 1
        while i < len(lines) and lines[i].strip() != "---":
            m = re.match(r'(\w+):\s*"?(.*?)"?\s*$', lines[i])
            if m:
                meta[m.group(1)] = m.group(2)
            i += 1
        return meta, lines[i + 1:]
    return meta, lines


def image_flowable(path, caption):
    p = (BASE / path)
    if not p.exists():
        return None
    iw, ih = ImageReader(str(p)).getSize()
    maxw = 6.3 * inch
    w = min(maxw, iw)
    h = w * ih / iw
    flow = [Image(str(p), width=w, height=h)]
    if caption:
        flow.append(Paragraph(inline(caption), cap))
    return flow


def build():
    lines = REPORT.read_text().splitlines()
    meta, lines = parse_front_matter(lines)
    story = []
    if meta.get("title"):
        story += [Paragraph(meta["title"], title_s), Spacer(1, 4)]
    if meta.get("subtitle"):
        story += [Paragraph(meta["subtitle"], sub_s)]
    if meta.get("author") or meta.get("date"):
        story += [Paragraph(f'{meta.get("author","")} &middot; {meta.get("date","")}', sub_s)]
    story += [Spacer(1, 10)]

    para, listbuf, listnum = [], [], False

    def flush_para():
        nonlocal para
        if para:
            story.append(Paragraph(inline(" ".join(para)), body))
            para = []

    def flush_list():
        nonlocal listbuf, listnum
        if listbuf:
            items = [ListItem(Paragraph(inline(t), body), leftIndent=10) for t in listbuf]
            story.append(ListFlowable(items, bulletType="1" if listnum else "bullet",
                                      start="1" if listnum else None, leftIndent=14))
            story.append(Spacer(1, 4))
            listbuf = []

    for ln in lines:
        s = ln.rstrip()
        img = re.match(r"!\[(.*?)\]\((.*?)\)", s.strip())
        if img:
            flush_para(); flush_list()
            fl = image_flowable(img.group(2), img.group(1))
            if fl:
                story += fl
            continue
        if s.startswith("### "):
            flush_para(); flush_list(); story.append(Paragraph(inline(s[4:]), h2)); continue
        if s.startswith("## "):
            flush_para(); flush_list(); story.append(Paragraph(inline(s[3:]), h1)); continue
        if s.startswith("# "):
            flush_para(); flush_list(); story.append(Paragraph(inline(s[2:]), h1)); continue
        mnum = re.match(r"\d+\.\s+(.*)", s.strip())
        mbul = re.match(r"[-*]\s+(.*)", s.strip())
        if mnum:
            flush_para()
            if listbuf and not listnum:
                flush_list()
            listnum = True; listbuf.append(mnum.group(1)); continue
        if mbul:
            flush_para()
            if listbuf and listnum:
                flush_list()
            listnum = False; listbuf.append(mbul.group(1)); continue
        if not s.strip():
            flush_para(); flush_list(); continue
        # a plain line while a list is open (and no paragraph started) continues
        # the current list item; otherwise it continues/starts a paragraph
        if listbuf and not para:
            listbuf[-1] += " " + s.strip()
        else:
            para.append(s.strip())
    flush_para(); flush_list()

    SimpleDocTemplate(str(OUT), pagesize=letter,
                      leftMargin=0.9 * inch, rightMargin=0.9 * inch,
                      topMargin=0.85 * inch, bottomMargin=0.85 * inch).build(story)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
