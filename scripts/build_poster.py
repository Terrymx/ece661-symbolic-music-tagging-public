"""Poster draft as an editable PowerPoint file, built on the course poster template.

Usage (from the project root; needs python-pptx, Pillow, numpy; figures from make_poster_figures.py):
    python scripts/build_poster.py --template poster/template/ECE661_Poster_Template.pptx
                                   [--native] [--out poster/ECE661_poster_group34_draft.pptx]

The course template ("ECE661 Poster Template", a Google Slides file exported as .pptx; not in git) is
one page of 10 in x 5.625 in with three columns in Arial: title 14 pt, section headers 9 pt,
descriptors and body 6 pt, references 4 pt. Its own labels ("title in 55pt", "header in 34pt",
"references in 14pt") give the sizes after enlarging about 3.5 times, i.e. a print of 35 in x 19.7 in.

The poster is laid out in print inches (35 x 19.69) with the template's sizes times 3.5 (49 / 31.5 /
21 / 14 pt) and its column positions, colours and line spacing. With --template the file is opened,
its example content is removed, the logo in the top right corner is kept, and the page is enlarged
3.5 times (default) or left at the template's own size with everything divided by 3.5 (--native:
exactly the template's 14 / 9 / 6 / 4 pt, for pasting into a Google Slides copy of the template).
Without --template an empty 35 in page is used (no logo).

--size 48x36 makes the 4:3 academic poster (48 in x 36 in). The same layout, in 35-inch units, is scaled
by 48 / 35 and gets 36 / (48 / 35) = 26.25 units of height; the text is made --text-scale times larger
(1.3: body 37 pt, headers 56 pt, title 87 pt) and the figures come from poster/figures_48x36, drawn
wider-looking and taller so that the columns fill (commands in make_poster_figures.py):
    python scripts/build_poster.py --template poster/template/ECE661_Poster_Template.pptx --size 48x36         --text-scale 1.3 --figures poster/figures_48x36 --out poster/ECE661_poster_group34_48x36.pptx

Numbers in the score table are read from results/ (mean of 5 seeds); the text of the poster is in
this file. Heights of the text boxes are estimated with the Arial font files of the machine, so
that the sections can be stacked; the script prints where each column ends.
"""
import argparse
import json
import os
import re

import numpy as np
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

R = "results"
PAGE_W, PAGE_H = 35.0, 19.6875                                  # print size: the template page times 3.5
COLS = [(1.05, 9.6), (12.635, 9.6), (24.395, 9.59)]             # left edge and width of the template's columns, times 3.5
TOP, BOTTOM = 3.22, 19.14
INK, BODY, MUTED, RULE = "000000", "344854", "677B8C", "C2C2C2"  # the template's black, body colour and reference colour
T_TITLE, T_HEAD, T_BODY, T_SMALL = 49, 31.5, 21, 14              # the template's 14 / 9 / 6 / 4 pt, times 3.5
K = 1.0                                                         # 1 for the print-size page, 1 / 3.5 with --native
TS = 1.0                                                        # text size relative to the layout (> 1: larger text, --size 48x36)


def In(v):
    return Emu(int(round(v * K * 914400)))


def P(v):
    return Pt(v * K * TS)
FONT_DIR = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")
FONTS = {}


def font(bold, size):
    key = (bold, size)
    if key not in FONTS:
        FONTS[key] = ImageFont.truetype(os.path.join(FONT_DIR, "arialbd.ttf" if bold else "arial.ttf"), int(size * 20))
    return FONTS[key]


def runs_of(text):
    """'plain **bold** plain' -> [(text, bold), ...]"""
    return [(t, i % 2 == 1) for i, t in enumerate(text.split("**")) if t]


def n_lines(text, size, width_in):
    """Greedy word wrap with the real font metrics; width in inches, font size in points."""
    limit = width_in * 72 * 0.975 / TS
    lines, x = 1, 0.0
    for chunk, bold in runs_of(text):
        for word in re.findall(r"\S+\s*", chunk):
            w = font(bold, size).getlength(word.rstrip()) / 20
            if x > 0 and x + w > limit:
                lines, x = lines + 1, 0.0
            x += font(bold, size).getlength(word) / 20
    return lines


class Column:
    def __init__(self, slide, x, w, y=TOP, extra=0.0):
        self.s, self.x, self.w, self.y, self.extra = slide, x, w, y, extra

    def gap(self, h):
        self.y += h

    def flex(self, h):
        """A gap between sections that also takes its share of the column's free space (see main)."""
        self.y += h + self.extra

    def _box(self, paragraphs, size, color, pitch, after=0.0, bullet=False, x=None, w=None):
        """paragraphs: list of strings with **bold** markup. Returns the height used (inches)."""
        x, w = self.x if x is None else x, self.w if w is None else w
        indent = 0.3 if bullet else 0.0
        lines = [n_lines(p, size, w - indent) for p in paragraphs]
        h = (sum(lines) * pitch + (len(paragraphs) - 1) * after) * TS / 72
        tb = self.s.shapes.add_textbox(In(x), In(self.y), In(w), In(h))
        tf = tb.text_frame
        tf.word_wrap, tf.auto_size, tf.vertical_anchor = True, MSO_AUTO_SIZE.NONE, MSO_ANCHOR.TOP
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        for i, text in enumerate(paragraphs):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.line_spacing = P(pitch)
            p.space_after = P(after if i < len(paragraphs) - 1 else 0)
            p.alignment = PP_ALIGN.LEFT
            for chunk, bold in runs_of(text):
                r = p.add_run()
                r.text = chunk
                r.font.name, r.font.size, r.font.bold = "Arial", P(size), bold
                r.font.color.rgb = RGBColor.from_string(INK if bold and color == BODY else color)
            if bullet:
                pPr = p._p.get_or_add_pPr()
                pPr.set("marL", str(In(indent)))
                pPr.set("indent", str(-In(indent)))
                pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
                pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
        self.y += h
        return tb

    def header(self, text, sub=None):
        self._box([text], T_HEAD, INK, T_HEAD * 1.15)
        if sub:
            self.gap(0.07)
            self._box([sub], T_BODY, INK, T_BODY * 1.2)
        self.gap(0.24)

    def text(self, *paragraphs, size=T_BODY, after=7):
        self._box(list(paragraphs), size, BODY, size * 1.2, after)

    def bullets(self, *items, size=T_BODY, after=7):
        self._box(list(items), size, BODY, size * 1.2, after, bullet=True)

    def small(self, *paragraphs, size=T_SMALL):
        self._box(list(paragraphs), size, MUTED, size * 1.2, 3)

    def cards(self, items, ncols=2, gap=0.18, pad=0.16):
        """Fact cards: items = [(bold line, small line), ...], ncols per row, light grey boxes."""
        cw = (self.w - gap * (ncols - 1)) / ncols
        for r in range(0, len(items), ncols):
            row = items[r:r + ncols]
            h = max(n_lines(big, T_BODY, cw - 2 * pad) * T_BODY * 1.2 + n_lines(sm, T_SMALL + 1.75, cw - 2 * pad) * (T_SMALL + 1.75) * 1.2
                    for big, sm in row) * TS / 72 + 2 * pad
            for j, (big, sm) in enumerate(row):
                x = self.x + j * (cw + gap)
                box = self.s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, In(x), In(self.y), In(cw), In(h))
                box.adjustments[0] = 0.08
                box.fill.solid()
                box.fill.fore_color.rgb = RGBColor.from_string("EEF1F4")
                box.line.fill.background()
                box.shadow.inherit = False
                y0 = self.y
                self.y += pad
                self._box([f"**{big}**"], T_BODY, INK, T_BODY * 1.2, x=x + pad, w=cw - 2 * pad)
                self._box([sm], T_SMALL + 1.75, MUTED, (T_SMALL + 1.75) * 1.2, x=x + pad, w=cw - 2 * pad)
                self.y = y0
            self.y += h + (gap if r + ncols < len(items) else 0)

    def checks(self, items, size=T_BODY, after=9):
        """Lines with a round mark in front: items = [(True for a supported finding / False, text), ...]."""
        d = size * TS / 72 * 0.95
        for i, (ok, text) in enumerate(items):
            mark = self.s.shapes.add_shape(MSO_SHAPE.OVAL, In(self.x), In(self.y + 0.03), In(d), In(d))
            mark.fill.solid()
            mark.fill.fore_color.rgb = RGBColor.from_string("00B894" if ok else "9AA5AE")
            mark.line.fill.background()
            mark.shadow.inherit = False
            tf = mark.text_frame
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = "✓" if ok else "✗"
            r.font.name, r.font.size, r.font.bold = "Segoe UI Symbol", P(size * 0.62), True
            r.font.color.rgb = RGBColor.from_string("FFFFFF")
            self._box([text], size, BODY, size * 1.2, x=self.x + d + 0.15, w=self.w - d - 0.15)
            if i < len(items) - 1:
                self.gap(after * TS / 72)

    def takeaways(self, rows, pad=0.3):
        """The Takeaways as a dark box (Duke navy) with white text: rows = [(situation, advice), ...]."""
        lw, size = (0.43 if TS <= 1 else 0.48), T_BODY
        h_rows = [max(n_lines(f"**{a}**", size, (self.w - 2 * pad) * lw), n_lines(b, size, (self.w - 2 * pad) * (1 - lw)))
                  * size * 1.2 * TS / 72 for a, b in rows]
        h = 2 * pad + T_HEAD * 1.15 * TS / 72 + 0.2 + sum(h_rows) + 0.16 * (len(rows) - 1)
        box = self.s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, In(self.x), In(self.y), In(self.w), In(h))
        box.adjustments[0] = 0.04
        box.fill.solid()
        box.fill.fore_color.rgb = RGBColor.from_string("012169")
        box.line.fill.background()
        box.shadow.inherit = False
        y_end = self.y + h
        self.y += pad
        self._box(["Takeaways"], T_HEAD, "FFFFFF", T_HEAD * 1.15, x=self.x + pad, w=self.w - 2 * pad)
        self.y += 0.2
        for (a, b), hr in zip(rows, h_rows):
            y0 = self.y
            self._box([f"**{a}**"], size, "FFFFFF", size * 1.2, x=self.x + pad, w=(self.w - 2 * pad) * lw)
            self.y = y0
            self._box([b], size, "D9E1EC", size * 1.2, x=self.x + pad + (self.w - 2 * pad) * lw, w=(self.w - 2 * pad) * (1 - lw))
            self.y = y0 + hr + 0.16
        self.y = y_end

    def figure(self, path):
        with Image.open(path) as im:
            h = self.w * im.height / im.width
        self.s.shapes.add_picture(path, In(self.x), In(self.y), width=In(self.w))
        self.y += h

    def table(self, rows, widths, size=18, row_h=0.37, header_rows=1, align=None, bold_first_col=False):
        """rows: list of lists of strings; widths: fractions of the column width."""
        n, m = len(rows), len(rows[0])
        heights = [max(n_lines(c, size, self.w * widths[j] - 0.16) for j, c in enumerate(r)) * size * 1.2 * TS / 72 + 0.09
                   for r in rows]
        heights = [max(h, row_h) for h in heights]
        shape = self.s.shapes.add_table(n, m, In(self.x), In(self.y), In(self.w), In(sum(heights)))
        tbl = shape.table
        tblPr = shape._element.graphic.graphicData.tbl.tblPr
        tblPr.set("firstRow", "0")
        tblPr.set("bandRow", "0")
        tblPr.find(qn("a:tableStyleId")).text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"      # no style, no grid
        for j, f in enumerate(widths):
            tbl.columns[j].width = In(self.w * f)
        for i, r in enumerate(rows):
            tbl.rows[i].height = In(heights[i])
            for j, c in enumerate(r):
                cell = tbl.cell(i, j)
                cell.margin_left = cell.margin_right = In(0.08)
                cell.margin_top = cell.margin_bottom = In(0.03)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                tcPr = cell._tc.get_or_add_tcPr()
                if i in (header_rows - 1, n - 1):
                    ln = tcPr.makeelement(qn("a:lnB"), {"w": str(P(1.25 if i == n - 1 else 1)), "cap": "flat", "cmpd": "sng"})
                    fill = ln.makeelement(qn("a:solidFill"), {})
                    fill.append(fill.makeelement(qn("a:srgbClr"), {"val": "8C8C8C" if i == n - 1 else RULE}))
                    ln.append(fill)
                    tcPr.append(ln)
                p = cell.text_frame.paragraphs[0]
                p.line_spacing = P(size * 1.2)
                p.alignment = (align[j] if align else PP_ALIGN.LEFT)
                for chunk, bold in runs_of(c):
                    run = p.add_run()
                    run.text = chunk
                    run.font.name, run.font.size = "Arial", P(size)
                    run.font.bold = bold or (bold_first_col and j == 0 and i >= header_rows)
                    run.font.color.rgb = RGBColor.from_string(MUTED if i < header_rows else INK if run.font.bold else BODY)
        self.y += sum(heights)


def mean(prefix, task, key):
    return np.mean([json.load(open(f"{R}/{prefix}_s{s}/metrics.json"))["best"][task]["test"][key] for s in range(5)])


def score_rows():
    rows = [["macro-AP, test", "Instruments", "pretrained", "Genre (top 5)", "pretrained"]]
    chance = None
    for line in open(f"{R}/report_tables.md", encoding="utf-8"):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if c[0].startswith("Chance"):
            chance = (c[1], c[3])
        if c[0].startswith("B0 features, no velocity"):
            rows.append(["B0  hand-made features", c[1], "", c[3], ""])
            break
    assert chance and len(rows) == 2, rows
    v2, v3 = "v2_sweep_main", "v3_sweep_main"
    cells = lambda a, b, c, d: [f"{mean(a, 'inst', 'macro_ap'):.3f}", f"{mean(b, 'inst', 'macro_ap'):.3f}",
                                f"{mean(c, 'genre', 'macro_ap_top5'):.3f}", f"{mean(d, 'genre', 'macro_ap_top5'):.3f}"]
    rows.append(["B1  independent"] + cells(f"{v2}/b1_inst", f"{v3}/b1_inst", f"{v2}/b1_genre", f"{v3}/b1_genre"))
    rows.append(["B2  shared pooling"] + cells(f"{v2}/b2", f"{v3}/b2", f"{v2}/b2", f"{v3}/b2"))
    rows.append(["B3  own pooling"] + cells(f"{v2}/b3", f"{v3}/b3", f"{v2}/b3", f"{v3}/b3"))
    rows.append(["B4  parts and bars"] + cells("v4_sweep_nopre/b4", "v4_sweep_main/b4", "v4_sweep_nopre/b4", "v4_sweep_main/b4"))
    return rows, chance


def build(slide, figs, example="fig0_example_real", extra=(0.0, 0.0, 0.0)):
    f = lambda name: os.path.join(figs, name + ".png")
    # ---- title block (positions of the template)
    head = Column(slide, 1.015, 15.4, 0.70)
    head._box(["When Does Multi-Task Learning Help Symbolic Music Tagging?"], T_TITLE, INK, T_TITLE * 1.12)
    auth = Column(slide, 18.585, 10.5, 0.74)
    auth._box(["Zhengyue Guo, Minxian Yan, Shaorong Xu", "ECE 661, Fall 2026 · Group 34"], T_BODY, INK, T_BODY * 1.2)

    # ---- column 1: question, data, models
    c = Column(slide, *COLS[0], extra=extra[0])
    c.header("Should two music tags share an encoder?")
    c.figure(f(example))
    c.gap(0.16)
    c.text("One input, two related tag sets: a textbook case for sharing?")
    c.flex(0.26)
    c.cards([("49,850 PDMX scores [2]", "split by work; parts anonymous (no program numbers)"),
             ("12 + 5 tags, macro-AP", "instrument families; 5 largest genres (76% classical)"),
             ("6-layer Transformer, 5.1M", "random weights or one masked-note checkpoint"),
             ("5 seeds, paired bootstrap", "Holm correction within each family of tests")])
    c.flex(0.3)
    c.header("What the models share")
    c.figure(f("fig1_models"))
    c.flex(0.2)
    rows, chance = score_rows()
    if TS <= 1:
        c.table(rows, [0.36, 0.17, 0.15, 0.17, 0.15], size=15.75, row_h=0.285, align=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 4)
    else:                                                           # larger text: the table grows less, so that its headers fit
        c.table(rows, [0.31, 0.18, 0.17, 0.18, 0.16], size=15.75 * 1.05 / TS, row_h=0.285,
                align=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 4)
    c.gap(0.08)
    c.small(f"Means of 5 seeds; each task at its own best validation epoch. Chance: {chance[0]} / {chance[1]}.")
    ends = [c.y]

    # ---- column 2: what happens
    c = Column(slide, *COLS[1], extra=extra[1])
    c.header("1. Does sharing an encoder help?")
    c.figure(f("fig2_sharing"))
    c.gap(0.12)
    c.text("**Instruments lose 0.017–0.020 with flat pooling; no genre gain holds.** A size-matched B1 pair still "
           "beats B2 (+0.011).")
    c.flex(0.34)
    c.header("2. Few genre labels")
    c.figure(f("fig3_labels"))
    c.gap(0.12)
    c.text("**Proposal not supported:** sharing does not help more when labels are scarce. "
           "**Pretraining** does (+0.037 at 3%, holds).")
    c.flex(0.34)
    c.header("3. Pooling that follows the score (B4)")
    c.figure(f("fig4_parts"))
    c.gap(0.12)
    c.text("**No cost detected against B1.** The gain needs the real parts: shuffled parts lose it, "
           "shuffled bars do not. B4 was added after the proposal.")
    ends.append(c.y)

    # ---- column 3: why, and what to do
    c = Column(slide, *COLS[2], extra=extra[2])
    c.header("4. Why does sharing cost instruments?", "Post hoc (B4 came first); B3 without pretraining")
    c.figure(f("fig5_why_a"))
    c.flex(0.2)
    c.checks([(True, "**The genre loss trains the shared encoder:** blocked, instruments recover (holds); "
                     "genre falls to 0.361."),
              (False, "**Not one layer:** the bottom-block lead is not replicated on 5 new seeds; a genre loss on "
                      "only the bottom or only the top block is enough for a cost."),
              (False, "**Part ids not shown to carry it:** without them B3 is still 0.011 below B1."),
              (False, "**Not the read-out:** per-part pooling on a frozen B3 encoder recovers nothing detectable.")])
    c.flex(0.36)
    c.takeaways([("Need top instrument tags", "train apart, or share and pool per part (B4)"),
                 ("Have few genre labels", "pretrain first; sharing then adds nothing detectable"),
                 ("Want one model for both", "B4: no cost detected on either task")])
    c.gap(0.22)
    c.small("**Limits.** One dataset; noisy genre labels; genre differences below about 0.02 are not detectable; "
            "the mechanism analysis is exploratory.", size=15.75)
    c.gap(0.22)
    c.small("**References**  [1] Zeng et al. MusicBERT. Findings of ACL-IJCNLP, 2021.  [2] Long et al. PDMX: A "
            "Large-Scale Public Domain MusicXML Dataset for Symbolic Music Processing. ICASSP, 2025.  [3] Li and Sung. "
            "Type-based mixture of experts and semi-supervised multi-task pre-training for symbolic music. Expert "
            "Systems with Applications 292, 2025.",
            "Code and all result files: github.com/Terrymx/ece661-symbolic-music-tagging-public")
    ends.append(c.y)
    return ends


def main():
    global K, TS, BOTTOM
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="35x19.69", choices=["35x19.69", "48x36"],
                    help="print size in inches: the template's 16:9 page times 3.5, or the 4:3 academic poster")
    ap.add_argument("--text-scale", type=float, default=1.3, help="with --size 48x36: text size relative to the layout")
    ap.add_argument("--template", default="")
    ap.add_argument("--native", action="store_true", help="keep the template's own page size (everything divided by 3.5)")
    ap.add_argument("--figures", default="poster/figures")
    ap.add_argument("--example", default="fig0_example_real", help="figure of the task: fig0_example_real (a PDMX test score) or fig0_example (schematic)")
    ap.add_argument("--out", default="poster/ECE661_poster_group34_draft.pptx")
    a = ap.parse_args()
    page_w, page_h = PAGE_W, PAGE_H                                 # print size in inches
    if a.size == "48x36":
        assert not a.native, "--native keeps the template's 16:9 page"
        K, TS = 48.0 / PAGE_W, a.text_scale                          # the layout is drawn in 35-inch units, then scaled
        page_w, page_h = 48.0, 36.0
        BOTTOM = page_h / K - (PAGE_H - BOTTOM)                     # same bottom margin as the 16:9 page
    if a.template:
        prs = Presentation(a.template)
        slide = prs.slides[0]
        w0, h0 = prs.slide_width, prs.slide_height
        assert len(prs.slides) == 1 and abs(w0 / h0 - PAGE_W / PAGE_H) < 1e-3, "template: one 16:9 page expected"
        kept = 0
        for sh in list(slide.shapes):
            if sh.left > 0.8 * w0 and sh.top < 0.14 * h0:           # the logo in the top right corner
                kept += 1
                continue
            rids = sh._element.xpath(".//a:blip/@r:embed")
            sh._element.getparent().remove(sh._element)
            for rid in set(rids):
                slide.part.drop_rel(rid)
        assert kept == 1, f"template: {kept} shapes kept as the logo, expected 1"
        if a.native:
            K = (w0 / 914400) / PAGE_W
        else:                                                       # enlarge the page and the logo (3.5 times at 35 in)
            f = page_w / (w0 / 914400)
            prs.slide_width, prs.slide_height = Inches(page_w), Inches(page_h)
            for sh in slide.shapes:
                sh.left, sh.top, sh.width, sh.height = (int(round(v * f)) for v in (sh.left, sh.top, sh.width, sh.height))
    else:
        assert not a.native, "--native needs --template"
        prs = Presentation()
        prs.slide_width, prs.slide_height = Inches(page_w), Emu(int(page_h * 914400))
        slide = prs.slides.add_slide(prs.slide_layouts[6])
    # dry run on a blank page: where would the columns end? Then share the free space among the flexible gaps
    probe = Presentation()
    probe.slide_width, probe.slide_height = prs.slide_width, prs.slide_height
    ends0 = build(probe.slides.add_slide(probe.slide_layouts[6]), a.figures, a.example)
    n_flex = (3, 2, 2)
    extra = tuple(max(0.0, (BOTTOM - 0.05 - e) / n) for e, n in zip(ends0, n_flex))
    ends = build(slide, a.figures, a.example, extra)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    prs.save(a.out)
    print(f"page {prs.slide_width / 914400:.3f} x {prs.slide_height / 914400:.4f} in, scale {K:.4f}, text {TS:.2f}")
    for i, y in enumerate(ends):
        print(f"column {i + 1} ends at {y * K:.2f} in (limit {BOTTOM * K:.2f}), before spreading {ends0[i] * K:.2f}"
              f"{'  <-- TOO LONG' if y > BOTTOM else ''}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
