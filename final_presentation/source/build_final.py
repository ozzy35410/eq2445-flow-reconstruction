"""EQ2445 final presentation (7 December 2026), native editable PPTX with embedded videos.

Results come from final_numbers.json, gray_baseline.json, roundtrip_states.npz (this folder) and
meeting_1124/source/slide_numbers.json. Typed by hand: dates, references, set sizes of the protocol and solver definitions.
Usage: python build_final.py OUT.pptx [--static]     (--static: poster pictures instead of videos, for the PDF)
"""
import json
import math
import os
import sys

import numpy as np
from lxml import etree

from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION, XL_MARKER_STYLE, XL_TICK_LABEL_POSITION
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, '../assets')
D = json.load(open(os.path.join(HERE, 'final_numbers.json')))
GRAY = json.load(open(os.path.join(HERE, 'gray_baseline.json')))
P = json.load(open(os.path.join(HERE, '../../meeting_1124/source/slide_numbers.json')))
R = D['recon']
TR = D['training']
NG = D['naicheng256_q4']
X2, R3, FX = D['exp2'], D['rq3'], D['naicheng_fixed_code']
ANIM = os.path.join(HERE, '../animations')
VIDEO = json.load(open(os.path.join(ANIM, 'animation_report.json')))
STATES = np.load(os.path.join(HERE, 'roundtrip_states.npz'))
M1, M2, M3 = 'Method 1 · Conditional FM', 'Method 2 · Image-to-image translation', 'Method 3 · Direct U-Net'

TEAL, INK, MUTED, RULE, PALE, WHITE = '155E75', '26313A', '5F6B74', 'D5DEE3', 'EAF3F5', 'FFFFFF'
BLUE, ORANGE, PURPLE, GREEN, GREY = '0B6E99', 'C2560C', '7A4FB5', '1E8A5A', '8A97A1'
FONT = 'Arial'
W, H = 13.333, 7.5

SUP = str.maketrans('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻')


def p10(v, digits=1):
    """2.0e-3 -> '2.0×10⁻³' (powers of ten, no e-notation)."""
    e = math.floor(math.log10(v))
    m = v/10**e
    if round(m, digits) >= 10:
        m, e = m/10, e+1
    return ('%.'+str(digits)+'f×10%s') % (m, str(e).translate(SUP))


def rgb(h):
    return RGBColor.from_string(h)


class Deck:
    def __init__(self, static=False):
        self.static = static
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.n = 0
        self.videos = []

    # ----- primitives
    def box(self, s, x, y, w, h, fill=None, line=None, lw=1.25, shape=MSO_SHAPE.RECTANGLE, dash=False, name=None):
        sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        if fill:
            sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill)
        else:
            sh.fill.background()
        if line:
            sh.line.color.rgb = rgb(line); sh.line.width = Pt(lw)
            if dash:
                sh.line.dash_style = MSO_LINE.DASH
        else:
            sh.line.fill.background()
        st = sh._element.find(qn('p:style'))
        if st is not None:
            sh._element.remove(st)
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            sh.adjustments[0] = 0.08
        if name:
            sh.name = name
        return sh

    def text(self, s, x, y, w, h, paras, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, name=None, gap=None):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tb.name = name or 'Text'
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = anchor
        paras = paras if isinstance(paras, list) else [paras]
        flat = []
        for para in paras:
            flat.extend(para.split('\n') if isinstance(para, str) else [para])
        for i, para in enumerate(flat):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            if gap:
                p.space_after = Pt(gap)
            for t, o in ([(para, {})] if isinstance(para, str) else para):
                r = p.add_run(); r.text = t
                if o.get('sub'):
                    r.font._element.set('baseline', '-25000')
                r.font.name = FONT; r.font.size = Pt(o.get('size', size))
                r.font.bold = o.get('bold', bold); r.font.italic = o.get('italic', False)
                r.font.color.rgb = rgb(o.get('color', color))
        return tb

    def arrow(self, s, x1, y1, x2, y2, color=MUTED, lw=2.0, dash=False):
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        c.line.color.rgb = rgb(color); c.line.width = Pt(lw)
        if dash:
            c.line.dash_style = MSO_LINE.DASH
        ln = c.line._get_or_add_ln()
        tail = ln.makeelement(qn('a:tailEnd'), {'type': 'triangle', 'w': 'med', 'len': 'med'})
        ln.append(tail)
        st = c._element.find(qn('p:style'))
        if st is not None:
            c._element.remove(st)
        return c

    def image(self, s, name, x, y, size, alt, caption=None, cap_size=14):
        pic = s.shapes.add_picture(os.path.join(ASSETS, name+'.png'), Inches(x), Inches(y), Inches(size), Inches(size))
        pic._element.nvPicPr.cNvPr.set('descr', alt)
        if caption:
            self.text(s, x-0.2, y+size+0.06, size+0.4, 0.55, caption, size=cap_size, color=MUTED, align=PP_ALIGN.CENTER)
        return pic

    def movie(self, s, key, x, y, w, alt):
        v = VIDEO[key]
        h = w*v['height']/v['width']
        path = os.path.join(ANIM, v['file'])
        if self.static:
            pic = s.shapes.add_picture(path.replace('.mp4', '_poster.png'), Inches(x), Inches(y), Inches(w), Inches(h))
            pic._element.nvPicPr.cNvPr.set('descr', alt)
            return h
        m = s.shapes.add_movie(path, Inches(x), Inches(y), Inches(w), Inches(h), poster_frame_image=path.replace('.mp4', '_poster.png'), mime_type='video/mp4')
        m._element.nvPicPr.cNvPr.set('descr', alt)
        m.name = 'Video '+key
        self.videos.append((m.shape_id, int(round(v['seconds']*1000))))
        return h

    def autoplay(self, s):
        """Same PowerPoint timing tree as the midterm deck: all videos start with the slide and loop."""
        if not self.videos:
            return
        for old in s._element.findall(qn('p:timing')):
            s._element.remove(old)
        ids = iter(range(1, 200))
        n = lambda: str(next(ids))
        c = '<p:cond delay="%s"/>'
        root, seq, outer, inner = n(), n(), n(), n()
        effects = ''
        for i, (sp, ms) in enumerate(self.videos):
            effects += ('<p:par><p:cTn id="%s" presetID="1" presetClass="mediacall" presetSubtype="0" fill="hold" nodeType="%s"><p:stCondLst>%s</p:stCondLst><p:childTnLst>'
                        '<p:cmd type="call" cmd="playFrom(0.0)"><p:cBhvr><p:cTn id="%s" dur="%d" fill="hold"/><p:tgtEl><p:spTgt spid="%d"/></p:tgtEl></p:cBhvr></p:cmd>'
                        '</p:childTnLst></p:cTn></p:par>') % (n(), 'afterEffect' if i == 0 else 'withEffect', c % 0, n(), ms, sp)
        media = ''.join('<p:video><p:cMediaNode vol="80000"><p:cTn id="%s" repeatCount="indefinite" fill="hold" display="0"><p:stCondLst>%s</p:stCondLst></p:cTn>'
                        '<p:tgtEl><p:spTgt spid="%d"/></p:tgtEl></p:cMediaNode></p:video>' % (n(), c % 'indefinite', sp) for sp, _ in self.videos)
        xml = ('<p:timing xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:tnLst><p:par><p:cTn id="%s" dur="indefinite" restart="never" nodeType="tmRoot">'
               '<p:childTnLst><p:seq concurrent="1" nextAc="seek"><p:cTn id="%s" dur="indefinite" nodeType="mainSeq"><p:childTnLst><p:par><p:cTn id="%s" fill="hold"><p:stCondLst>%s'
               '<p:cond evt="onBegin" delay="0"><p:tn val="%s"/></p:cond></p:stCondLst><p:childTnLst><p:par><p:cTn id="%s" fill="hold"><p:stCondLst>%s</p:stCondLst><p:childTnLst>%s'
               '</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
               '<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>%s</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>'
               ) % (root, seq, outer, c % 'indefinite', seq, inner, c % 0, effects, media)
        s._element.append(etree.fromstring(xml))
        self.videos = []

    # ----- slide frames
    def slide(self, kicker, title, source=None, notes=''):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[5])     # title only
        s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(WHITE)
        t = s.shapes.title
        t.left, t.top, t.width, t.height = Inches(0.6), Inches(0.5), Inches(12.1), Inches(0.75)
        tf = t.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run(); r.text = title
        r.font.name = FONT; r.font.size = Pt(30); r.font.bold = True; r.font.color.rgb = rgb(TEAL)
        self.text(s, 0.6, 0.22, 11, 0.28, kicker.upper(), size=12, bold=True, color=MUTED)
        self.n += 1
        if source:
            self.text(s, 0.6, 7.05, 11.2, 0.3, source, size=11, color=MUTED)
        self.text(s, 12.2, 7.05, 0.55, 0.3, str(self.n), size=12, color=MUTED, align=PP_ALIGN.RIGHT)
        s.notes_slide.notes_text_frame.text = notes
        return s

    def insight(self, s, lines, y=5.55, h=1.35, size=22):
        """Clearly visible insight panel: one paragraph per sentence."""
        self.box(s, 0.6, y, 12.13, h, fill=PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name='Insight panel')
        self.text(s, 0.85, y+0.08, 11.65, h-0.16, lines, size=size, bold=True, color=TEAL, anchor=MSO_ANCHOR.MIDDLE, gap=4,
                  name='Insight')

    def table(self, s, x, y, widths, rows, row_h=0.46, size=18, header=True, bold_col0=True, color_cells=None, align=None, fills=None):
        rowsn, cols = len(rows), len(widths)
        gf = s.shapes.add_table(rowsn, cols, Inches(x), Inches(y), Inches(sum(widths)), Inches(row_h*rowsn))
        tbl = gf.table
        tbl_pr = tbl._tbl.tblPr
        tbl_pr.set('bandRow', '0'); tbl_pr.set('firstRow', '0')
        sty = tbl_pr.find(qn('a:tableStyleId'))
        if sty is not None:
            sty.text = '{2D5ABB26-0587-4C30-8999-92F81FD0307C}'     # no style, no grid
        for j, w in enumerate(widths):
            tbl.columns[j].width = Inches(w)
        for i, row in enumerate(rows):
            tbl.rows[i].height = Inches(row_h)
            for j, val in enumerate(row):
                c = tbl.cell(i, j)
                c.margin_left = c.margin_right = Inches(0.08); c.margin_top = c.margin_bottom = Inches(0.02)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
                tf = c.text_frame
                tf.word_wrap = True
                p = tf.paragraphs[0]
                p.alignment = PP_ALIGN.LEFT if (align is None or align[j] == 'l') else PP_ALIGN.CENTER
                r = p.add_run(); r.text = str(val)
                r.font.name = FONT
                r.font.size = Pt(size)
                head = header and i == 0
                r.font.bold = head or (bold_col0 and j == 0)
                r.font.color.rgb = rgb(INK if not head else TEAL)
                if fills and (i, j) in fills:
                    c.fill.solid(); c.fill.fore_color.rgb = rgb(fills[(i, j)])
                else:
                    c.fill.background() if not head else (c.fill.solid(), setattr(c.fill.fore_color, 'rgb', rgb(PALE)))
                if color_cells and (i, j) in color_cells:
                    r.font.color.rgb = rgb(color_cells[(i, j)]); r.font.bold = True
                # thin bottom rule
                tcPr = c._tc.get_or_add_tcPr()
                ln = tcPr.makeelement(qn('a:lnB'), {'w': '9525'})
                sf = ln.makeelement(qn('a:solidFill'), {}); clr = sf.makeelement(qn('a:srgbClr'), {'val': RULE})
                sf.append(clr); ln.append(sf); tcPr.insert(0, ln)
        return gf

    def style_chart(self, chart, size=14, legend=True):
        chart.font.size = Pt(size); chart.font.name = FONT; chart.font.color.rgb = rgb(INK)
        if legend:
            chart.has_legend = True
            chart.legend.position = XL_LEGEND_POSITION.BOTTOM
            chart.legend.include_in_layout = False
            chart.legend.font.size = Pt(size)
        else:
            chart.has_legend = False

    def axis(self, ax, title=None, grid=False, size=14, fmt=None):
        ax.tick_labels.font.size = Pt(size); ax.tick_labels.font.name = FONT
        ax.format.line.color.rgb = rgb(GREY)
        ax.has_major_gridlines = grid
        if grid:
            ax.major_gridlines.format.line.color.rgb = rgb(RULE)
            ax.major_gridlines.format.line.width = Pt(0.75)
        if title:
            ax.has_title = True
            ax.axis_title.text_frame.text = title
            r = ax.axis_title.text_frame.paragraphs[0].runs[0]
            r.font.size = Pt(size); r.font.bold = False; r.font.name = FONT; r.font.color.rgb = rgb(MUTED)
        if fmt:
            ax.tick_labels.number_format = fmt
            ax.tick_labels.number_format_is_linked = False

    def series_line(self, series, color, width=2.75, dash=False, marker=True):
        series.format.line.color.rgb = rgb(color); series.format.line.width = Pt(width)
        series.smooth = False
        if dash:
            series.format.line.dash_style = MSO_LINE.DASH
        series.marker.style = XL_MARKER_STYLE.CIRCLE if marker else XL_MARKER_STYLE.NONE
        if marker:
            series.marker.size = 9
            series.marker.format.fill.solid(); series.marker.format.fill.fore_color.rgb = rgb(color)
            series.marker.format.line.color.rgb = rgb(WHITE)


def fm(v, n=1):
    return (('%.'+str(n)+'f') % v).replace('-', '−')


def sg(v, n=1):
    return (('%+.'+str(n)+'f') % v).replace('-', '−')


def main(out, static=False):
    d = Deck(static)
    sw, a128, cm1 = D['sweep'], R['A128'], R['Cm1']
    sig_idx = {s: i for i, s in enumerate(sw['sigmas'])}
    best = lambda key, s: sw[key][sig_idx[s]]

    # 1 ------------------------------------------------------------------ title
    s = d.prs.slides.add_slide(d.prs.slide_layouts[5])
    d.n += 1
    s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(WHITE)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.6), Inches(1.9), Inches(7.6), Inches(1.9)
    t.text_frame.margin_left = 0
    tf = t.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for i, line in enumerate(('Image Generation using', 'Flow Matching and', 'Original Images')):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run(); r.text = line
        r.font.name = FONT; r.font.size = Pt(40); r.font.bold = True; r.font.color.rgb = rgb(TEAL)
    d.text(s, 0.6, 1.35, 8, 0.4, 'EQ2445 · Final presentation', size=18, color=MUTED)
    d.text(s, 0.6, 4.35, 7, 0.5, 'Naicheng & Oguzhan', size=24, bold=True, color=INK)
    d.text(s, 0.6, 4.95, 7, 0.4, 'Supervisor: Prof. Markus Flierl', size=18, color=MUTED)
    d.text(s, 0.6, 5.4, 7, 0.4, '7 December 2026', size=18, color=MUTED)
    for i, (n, cap) in enumerate((('test_input', 'noisy y'), ('test_m1_mean8', 'Method 1'), ('test_direct', 'Direct U-Net'))):
        d.image(s, n, 8.7, 1.0+i*1.95, 1.75, cap)
        d.text(s, 10.6, 1.0+i*1.95+0.7, 2.2, 0.4, cap, size=16, color=MUTED)
    s.notes_slide.notes_text_frame.text = ('Title slide. One sentence: we compare three ways of reconstructing an original image from a noisy one, two of which use '
                                          'flow matching, and then ask what flow matching can do as an encoder and decoder of images.')

    # 2 ------------------------------------------------------------------ questions
    s = d.slide('Overview', 'What are we asking?', 'Example: test image, noise level σ = 0.2. Photo: Imagenette.',
                'The task: given a noisy observation y of an original photo x, how close can we come back to x? Three research questions from the kick-off plus the '
                'perfect reconstruction question you suggested. Image: one test image, church, sigma 0.2.')
    d.image(s, 'test_clean', 0.9, 1.6, 1.75, 'original test photo', 'original x', 16)
    d.image(s, 'test_input', 4.35, 1.6, 1.75, 'noisy observation, sigma 0.2', 'noisy y = x + σ·η', 16)
    d.image(s, 'test_direct', 10.35, 1.6, 1.75, 'reconstruction', 'reconstruction x̂', 16)
    d.arrow(s, 2.85, 2.47, 4.2, 2.47)
    d.text(s, 2.8, 2.0, 1.5, 0.35, 'add noise', size=15, color=MUTED, align=PP_ALIGN.CENTER)
    d.box(s, 7.0, 1.9, 2.3, 1.15, fill=PALE, line=TEAL, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    d.text(s, 7.0, 1.95, 2.3, 1.05, ['Reconstruction', '(3 methods)'], size=18, bold=True, color=TEAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    d.arrow(s, 6.35, 2.47, 6.95, 2.47)
    d.arrow(s, 9.35, 2.47, 10.2, 2.47)
    d.arrow(s, 11.2, 4.15, 1.8, 4.15, color=TEAL, dash=True)
    d.text(s, 4.6, 4.2, 5, 0.35, 'compare with the original x', size=16, color=TEAL, align=PP_ALIGN.CENTER)
    cards = [('RQ1', 'How should “close” be measured?'), ('RQ2', 'How does input noise affect the reconstruction?'),
             ('RQ3', 'Does a more accurate velocity field give better images?'), ('New', 'Perfect reconstruction: can we encode an image and get it back?')]
    for i, (k, q) in enumerate(cards):
        x = 0.6+i*3.1
        d.box(s, x, 4.75, 2.9, 1.95, fill=PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        d.text(s, x+0.2, 4.87, 2.5, 0.4, k, size=20, bold=True, color=TEAL)
        d.text(s, x+0.2, 5.35, 2.55, 1.3, q, size=17)

    # 3 ------------------------------------------------------------------ FM idea (videos)
    def concept(title, lead, left, right, notes, strip, source):
        s = d.slide('Background · Flow matching', title, source, notes)
        d.text(s, 0.6, 1.2, 12.1, 0.4, lead, size=18, bold=True)
        for x, (key, head, cap, alt) in ((0.6, left), (6.85, right)):
            d.text(s, x, 1.68, 5.9, 0.35, head, size=18, bold=True, color=TEAL)
            h = d.movie(s, key, x, 2.08, 5.3, alt)
            d.text(s, x, 2.08+h+0.06, 5.9, 0.35, cap, size=15)
        d.box(s, 0.6, 5.88, 12.13, 1.0, fill=PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        d.text(s, 0.8, 5.9, 11.75, 0.96, [[(w, {'bold': True, 'color': TEAL} if bold else {}) for w, bold in line] for line in strip], size=16, anchor=MSO_ANCHOR.MIDDLE, gap=3)
        d.autoplay(s)
    credit = 'Animations: our own Python code (AI-assisted, Claude), idea after A. R. Gosthipaty [8]. Photo: Imagenette [6]. Right: 2-D toy, not our trained model.'
    concept('Flow matching (FM): learn a velocity, then follow it', 'A generative model: it learns to turn random noise into realistic images.',
            ('A0', 'Training: learn the velocity on a straight path', 'Mix image x and noise z at a random time t; predict x − z.', 'animation of flow matching training'),
            ('D', 'Generation: follow the velocity from new noise', 'Paths can curve, because the field averages many pairs.', 'animation of generation with flow matching'),
            'Plain flow matching, no observation. Left: during training we take an image x and noise z, choose a random time t, form the point x_t on the straight path between them, '
            'and train the U-Net to predict the velocity of this pair, x minus z. Right: to generate, start from new noise and follow the predicted velocity from t = 0 to t = 1; u is the state '
            'on the way. The right animation is a 2-D toy with an exact velocity field, not our trained model.',
            [[('x ', 1), ('image    ', 0), ('z ', 1), ('noise, N(0, I)    ', 0), ('t ', 1), ('time: 0 = noise, 1 = image    ', 0), ('path ', 1), ('xₜ = (1−t)·z + t·x', 0)],
             [('v ', 1), ('velocity, predicted by the U-Net (weights θ)    ', 0), ('u ', 1), ('state while the flow runs', 0)]], credit)

    # 4 ------------------------------------------------------------------ CFM idea (videos)
    concept('Conditional flow matching (CFM): the U-Net also sees y', 'Denoising: generate a clean image that is consistent with the noisy observation y.',
            ('A', 'Training: y and σ are extra inputs of the U-Net', 'Same path and same target; only the U-Net input changes.', 'animation of conditional flow matching training'),
            ('E', 'Generation conditioned on y', 'Most samples land in the modes that explain y.', 'animation of conditional generation'),
            'Conditional flow matching: the same training, but the U-Net also receives the noisy observation y and the noise level sigma. The path and the target velocity do not change. '
            'At generation time, most samples land in the modes that explain y best; the others become much less likely. Distinguish the two noises: eta is the unwanted observation noise inside y; '
            'z is the random start that we add on purpose.',
            [[('y ', 1), ('noisy observation, y = x + σ·η    ', 0), ('σ ', 1), ('noise level    ', 0), ('η ', 1), ('observation noise (unwanted)', 0)],
             [('z ', 1), ('random start of the flow (added on purpose)    ', 0), ('v(u, t, y, σ) ', 1), ('conditional velocity', 0)]], credit)

    # 5 ------------------------------------------------------------------ FM training
    V = [('v', {'bold': True, 'color': TEAL, 'size': 20}), ('θ', {'bold': True, 'color': TEAL, 'sub': True, 'size': 20})]
    s = d.slide('Background · System diagram 1', 'Training: one update, box by box',
                'Our models: 32 images per update (8 × 4 accumulation), AdamW, learning rate 2×10⁻⁴. Method 2 replaces the start z by y + 0.1·z.',
                'System diagram of training. Boxes: path, U-Net, CFM loss. Signals: x image, z Gaussian noise, t time in [0,1], x_t point on the path, y noisy observation, '
                'sigma noise level, v_theta the predicted velocity. Plain flow matching has no y; conditional flow matching (CFM) also gives y and sigma to the U-Net, in the '
                'dashed box. Update = one optimizer step on 32 images. Epoch = one pass over all 12,994 training images. We use 30,000 updates, about 74 epochs. '
                'EMA = running average of the weights (decay 0.999), used for all final models (Experiment 5 also compares raw weights).')
    for yy, name, sub in ((1.55, 'Image x', 'original photo'), (2.6, 'Noise z', 'z ~ N(0, I)'), (3.65, 'Time t', 't ~ U(0, 1)')):
        d.box(s, 0.6, yy, 2.3, 0.85, fill=PALE, line=TEAL, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        d.text(s, 0.7, yy, 2.1, 0.85, [[(name, {})], [(sub, {'size': 14, 'bold': False, 'color': MUTED})]], size=18, bold=True, color=TEAL,
               align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        d.arrow(s, 2.9, yy+0.42, 3.5, 3.0)
    d.box(s, 3.55, 2.2, 2.75, 1.6, fill=WHITE, line=TEAL, lw=2, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    d.text(s, 3.6, 2.25, 2.65, 1.5, [[('Path', {'color': TEAL, 'bold': True, 'size': 20})],
                                     [('x', {'size': 17}), ('t', {'size': 17, 'sub': True}), (' = (1−t)·z + t·x', {'size': 17})],
                                     [('target velocity x − z', {'size': 15, 'color': MUTED})]], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, gap=4)
    d.box(s, 6.85, 2.2, 2.4, 1.6, fill=PALE, line=TEAL, lw=2, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    d.text(s, 6.9, 2.25, 2.3, 1.5, [[('U-Net ', {'bold': True, 'color': TEAL, 'size': 20})]+V, [('predicts the velocity', {'size': 16})]],
           align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, gap=4)
    d.arrow(s, 6.3, 3.0, 6.8, 3.0)
    d.box(s, 9.85, 2.2, 2.9, 1.6, fill=WHITE, line=ORANGE, lw=2, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    d.text(s, 9.9, 2.25, 2.8, 1.5, [[('CFM loss', {'bold': True, 'color': ORANGE, 'size': 20})],
                                    [('‖ ', {'size': 17}), ('v', {'size': 17}), ('θ', {'size': 17, 'sub': True}), (' − (x − z) ‖²', {'size': 17})],
                                    [('mean over the batch', {'size': 15, 'color': MUTED})]], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, gap=4)
    d.arrow(s, 9.25, 3.0, 9.8, 3.0)
    d.arrow(s, 11.3, 3.85, 11.3, 4.3, color=ORANGE)
    d.text(s, 10.2, 4.35, 2.4, 0.35, 'update the weights θ', size=15, color=ORANGE, align=PP_ALIGN.CENTER)
    d.box(s, 6.85, 4.05, 2.4, 0.5, line=MUTED, dash=True, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    d.text(s, 6.85, 4.05, 2.4, 0.5, 'y, σ (conditional)', size=15, color=MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    d.arrow(s, 8.05, 4.05, 8.05, 3.84, color=MUTED, dash=True)
    for i, (k, v) in enumerate((('Update', 'one optimizer step on %d images; we train for %s updates' % (TR['images_per_update'], format(TR['updates'], ','))),
                                ('Epoch', 'one pass over the %s training images (%s updates ≈ %d epochs)' % (format(TR['images'], ','), format(TR['updates'], ','), round(TR['epochs']))),
                                ('EMA', 'running average of the weights (%g); used for all final models' % TR['ema']),
                                ('FM / CFM', 'flow matching uses x, z, t; conditional FM also sees y and σ'))):
        x, yy = 0.6+(i % 2)*6.2, 4.85+(i//2)*1.0
        d.box(s, x, yy, 6.0, 0.9, fill=PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        d.text(s, x+0.2, yy, 1.3, 0.9, k, size=18, bold=True, color=TEAL, anchor=MSO_ANCHOR.MIDDLE)
        d.text(s, x+1.5, yy, 4.4, 0.9, v, size=15, anchor=MSO_ANCHOR.MIDDLE)

    # 6 ------------------------------------------------------------------ FM inference
    s = d.slide('Background · System diagram 2', 'Running the flow: FM decoder and FM encoder',
                'Dashed: y and σ also enter the U-Net at every step for the conditional models. The unconditional model used in Experiment 3 has no y.',
                'System diagram of running the trained flow. FM decoder: start from a code image c (or noise z) at t=0, integrate forward with the ODE solver to t=1, get x-hat. '
                'FM encoder: start from an image x at t=1 and integrate backward to t=0 with the same network; the result is the FM code image c, the same size as the image. '
                'N is the number of solver steps. NFE is the number of U-Net calls: N for Euler, 2N for midpoint, per direction. A round trip means x to c to x-hat. '
                'For the conditional models the observation y enters the U-Net at every step, here drawn dashed.')
    for yy, label, left, right, line, fill, colr, head in (
            (1.4, 'FM decoder  (t: 0 → 1)', ('recon_code', 'FM code image c'), ('recon_good', 'reconstruction x̂'), BLUE, PALE, BLUE, 'FM decoder: ODE solver'),
            (3.75, 'FM encoder  (t: 1 → 0)', ('recon_x', 'original x'), ('recon_code', 'FM code image c'), ORANGE, 'FBEDE3', ORANGE, 'FM encoder: same solver')):
        d.text(s, 0.6, yy, 6, 0.4, label, size=20, bold=True, color=colr)
        d.image(s, left[0], 0.6, yy+0.45, 1.35, left[1], left[1], 15)
        d.arrow(s, 2.05, yy+1.1, 2.7, yy+1.1)
        d.box(s, 2.75, yy+0.5, 3.75, 1.2, fill=fill, line=line, lw=2, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        d.text(s, 2.8, yy+0.5, 3.65, 1.2, [[(head, {'bold': True, 'color': colr, 'size': 18})], [('N steps with the U-Net v', {'size': 15}), ('θ', {'size': 15, 'sub': True})]],
               align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, gap=3)
        d.arrow(s, 6.55, yy+1.1, 7.15, yy+1.1)
        d.image(s, right[0], 7.2, yy+0.45, 1.35, right[1], right[1], 15)
        d.box(s, 3.4, yy+1.85, 2.45, 0.42, line=MUTED, dash=True, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        d.text(s, 3.4, yy+1.85, 2.45, 0.42, 'y, σ at every step (conditional)', size=12, color=MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        d.arrow(s, 4.6, yy+1.85, 4.6, yy+1.73, color=MUTED, dash=True)
    d.box(s, 9.1, 1.4, 3.65, 5.2, fill=PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    gl = [('Euler', 'u ← u + h·v(u, t);  1 U-Net call per step'), ('Midpoint', 'v taken at the middle of the step;  2 calls, more accurate'),
          ('RK4', '4 calls per step;  our reference solver'), ('Steps', 'E in the encoder, D in the decoder, N if equal;  h = 1/N'),
          ('NFE', 'number of U-Net calls per direction: N (Euler), 2N (midpoint), 4N (RK4)'), ('FM code image c', 'the state at t = 0;  same size as x')]
    d.text(s, 9.3, 1.55, 3.3, 5.0, [[(k+':  ', {'bold': True, 'color': TEAL}), (v, {})] for k, v in gl], size=16, gap=9)
    d.text(s, 0.6, 6.45, 8.2, 0.5, 'Round trip: x → FM encoder → c → FM decoder → x̂.', size=18, color=TEAL, bold=True)

    # 7 ------------------------------------------------------------------ set-up
    s = d.slide('Set-up', 'Three methods, one protocol', 'Data: Imagenette [6] (10 classes), '+format(TR['images'], ',')+' training images; validation and test sets of 200 images each, held out from the official training folder.',
                'Method 1: conditional flow matching, starts from Gaussian noise z. Method 2: image-to-image translation, starts from y + 0.1 z. Method 3: Direct U-Net, no flow, one call; '
                'all three networks see y and sigma. Same U-Net, 128 px, 30,000 updates, EMA weights, three seeds. The test set was used once, with a protocol frozen before scoring; every '
                'selection was made on validation images. Metrics: PSNR (pixel error), DISTS (structure and texture), LPIPS (learned perceptual distance).')
    rows = [['', M1, M2, M3],
            ['Starts from', 'noise z ~ N(0, I)', 'y + 0.1·z', 'no flow'],
            ['NFE (U-Net calls)', 'N (Euler steps)', 'N (Euler steps)', '1'],
            ['New draw for the same y', 'new sample', 'new sample', 'same output'],
            ['Point estimate in this talk', 'average of 8 (Euler 2)', 'average of 8 (Euler 2)', 'single output']]
    d.table(s, 0.6, 1.45, [2.95, 2.85, 3.7, 2.63], rows, row_h=0.54, size=16)
    d.box(s, 0.6, 4.45, 12.13, 2.3, fill=PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    d.text(s, 0.85, 4.55, 11.7, 2.1, [[('Training  ', {'bold': True, 'color': TEAL}), ('%d × %d px, U-Net with 64 base channels, %s updates, EMA weights; 3 seeds = 3 independent trainings.' % (TR['size'], TR['size'], format(TR['updates'], ',')), {})],
                                      [('Noise  ', {'bold': True, 'color': TEAL}), ('σ from 0 to 0.4; σ = 0 is a clean input, the reference ceiling.', {})],
                                      [('Protocol  ', {'bold': True, 'color': TEAL}), ('choices made on 200 validation images; 200 test images used once.', {})],
                                      [('Metrics  ', {'bold': True, 'color': TEAL}), ('PSNR (pixel error, higher is better); DISTS and LPIPS (perceptual, lower is better).', {})]], size=18, gap=5)

    # 8 ------------------------------------------------------------------ E1 problem
    s = d.slide('Experiment 1 · Problem and set-up', 'Which method brings a noisy photo closest to the original?',
                'Example: one test image, σ = 0.2. Methods 1 and 2: average of 8 outputs (Euler 8). Method 3: one pass.',
                'Problem: the methods differ in how they start the flow and how many network calls they need, so which one should we use? Set-up: 200 test images, '
                'noise levels 0.05 to 0.4, three training seeds, PSNR against the original. For the flow methods we average outputs, because a single sample has extra variance. '
                'Test set used once.')
    for i, (n, cap) in enumerate((('test_clean', 'original x'), ('test_input', 'noisy y, σ = 0.2'), ('test_m1_mean8', 'Method 1 (average of 8)'),
                                  ('test_m2_mean8', 'Method 2 (average of 8)'), ('test_direct', 'Method 3 (Direct U-Net)'))):
        d.image(s, n, 0.75+i*2.5, 1.6, 2.1, cap, cap, 15)
    d.box(s, 0.6, 4.7, 12.13, 2.0, fill=PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    d.text(s, 0.85, 4.82, 11.7, 1.8, [[('Set-up  ', {'bold': True, 'color': TEAL}), ('200 test images, σ from 0.05 to 0.4, 3 training seeds.', {})],
                                      [('Question  ', {'bold': True, 'color': TEAL}), ('Is the flow worth its extra NFE, compared with one Direct U-Net call?', {})],
                                      [('RQ2  ', {'bold': True, 'color': TEAL}), ('How does the input noise σ change the result?', {})],
                                      [('RQ1  ', {'bold': True, 'color': TEAL}), ('Do PSNR, DISTS and LPIPS agree on what is close?', {})]], size=19, gap=5)

    # 9 ------------------------------------------------------------------ E1 result accuracy
    f1 = P['f1']
    gap8 = [D['gap_avg8']['m2_avg8'][0], D['gap_avg8']['m1_avg8'][1]]
    sup = D['sigma0_supplement']
    s = d.slide('Experiment 1 · Results', 'For noisy inputs, Direct U-Net is the most accurate',
                'Test set, 200 images, mean of 3 seeds. At σ = 0 plain Method 2 (start y, 1 seed) reaches %.1f dB, above Direct (%.1f dB).' % (max(sup['plain_method2'].values()), sup['direct_seed2445']),
                'Table: test PSNR at sigma 0.2 and at sigma 0 (clean input). From sigma 0.05 to 0.4 Direct has the highest PSNR; at 0.05 the gap to Method 2 is only 0.02 dB. '
                'Important for honesty: the statement is limited to sigma >= 0.05. At sigma 0 a Method 2 that starts from y itself (supplementary model, one seed) is above Direct: '
                '68.1 dB with Euler 2 up to 71.5 dB with Euler 32, against 66.9 dB for Direct (seed 2445). The single samples are lower because of the output spread.')
    rows = [['Output', 'NFE', 'PSNR, σ = 0.2 (dB)', 'PSNR, σ = 0 (dB)'],
            ['Noisy input y', '–', fm(f1['input']['psnr_0.2']), '∞'],
            [M3, '1', fm(f1['direct']['psnr_0.2'], 2), fm(f1['direct']['psnr_0.0'], 1)],
            ['Method 2, average of 8 (Euler 2)', '16', fm(f1['m2_avg8']['psnr_0.2'], 2), fm(f1['m2_avg8']['psnr_0.0'], 1)],
            ['Method 1, average of 8 (Euler 2)', '16', fm(f1['m1_avg8']['psnr_0.2'], 2), fm(f1['m1_avg8']['psnr_0.0'], 1)],
            ['Method 2, one sample (Euler 32)', '32', fm(f1['m2_sample']['psnr_0.2'], 2), fm(f1['m2_sample']['psnr_0.0'], 1)],
            ['Method 1, one sample (Euler 32)', '32', fm(f1['m1_sample']['psnr_0.2'], 2), fm(f1['m1_sample']['psnr_0.0'], 1)]]
    d.table(s, 0.6, 1.45, [4.6, 1.4, 3.1, 2.9], rows, row_h=0.5, size=18, color_cells={(2, 2): GREEN}, align=['l', 'c', 'c', 'c'])
    ms = [f1['direct']['psnr_0.2']-f1['m2_sample']['psnr_0.2'], f1['direct']['psnr_0.2']-f1['m1_sample']['psnr_0.2']]
    d.insight(s, ['For σ = 0.05 to 0.4, Direct U-Net has the highest PSNR, with NFE = 1.',
                  'Averaged flow outputs are %.2f–%.2f dB behind; one flow sample %.1f–%.1f dB (σ = 0.2).' % (gap8[0], gap8[1], min(ms), max(ms))], y=5.25, h=1.4, size=20)

    # 10 ------------------------------------------------------------------ E1 result RQ2
    s = d.slide('Experiment 1 · Results (RQ2)', 'The noisier the input, the larger the gain', 'Test set, 200 images, mean of 3 seeds (PSNR of the output image against the original).',
                'RQ2. Grey columns: PSNR of the noisy input itself; blue, purple and green columns: the three methods. Gain of Direct over the noisy input: from +6.1 dB at sigma 0.05 to +12.4 dB at sigma 0.4. '
                'The absolute quality still falls with sigma for every method: from 38 dB to 27 dB. Averaged flow outputs lie 0.02 to 0.5 dB below Direct in this range.')
    cd = CategoryChartData()
    cd.categories = ['σ = %g' % x for x in sw['sigmas'][1:]]
    for name, key in (('noisy input y', 'input'), ('Method 1 (average of 8)', 'm1_avg8'), ('Method 2 (average of 8)', 'm2_avg8'), (M3, 'direct')):
        cd.add_series(name, [round(x, 2) for x in sw[key][1:]])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.4), Inches(8.0), Inches(4.0), cd)
    ch = gf.chart
    d.style_chart(ch, 14)
    for ser, c in zip(ch.plots[0].series, (GREY, BLUE, PURPLE, GREEN)):
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = rgb(c)
    ch.plots[0].gap_width = 50; ch.plots[0].overlap = -5
    d.axis(ch.category_axis, None); d.axis(ch.value_axis, 'PSNR (dB)', grid=True)
    ch.value_axis.minimum_scale = 0; ch.value_axis.maximum_scale = 45; ch.value_axis.major_unit = 10
    gain = [best('direct', x)-best('input', x) for x in (0.05, 0.4)]
    d.text(s, 9.0, 1.7, 3.8, 3.4, [[('Gain of Direct U-Net', {'bold': True, 'color': TEAL, 'size': 20})],
                                   [('σ = 0.05:  +%.1f dB' % gain[0], {'size': 24, 'bold': True})], [('σ = 0.4:  +%.1f dB' % gain[1], {'size': 24, 'bold': True})],
                                   [('the output itself still loses quality: %.1f → %.1f dB' % (best('direct', 0.05), best('direct', 0.4)), {'size': 17, 'color': MUTED})]], size=18, gap=8)
    d.insight(s, ['More input noise leaves more to recover: the gain grows from %.1f dB to %.1f dB,' % (gain[0], gain[1]),
                  'although the final image becomes less accurate.'], y=5.6, h=1.15, size=20)

    # 11 ------------------------------------------------------------------ RQ1
    pc = P['perceptual']
    s = d.slide('Experiment 1 · Results (RQ1)', 'The metric decides which output looks better',
                'Test set, 200 images, mean of 3 seeds. Difference: Method 2, one sample (Euler 32), minus Direct U-Net. Negative = the sample is better.',
                'RQ1. We compare one Method 2 sample (Euler 32) with the Direct U-Net output. Negative differences mean the sample is better. From sigma 0.2 to 0.4 LPIPS prefers the sample in all three '
                'seeds and DISTS prefers the direct output in all three seeds. At sigma 0.05 and 0.1 the seeds disagree on at least one of the two measures. There is no single best image: '
                'the measure decides. At 256 px DISTS flips its sign at a higher sigma (one seed).')
    cd = CategoryChartData(); cd.categories = ['σ = %g' % x for x in pc['sigmas']]
    cd.add_series('LPIPS (×10⁻³)', [round(x, 2) for x in pc['lpips']['mean']])
    cd.add_series('DISTS (×10⁻³)', [round(x, 2) for x in pc['dists']['mean']])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.4), Inches(7.8), Inches(4.0), cd)
    ch = gf.chart
    d.style_chart(ch, 14)
    for ser, c in zip(ch.plots[0].series, (PURPLE, GREEN)):
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = rgb(c)
    ch.plots[0].gap_width = 60; ch.plots[0].overlap = -5
    d.axis(ch.category_axis, None); d.axis(ch.value_axis, 'sample minus Direct (×10⁻³)', grid=True)
    ch.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    d.text(s, 8.7, 1.6, 4.1, 3.4, [[('σ = 0.2', {'bold': True, 'color': TEAL, 'size': 20})],
                                   [('LPIPS %s: sample better' % sg(pc['lpips']['mean'][2]), {'bold': True, 'color': PURPLE, 'size': 20})],
                                   [('DISTS %s: Direct better' % sg(pc['dists']['mean'][2]), {'bold': True, 'color': GREEN, 'size': 20})],
                                   [('opposite verdicts in all 3 seeds, for every σ ≥ 0.2', {'size': 17, 'color': MUTED})]], size=18, gap=10)
    d.insight(s, ['LPIPS prefers the flow sample, DISTS prefers Direct U-Net.', '“Looks better” depends on the measure, so we report both.'], y=5.6, h=1.15, size=20)

    # 12 ------------------------------------------------------------------ E2 problem
    s = d.slide('Experiment 2 · Problem and set-up', 'Do more Euler steps give a better image?',
                'Left: 2-D toy with an exact velocity field, not our model (own code, AI-assisted, after [8]). Right: one test image, Method 1, σ = 0.2, zoomed.',
                'Problem: each Euler step costs one U-Net call, so are more steps worth it? Left animation: two plausible originals; with one Euler step every draw lands on the average, with many steps the draws '
                'become plausible samples. More steps follow the exact ODE better, but a sample is not closer to the original than the average is. Set-up: Method 1, one trained model (seed 2445), sigma 0.2, 200 validation images, '
                '8 random outputs per image. The error of one output is split into the error of the average output and the spread between outputs.')
    d.movie(s, 'C', 0.6, 1.4, 8.6, 'animation: Euler steps on a two-dimensional toy')
    for i, (n, cap) in enumerate((('crop_e1', 'Euler, N = 1'), ('crop_e32', 'Euler, N = 32'))):
        d.image(s, n, 9.6+i*1.72, 1.75, 1.5, cap, cap, 15)
    d.box(s, 0.6, 4.75, 12.13, 2.05, fill=PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    d.text(s, 0.85, 4.85, 11.7, 1.85, [[('Set-up  ', {'bold': True, 'color': TEAL}), ('Method 1, σ = 0.2, 200 validation images, 8 outputs per image.', {})],
                                       [('Method  ', {'bold': True, 'color': TEAL}), ('Error of one output = error of the average output + spread between outputs.', {})],
                                       [('Question  ', {'bold': True, 'color': TEAL}), ('Does a finer solver improve the average, or only add spread?', {})]], size=20, gap=6)
    d.autoplay(s)

    # 13 ------------------------------------------------------------------ E2 result
    eul = P['euler']
    at = {v: i for i, v in enumerate(X2['steps'])}
    m2, m1 = X2['m2j'], X2['m1']
    pe = lambda t: '%+.1f [%+.1f, %+.1f]' % tuple(1e3*v for v in t)
    s = d.slide('Experiment 2 · Results', 'More steps mainly add spread, and not all of it is uncertainty',
                'Validation, 200 images, seed 2445. Left: Method 1, errors divided by the Direct U-Net MSE. LPIPS of one output; RK4 with 32 steps is the reference solver.',
                'Left: the error of one output has two parts, the error of the average output and the spread between outputs, both divided by the Direct U-Net MSE. The error of the average moves from %.2f (N = 1) to %.2f (RK4), '
                'almost flat; the spread grows from %.2f at N = 2 to %.2f. One output goes from %.2f (best, N = 2) to %.2f. Explanation: with an ideal field one Euler step from noise gives the conditional mean E[x | y]; an accurate solution '
                'gives a sample of p(x | y), whose squared error is about twice as large. This is the perception-distortion trade-off [9], reported in the same form for iterative restoration in InDI [10]. '
                'Right and bottom: two things that this explanation does not cover. First, at sigma = 0 the original is known, so any spread is an error of the learned field: one Method 2 output falls from %.1f dB (N = 8) to %.1f dB (RK4), '
                'one Method 1 output from %.1f dB (N = 64) to %.1f dB. Second, for Method 2 the perceptual metrics also get worse again: from N = 12 to RK4 LPIPS %s and DISTS %s (x 1e-3, 95 percent interval); DISTS rises from N = 8 to N = 32 in all '
                'three seeds. For Method 1 LPIPS improves up to N = 64. A likely reason is that a more accurate solver follows the errors of the learned field more closely; InDI says accumulation of errors. We did not prove the cause. '
                'We used deterministic ODE solvers only, no stochastic sampler, and no FID.' % (
                    eul[0]['centre'], eul[-1]['centre'], eul[1]['spread'], eul[-1]['spread'], eul[1]['single'], eul[-1]['single'],
                    m2['psnr_sigma0'][at['e8']], m2['psnr_sigma0'][at['rk4_32']], m1['psnr_sigma0'][at['e64']], m1['psnr_sigma0'][at['rk4_32']],
                    pe(m2['e12_to_rk4_lpips']), pe(m2['e12_to_rk4_dists'])))
    d.text(s, 0.6, 1.3, 6.0, 0.35, 'Error of one output, σ = 0.2 (Method 1)', size=17, bold=True, color=TEAL)
    cd = CategoryChartData()
    cd.categories = [str(e['N']) if e['N'] != 'rk4' else 'RK4' for e in eul]
    cd.add_series('error of the average output', [round(e['centre'], 3) for e in eul])
    cd.add_series('spread between outputs', [round(e['spread'], 3) for e in eul])
    ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_STACKED, Inches(0.6), Inches(1.65), Inches(5.95), Inches(3.2), cd).chart
    d.style_chart(ch, 14)
    for ser, c in zip(ch.plots[0].series, (BLUE, ORANGE)):
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = rgb(c)
    ch.plots[0].gap_width = 45
    d.axis(ch.category_axis, 'Euler steps N'); d.axis(ch.value_axis, 'error ÷ Direct error', grid=True)
    ch.value_axis.maximum_scale = 2.5; ch.value_axis.minimum_scale = 0; ch.value_axis.major_unit = 0.5
    d.text(s, 6.8, 1.3, 6.0, 0.35, 'LPIPS of one output, σ = 0.2 (lower is better)', size=17, bold=True, color=TEAL)
    cd = CategoryChartData(); cd.categories = [v[1:] if v[0] == 'e' else 'RK4' for v in X2['steps']]
    cd.add_series('Method 1', [round(1e3*v, 2) for v in m1['lpips']])
    cd.add_series('Method 2', [round(1e3*v, 2) for v in m2['lpips']])
    ch = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(6.8), Inches(1.65), Inches(5.93), Inches(3.2), cd).chart
    d.style_chart(ch, 14)
    for ser, c in zip(ch.plots[0].series, (BLUE, PURPLE)):
        d.series_line(ser, c)
    d.axis(ch.category_axis, 'Euler steps N'); d.axis(ch.value_axis, 'LPIPS (×10⁻³)', grid=True)
    ch.value_axis.minimum_scale = 35; ch.value_axis.maximum_scale = 55; ch.value_axis.major_unit = 5
    best12 = min(range(len(X2['steps'])), key=lambda i: m2['lpips'][i])
    assert X2['steps'][best12] == 'e12' and m2['e12_to_rk4_lpips'][1] > 0
    d.text(s, 0.6, 4.98, 12.13, 0.4, [[('σ = 0 (x is known), one output of Method 2:  ', {'bold': True, 'color': TEAL}),
                                       ('%.1f dB at N = 8, %.1f dB with RK4: this spread is model error.' % (m2['psnr_sigma0'][at['e8']], m2['psnr_sigma0'][at['rk4_32']]), {})]], size=17)
    d.insight(s, ['The average stays, the spread grows: a better solver samples, it does not get closer [9, 10].',
                  'But at σ = 0 the spread is model error, and Method 2’s LPIPS rises again after N = 12.'], y=5.55, h=1.25, size=19)

    # 14 ------------------------------------------------------------------ perfect reconstruction problem
    s = d.slide('Experiment 3 · Problem and set-up', 'Perfect reconstruction: do we get the image back?',
                'Animation: real states of our 64 px unconditional model (10k updates), one validation image [6]; own code, AI-assisted. Code image: values −3 to 3.',
                'The experiment you suggested: take the original image x, run the FM encoder, take the FM code image c, run the FM decoder, and measure the error between x and x-hat. Nothing is quantised and no noise is added. '
                'The animation shows real intermediate states of an unconditional model at 64 px: top midpoint with 64 steps on each side, bottom Euler with 4 steps on each side. Both encode x to a noise-like code c, where faint edges of the '
                'image stay visible; only the fine solver comes back. The measurements on the next slides use the unconditional 128 px model (30,000 updates, EMA, one seed) and 100 validation images; '
                'E and D run over 1, 2, 4, ..., 128 for Euler and midpoint. MSE in units [-1, 1].')
    d.movie(s, 'F', 0.6, 1.3, 8.75, 'animation: encoder and decoder round trip with 64 midpoint steps and with 4 Euler steps')
    d.box(s, 9.6, 1.35, 3.13, 4.05, fill=PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    d.text(s, 9.78, 1.5, 2.8, 3.8, [[('1  ', {'bold': True, 'color': TEAL}), ('Is the MSE between x and x̂ really zero?', {})],
                                    [('2  ', {'bold': True, 'color': TEAL}), ('Does it grow with fewer ODE steps?', {})],
                                    [('3  ', {'bold': True, 'color': TEAL}), ('What if FM encoder and FM decoder use different numbers of steps?', {})]], size=20, gap=14)
    d.box(s, 0.6, 5.65, 12.13, 1.2, fill=PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    d.text(s, 0.85, 5.7, 11.7, 1.1, [[('Set-up  ', {'bold': True, 'color': TEAL}), ('unconditional FM at %d px (no y, no added noise), %s updates, 100 validation images;' % (TR['size'], format(TR['updates'], ',')), {})],
                                     'encoder steps E and decoder steps D in {1, 2, 4, …, 128}; Euler and midpoint.'], size=19, gap=3, anchor=MSO_ANCHOR.MIDDLE)
    d.autoplay(s)

    # 15 ------------------------------------------------------------------ PR result 1
    drop_mid = min(a128['drop_share']['midpoint'][4:]); drop_eul = min(a128['drop_share']['euler'][4:])
    bad = [a128['euler']['mse'][R['steps'].index(n)] for n in (4, 8, 16)]
    s = d.slide('Experiment 3 · Results: equal steps', 'Not zero, but more steps make it very small', '100 validation images, 128 px, unconditional FM; E = D = N; mean MSE in [−1, 1]. Dashed: each image replaced by its mean gray value.',
                'Mean MSE against the number of steps N, equal in FM encoder and FM decoder. Question 1: the MSE was never exactly zero in our runs (no image was bit-identical in floating point). '
                'Question 2: it falls with N, steeply for midpoint. With Euler at 4 to 16 steps the MSE is %s to %s, which is close to the MSE of replacing the image by its mean gray value (%s): no reconstruction. '
                'At 128 steps per side Euler leaves %s (%.1f dB) and midpoint %s (%.1f dB); there %d of 100 images are exact in 8 bits. From N = 16 on, doubling N lowers the error for at least %d percent of the images. '
                'Back-up for questions: FP32 and FP64 give the same numbers to three digits, so this is solver error, not rounding. A reversible two-state Heun solver brings the round trip down to %s MSE (FP32, N = 1), '
                '20 of 20 images exact in 8 bits, but then the code is two images. More training makes the few-step round trip worse: midpoint N = 8 goes from %.3f (2k updates) to %.3f (30k), one seed. '
                'Means are driven by a few difficult images.' % (
                    fm(min(bad), 2), fm(max(bad), 2), fm(GRAY['mean'], 2), p10(a128['euler']['mse'][-1]), a128['euler']['psnr'][-1], p10(a128['midpoint']['mse'][-1]), a128['midpoint']['psnr'][-1],
                    a128['exact8_images'], int(round(100*min(drop_mid, drop_eul))), p10(R['reversible']['1']['mse']),
                    R['updates']['2000']['midpoint']['8'], R['updates']['30000']['midpoint']['8']))
    cd = CategoryChartData(); cd.categories = [str(n) for n in R['steps']]
    lg = lambda v: round(math.log10(v), 3)
    cd.add_series('Euler', [lg(v) for v in a128['euler']['mse']])
    cd.add_series('midpoint', [lg(v) for v in a128['midpoint']['mse']])
    cd.add_series('gray image', [lg(GRAY['mean'])]*len(R['steps']))
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.6), Inches(1.35), Inches(7.8), Inches(4.15), cd)
    ch = gf.chart
    d.style_chart(ch, 14)
    ser_list = list(ch.plots[0].series)
    d.series_line(ser_list[0], ORANGE); d.series_line(ser_list[1], BLUE); d.series_line(ser_list[2], GREY, width=2, dash=True, marker=False)
    d.axis(ch.category_axis, 'steps N = E = D'); d.axis(ch.value_axis, 'MSE (log scale, lower is better)', grid=True, fmt='"10^"0;"10^-"0;"1"')
    ch.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    ch.value_axis.minimum_scale = -7; ch.value_axis.maximum_scale = 0; ch.value_axis.major_unit = 1
    for si, col, txt in ((0, ORANGE, p10(a128['euler']['mse'][-1])), (1, BLUE, p10(a128['midpoint']['mse'][-1]))):
        dl = ser_list[si].points[len(R['steps'])-1].data_label
        dl.has_text_frame = True
        dl.position = XL_LABEL_POSITION.ABOVE if si == 0 else XL_LABEL_POSITION.BELOW
        dl.text_frame.text = txt
        rr = dl.text_frame.paragraphs[0].runs[0]
        rr.font.size = Pt(14); rr.font.bold = True; rr.font.color.rgb = rgb(col)
    d.text(s, 8.7, 1.5, 4.1, 3.9, [[('At N = 128 (each side)', {'bold': True, 'color': TEAL, 'size': 20})],
                                   [('Euler: %s (%.1f dB)' % (p10(a128['euler']['mse'][-1]), a128['euler']['psnr'][-1]), {'size': 18, 'bold': True, 'color': ORANGE})],
                                   [('midpoint: %s (%.1f dB)' % (p10(a128['midpoint']['mse'][-1]), a128['midpoint']['psnr'][-1]), {'size': 18, 'bold': True, 'color': BLUE})],
                                   [('midpoint: %d of 100 images identical in 8 bits' % a128['exact8_images'], {'size': 17})],
                                   [('With y (Method 1), midpoint, N = 128: %s for y = x, %s for σ = 0.2' % (p10(R['Bm1']['midpoint']['mse'][-1]), p10(cm1['midpoint']['mse'][-1])), {'size': 17})],
                                   [('Euler with 4–16 steps: MSE %s–%s, about a gray image (%s)' % (fm(min(bad), 2), fm(max(bad), 2), fm(GRAY['mean'], 2)), {'size': 17})]], size=18, gap=8)
    d.insight(s, ['1 · The MSE was never exactly zero, but with midpoint it becomes tiny.',
                  '2 · Fewer steps, larger MSE: from N = 16 on, doubling N lowers it for ≥ %d%% of the images.' % int(round(100*min(drop_mid, drop_eul)))],
              y=5.65, h=1.15, size=20)

    # 16 ------------------------------------------------------------------ PR result 2
    s = d.slide('Experiment 3 · Results: unequal steps', 'Strongly unequal steps waste the budget', 'Mean MSE, 100 validation images, midpoint, 128 px, unconditional FM. Only powers of two were tested.',
                'Question 3. Mean MSE for FM encoder steps E (rows) and FM decoder steps D (columns). The coarser side sets the error: in the first row and the first column, the error hardly changes when the other '
                'side gets finer. For about the same total number of steps (136 against 128) a strongly unequal split is far worse than an even split: E = 8, D = 128 has %s times the MSE of 64/64, '
                'E = 128, D = 8 has %s times (geometric mean per image; 95 percent intervals %s to %s, %s to %s; worse for all 100 images). Nuances for questions: a 2:1 ratio is not a general rule. 64/128 has %.1f times the MSE of 64/64 here, but %.1f times (so it is better) for Method 1 with y and sigma = 0.2. Over all six models a 16:1 split is %.0f to %s times worse with midpoint and %.1f to %.0f times with Euler.' % (
                    format(int(round(a128['unequal_8_128_vs_64']['ratio'], -2)), ','), format(int(round(a128['unequal_128_8_vs_64']['ratio'], -2)), ','),
                    format(int(round(a128['unequal_8_128_vs_64']['lo'], -2)), ','), format(int(round(a128['unequal_8_128_vs_64']['hi'], -2)), ','),
                    format(int(round(a128['unequal_128_8_vs_64']['lo'], -2)), ','), format(int(round(a128['unequal_128_8_vs_64']['hi'], -2)), ','),
                    R['two_to_one']['grid_A_128']['midpoint'], R['two_to_one']['grid_C_m1_128']['midpoint'], R['sixteen_to_one']['midpoint'][0],
                    format(int(round(R['sixteen_to_one']['midpoint'][1], -2)), ','), R['sixteen_to_one']['euler'][0], R['sixteen_to_one']['euler'][1]))
    sel = [4, 16, 64, 128]
    idx = {n: R['steps'].index(n) for n in sel}
    M = a128['matrix_midpoint']
    rows = [['FM enc. E \\ dec. D']+['%d' % n for n in sel]]+[['%d' % e]+[p10(M[idx[e]][idx[dd]]) for dd in sel] for e in sel]
    fills, cols = {}, {}
    lo = math.log10(min(M[idx[e]][idx[dd]] for e in sel for dd in sel)); hi = math.log10(max(M[idx[e]][idx[dd]] for e in sel for dd in sel))
    for i, e in enumerate(sel):
        for j, dd in enumerate(sel):
            f = (math.log10(M[idx[e]][idx[dd]])-lo)/(hi-lo)
            base, dark = (255, 243, 235), (194, 86, 12)
            c = tuple(int(base[k]+(dark[k]-base[k])*f) for k in range(3))
            fills[(i+1, j+1)] = '%02X%02X%02X' % c
            if f > 0.55:
                cols[(i+1, j+1)] = WHITE
    d.table(s, 0.6, 1.6, [2.3]+[1.55]*4, rows, row_h=0.65, size=18, fills=fills, color_cells=cols, align=['c']*5)
    d.text(s, 0.6, 5.0, 7, 0.4, 'mean MSE · darker = larger error', size=14, color=MUTED)
    u1, u2 = a128['unequal_8_128_vs_64'], a128['unequal_128_8_vs_64']
    k = lambda v: format(int(round(v, -2)), ',')
    d.text(s, 9.4, 1.6, 3.4, 3.6, [[('Unequal split, similar budget', {'bold': True, 'color': TEAL, 'size': 20})],
                                   [('E = 8, D = 128', {'bold': True, 'size': 18})], [('≈ %s× the MSE of 64/64' % format(int(round(u1['ratio'], -2)), ','), {'size': 18, 'color': ORANGE, 'bold': True})],
                                   [('E = 128, D = 8', {'bold': True, 'size': 18})], [('≈ %s× the MSE of 64/64' % format(int(round(u2['ratio'], -2)), ','), {'size': 18, 'color': ORANGE, 'bold': True})],
                                   [('geometric mean per image; 136 steps against 128; worse for all 100 images', {'size': 16, 'color': MUTED})]], size=18, gap=6)
    d.insight(s, ['3 · The coarser side sets the error: a fine decoder cannot rescue a coarse encoder.',
                  'At a similar budget, a 16:1 split has %s–%s times the MSE of an even split.' % (k(u2['ratio']), k(u1['ratio']))], y=5.55, h=1.2, size=20)

    # 17 ------------------------------------------------------------------ code quantisation problem
    s = d.slide('Experiment 4 · Problem and set-up', 'Can a low-precision FM code replace the photo?', 'Conditional FM, Method 1, σ = 0.2. Example: validation image. 256 px: separately trained model, 200 validation images, midpoint with 128 steps per side.',
                'The FM code image c is the FM encoder output for x with y as condition. If we quantise it to b bits per value we get a coarse description of the image. '
                'Two baselines need no flow: quantise the residual x minus y and add it back to y, or quantise x directly and ignore y. Method 1 at 128 px, 100 validation images, midpoint 64 steps, '
                'uniform quantiser, ranges from 100 training images. Not a bitrate claim, because y is shared and there is no entropy coding. At 8 bits the FM code is limited by the solver '
                'round trip (about 66 dB) rather than by the quantiser.')
    d.image(s, 'recon_x', 0.6, 1.45, 1.75, 'original x', 'original x', 15)
    d.arrow(s, 2.45, 2.3, 3.25, 2.3, color=ORANGE)
    d.text(s, 2.4, 1.6, 0.95, 0.6, 'FM encoder\nwith y, σ', size=13, color=ORANGE, align=PP_ALIGN.CENTER)
    d.image(s, 'c_code', 3.35, 1.45, 1.75, 'FM code image c for this photo', 'FM code image c', 15)
    d.arrow(s, 5.2, 2.3, 5.75, 2.3)
    d.box(s, 5.8, 1.75, 2.2, 1.15, fill=PALE, line=TEAL, lw=2, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    d.text(s, 5.8, 1.75, 2.2, 1.15, [[('Quantise c', {'bold': True, 'color': TEAL, 'size': 18})], [('4 / 6 / 8 bits per value', {'size': 15})]], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    d.arrow(s, 8.05, 2.3, 8.6, 2.3)
    d.box(s, 8.65, 1.75, 2.0, 1.15, fill=PALE, line=BLUE, lw=2, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    d.text(s, 8.65, 1.75, 2.0, 1.15, [[('FM decoder', {'bold': True, 'color': BLUE, 'size': 18})], [('with the same y, σ', {'size': 15})]], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    d.arrow(s, 10.7, 2.3, 11.25, 2.3)
    d.text(s, 11.3, 1.95, 1.2, 0.7, 'x̂', size=28, bold=True, color=TEAL)
    d.box(s, 0.6, 4.0, 12.13, 2.85, fill=PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    d.text(s, 0.85, 4.08, 11.7, 2.7, [[('Baselines (no flow, NFE = 0)  ', {'bold': True, 'color': TEAL}), ('residual: x̂ = y + Q(x − y);   direct: x̂ = Q(x), without y.', {})],
                                      [('Set-up  ', {'bold': True, 'color': TEAL}), ('Method 1 at 128 px, 100 validation images, σ from 0.05 to 0.4, 4 / 6 / 8 bits.', {})],
                                      [('Question  ', {'bold': True, 'color': TEAL}), ('Is the FM code image a better description of x than both baselines, at the same bits?', {})],
                                      [('Note  ', {'bold': True, 'color': TEAL}), ('Q: uniform quantiser with b bits per value; y known on both sides; no entropy coding, so no bitrate claim.', {'color': MUTED})],
                                      [('At 256 px (σ = 0.2, 4 bits): ', {'bold': True, 'color': TEAL}), ('code %s, residual %s, direct %s; code beats the residual on %d of %d.' % (p10(NG['mse']['FM_r']), p10(NG['mse']['residual_x_minus_y']), p10(NG['mse']['identity_x']), NG['wins_vs_residual'], NG['n']), {})]], size=18, gap=5)

    # 18 ------------------------------------------------------------------ code quantisation result
    bt = R['bits']
    keys = ('0.05', '0.1', '0.2', '0.3', '0.4')
    val = lambda k, rep, b='4': bt[k][rep][b]
    s = d.slide('Experiment 4 · Results', 'The FM code image can win, but not always', 'Validation images (100), Method 1 at 128 px, midpoint with 64 steps per side (NFE 128 + 128), 4 bits per value; PSNR against x.',
                'Bars at 4 bits per value: FM code image, residual, and direct quantisation of x. At sigma 0.05 the residual wins (%.1f against %.1f dB), at 0.1 the two are nearly equal. At sigma 0.2 and 0.3 the code is the best of the three. '
                'At sigma 0.4 the code (%.1f dB) is not better than quantising x directly (%.1f dB), which does not even use y. So comparing only with the residual would overstate the code, because the residual gets bad when y is noisy. '
                'At 6 bits the code is best at every sigma. At 8 bits quantising x directly is exact, because x is an 8-bit image. The code costs 256 U-Net calls in total, the baselines none. '
                'At 256 px (separately trained model), sigma 0.2, 4 bits, midpoint 128: the code beats the residual on %d and direct quantisation on %d of %d images.' % (
                    val('0.05', 'residual'), val('0.05', 'code'), val('0.4', 'code'), val('0.4', 'x'), NG['wins_vs_residual'], NG['wins_vs_x'], NG['n']))
    cd = CategoryChartData(); cd.categories = ['σ = '+k_ for k_ in keys]
    for name, rep_ in (('FM code image c', 'code'), ('residual x − y', 'residual'), ('x directly (no y)', 'x')):
        cd.add_series(name, [round(val(k_, rep_), 1) for k_ in keys])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.35), Inches(8.2), Inches(4.1), cd)
    ch = gf.chart
    d.style_chart(ch, 14)
    for ser, c in zip(ch.plots[0].series, (BLUE, ORANGE, GREY)):
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = rgb(c)
    ch.plots[0].gap_width = 45; ch.plots[0].overlap = -5
    ch.plots[0].has_data_labels = True
    dl = ch.plots[0].data_labels
    dl.number_format = '0.0'; dl.number_format_is_linked = False; dl.position = XL_LABEL_POSITION.OUTSIDE_END; dl.font.size = Pt(12)
    d.axis(ch.category_axis, None); d.axis(ch.value_axis, 'PSNR (dB), 4 bits per value', grid=True)
    ch.value_axis.minimum_scale = 0; ch.value_axis.maximum_scale = 60; ch.value_axis.major_unit = 10
    best_base = lambda k_: max(val(k_, 'residual'), val(k_, 'x'))
    adv = {k_: val(k_, 'code')-best_base(k_) for k_ in keys}
    d.text(s, 9.1, 1.45, 3.7, 3.9, [[('FM code against the best baseline (4 bits)', {'bold': True, 'color': TEAL, 'size': 19})]]+
           [[('σ = %s:  %s dB' % (k_, sg(adv[k_]) if abs(adv[k_]) >= 0.05 else '±0.0'), {'bold': True, 'size': 19, 'color': BLUE if adv[k_] > 0.1 else (ORANGE if adv[k_] < -0.1 else INK)})] for k_ in keys]+
           [[('6 bits: code best at every σ', {'size': 16, 'color': MUTED})], [('8 bits: x directly is exact (8-bit image)', {'size': 16, 'color': MUTED})]], size=18, gap=5)
    assert adv['0.2'] > 0.1 and adv['0.3'] > 0.1 and adv['0.05'] < -0.1 and abs(adv['0.4']) < 0.1
    assert all(val(k_, 'code', '6') > max(val(k_, 'residual', '6'), val(k_, 'x', '6')) for k_ in keys)
    d.insight(s, ['4 bits: the FM code image is best only for σ = 0.2 and 0.3. 6 bits: best at every σ.',
                  'It costs NFE = 256 in total; both baselines need no network call at all.'], y=5.6, h=1.2, size=20)

    # 19 ------------------------------------------------------------------ RQ3 problem
    s = d.slide('Experiment 5 · Problem and set-up (RQ3)', 'Does a more accurate velocity field give better images?',
                'Images: our 64 px unconditional model at t = 0.5, one validation image [6] (illustration). The measurements use Method 1 at 128 px, validation set.',
                'RQ3. The images show the problem: at a point x_t on the path the U-Net predicts a velocity; the target for this pair is x minus z. The squared difference is what the CFM loss averages (%.2f for this image, illustration with the 64 px model). Part of it cannot be removed, because many pairs share the same x_t; that part is the same for all models. '
                'For the experiment we use %d checkpoints from %d Method 1 trainings at 128 px, which differ in the number of training images (2,000 or %s), width (32 or 64 base channels), training length, EMA and seed. For each we measure the CFM loss on one fixed set '
                'of samples (x, y, z, t), shared by all models, and the PSNR of the reconstruction (Euler 8, average of 4, sigma 0.2). Identity check: the one-step Euler error equals the CFM loss at t = 0 within %.2f percent.' % (
                    float(STATES['v_mse']), R3['points'], R3['runs'], format(TR['images'], ','), 100*P['d3']['max_rel_identity_gap']))
    for i, (n, cap) in enumerate((('v_xt', 'point xₜ on the path'), ('v_pred', 'U-Net output v'), ('v_target', 'target velocity x − z'), ('v_error', 'difference v − (x − z)'))):
        d.image(s, n, 0.9+i*3.15, 1.45, 2.0, cap, cap, 16)
    for i, sign in enumerate(('→', '−', '=')):
        d.text(s, 2.95+i*3.15, 2.2, 1.05, 0.5, sign, size=30, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
    d.box(s, 0.6, 4.2, 12.13, 2.6, fill=PALE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    d.text(s, 0.85, 4.3, 11.7, 2.4, [[('Set-up  ', {'bold': True, 'color': TEAL}), ('%d checkpoints from %d Method 1 trainings: 2,000 or %s images, half or full width, 1k–30k updates, 3 seeds.' % (R3['points'], R3['runs'], format(TR['images'], ',')), {})],
                                     [('Measure  ', {'bold': True, 'color': TEAL}), ('CFM loss on fixed samples, the same for all checkpoints; loss differences = differences in velocity error.', {})],
                                     [('Outcome  ', {'bold': True, 'color': TEAL}), ('PSNR of the reconstruction (Euler 8, average of 4 outputs, σ = 0.2).', {})],
                                     [('Question  ', {'bold': True, 'color': TEAL}), ('Do checkpoints with a lower velocity error reconstruct better?', {})]], size=18, gap=6)

    # 20 ------------------------------------------------------------------ RQ3 result
    fa, fn = R3['all'], R3['near']
    s = d.slide('Experiment 5 · Results (RQ3)', 'Lower velocity error goes with higher PSNR',
                'Validation, Method 1, 128 px, σ = 0.2, Euler 8 (average of 4 outputs). %d checkpoints from %d trainings. Least-squares fit.' % (R3['points'], R3['runs']),
                'Scatter of the CFM loss on fixed samples against PSNR, with a least-squares line. %d points, but they are checkpoints of only %d trainings (main run, 2,000 images, half width, two more seeds), so they are not independent and we give '
                'no significance test. Rank correlation %.3f; line PSNR = %.2f - %.1f L with R2 = %.3f over L = %.3f to %.3f. A loss lower by 0.01 goes with %.2f dB over the whole range. The relation is steeper near our final models: '
                'for L < %.3f (%d points) it is %.2f dB per 0.01, with R2 = %.2f. Do not extrapolate below the observed range. The loss contains a part that no network can remove, so only loss differences are velocity-error differences. '
                'Seed-to-seed spread of the loss at 30k updates: %.1f percent. Correlation, not a proof of cause.' % (
                    R3['points'], R3['runs'], R3['spearman'], fa['intercept'], -fa['slope'], fa['r2'], R3['loss_range'][0], R3['loss_range'][1], -0.01*fa['slope'],
                    R3['near_limit'], fn['n'], -0.01*fn['slope'], fn['r2'], 100*P['d3']['seed_rel_sd']))
    xd = XyChartData()
    groups = [('main training', 'checkpoints', BLUE), ('EMA', 'EMA', ORANGE), ('2,000 images', '2k images', PURPLE), ('half width', 'half width', GREEN), ('other seeds', 'other seeds', GREY)]
    for name, key, c in groups:
        se = xd.add_series(name)
        for pnt in P['d3']['points']:
            if pnt['group'] == key:
                se.add_data_point(round(pnt['loss'], 5), round(pnt['psnr'], 3))
    se = xd.add_series('linear fit')
    for L_ in R3['loss_range']:
        se.add_data_point(round(L_, 5), round(fa['intercept']+fa['slope']*L_, 4))
    ch = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER, Inches(0.6), Inches(1.35), Inches(7.8), Inches(4.1), xd).chart
    d.style_chart(ch, 14)
    sers = list(ch.plots[0].series)
    for ser, (name, key, c) in zip(sers, groups):
        ser.format.line.fill.background()
        ser.marker.style = XL_MARKER_STYLE.CIRCLE; ser.marker.size = 10
        ser.marker.format.fill.solid(); ser.marker.format.fill.fore_color.rgb = rgb(c)
        ser.marker.format.line.color.rgb = rgb(WHITE)
    sers[-1].marker.style = XL_MARKER_STYLE.NONE
    sers[-1].format.line.color.rgb = rgb(INK); sers[-1].format.line.width = Pt(2)
    d.axis(ch.category_axis, 'CFM loss L on fixed samples', grid=True); d.axis(ch.value_axis, 'PSNR (dB)', grid=True)
    ch.value_axis.minimum_scale = 25; ch.value_axis.maximum_scale = 31; ch.value_axis.major_unit = 1
    ch.category_axis.minimum_scale = 0.04; ch.category_axis.maximum_scale = 0.12; ch.category_axis.major_unit = 0.02
    d.text(s, 8.7, 1.45, 4.1, 4.0, [[('Rank correlation', {'bold': True, 'color': TEAL, 'size': 20})], [(sg(R3['spearman'], 3), {'size': 36, 'bold': True, 'color': BLUE})],
                                    [('Linear fit', {'bold': True, 'color': TEAL, 'size': 20})],
                                    [('PSNR ≈ %.2f − %.1f · L' % (fa['intercept'], -fa['slope']), {'size': 20, 'bold': True})],
                                    [('R² = %.3f' % fa['r2'], {'size': 20, 'bold': True})],
                                    [('%.2f dB per 0.01 of loss over the whole range; %.2f dB near the final models (L < %.3f, R² = %.2f)' % (
                                        -0.01*fa['slope'], -0.01*fn['slope'], R3['near_limit'], fn['r2']), {'size': 17, 'color': MUTED})]], size=18, gap=5)
    d.insight(s, ['%d checkpoints from %d trainings: lower velocity error goes with higher PSNR,' % (R3['points'], R3['runs']),
                  'about %.1f dB per 0.01 of CFM loss. A correlation, not a proof of cause.' % (-0.01*fa['slope'])], y=5.65, h=1.15, size=20)

    # 21 ------------------------------------------------------------------ conclusions 1
    s = d.slide('Conclusions 1 / 2', 'Research questions and what we learned', 'Test = 200 held-out images, used once (21–22 November 2026). Validation = 200 images.',
                'Systematic summary of the research questions. RQ1: no single measure decides. RQ2: the gain over the noisy input grows with noise. RQ3: a lower velocity error goes with a higher PSNR, a correlation over 21 checkpoints from 5 trainings. '
                'Steps: more Euler steps mainly add spread. Method: Direct U-Net is the most accurate and cheapest for sigma 0.05 to 0.4; at sigma 0 Method 2 that starts from y itself is above it (one seed).')
    rows = [['Question', 'What we learned', 'Evidence'],
            ['RQ1 · How should “close” be measured?', 'No single answer: LPIPS prefers a flow sample, DISTS prefers Direct U-Net (σ ≥ 0.2).', 'Exp. 1, test'],
            ['RQ2 · How does input noise affect the result?', 'The gain over y grows from %s to %s dB (σ = 0.05 → 0.4), but the image gets less accurate.' % (fm(gain[0]), fm(gain[1])), 'Exp. 1, test'],
            ['RQ3 · Does a better velocity field help?', 'They go together: rank correlation %s between CFM loss and PSNR, about %.1f dB per 0.01.' % (sg(R3['spearman'], 2), -0.01*R3['all']['slope']), 'Exp. 5, validation'],
            ['Which method is closest to x?', 'Direct U-Net with NFE = 1 (σ = 0.05–0.4); averaged flow outputs are %.2f–%.2f dB behind.' % tuple(gap8), 'Exp. 1, test'],
            ['Do more Euler steps help?', 'They mainly add spread; one output is best at N = 2. At σ = 0 the spread is model error.', 'Exp. 2, validation']]
    d.table(s, 0.6, 1.5, [3.7, 6.4, 2.0], rows, row_h=0.8, size=17)
    d.text(s, 0.6, 6.5, 12.1, 0.4, 'Limits: Imagenette, 128 px (256 px check), one small U-Net, 3 training seeds.', size=15, color=MUTED)

    # 22 ------------------------------------------------------------------ conclusions 2
    s = d.slide('Conclusions 2 / 2', 'Flow matching as encoder and decoder', 'Validation images: 100 (perfect reconstruction and codes). Unconditional model: one training seed.',
                'Systematic summary of the perfect reconstruction experiment and the code experiment. One: not zero in any of our runs, but tiny with midpoint. Two: yes, the MSE grows with fewer steps. Three: the coarser side sets the error; '
                'strongly unequal splits are much worse; a 2:1 ratio has no general rule. If a question comes: a reversible two-state solver reaches rounding level, but its code is two images.')
    rows = [['Question', 'What we learned'],
            ['1 · Is the round-trip MSE really zero?', 'Never in our runs. At N = 128: %s (Euler), %s (midpoint, %d of 100 images identical in 8 bits).' % (p10(a128['euler']['mse'][-1]), p10(a128['midpoint']['mse'][-1]), a128['exact8_images'])],
            ['2 · Does it grow with fewer steps?', 'Yes. From N = 16 on, doubling the steps lowers it for ≥ %d%% of the images; Euler with 4–16 steps is about as bad as a gray image.' % int(round(100*min(drop_mid, drop_eul)))],
            ['3 · Different steps in encoder and decoder?', 'The coarser side sets the error. A 16:1 split is %s–%s times worse than an even split (midpoint).' % (k(u2['ratio']), k(u1['ratio']))],
            ['Is the FM code image a good description of x?', 'It depends on the bits: best at every σ with 6 bits, only for σ = 0.2 and 0.3 with 4 bits; with 8 bits x itself is exact.']]
    d.table(s, 0.6, 1.5, [4.1, 8.0], rows, row_h=0.82, size=17)
    d.insight(s, ['For accuracy, one Direct U-Net prediction is enough.', 'Flow matching adds samples and a code; how exactly the code returns x depends on the ODE solver.'], y=5.75, h=1.1, size=19)

    # 23 ------------------------------------------------------------------ references
    s = d.slide('References', 'References and acknowledgements', None, 'References and AI assistance statement.')
    d.text(s, 0.6, 1.6, 12.1, 4.8, ['[1] Y. Lipman et al., “Flow Matching for Generative Modeling,” ICLR 2023.',
                                    '[2] Y. Lipman et al., “Flow Matching Guide and Code,” arXiv:2412.06264, 2024.',
                                    '[3] P. Holderrieth and E. Erives, “An Introduction to Flow Matching and Diffusion Models,” MIT 6.S184, 2026.',
                                    '[4] K. Ding et al., “Image Quality Assessment: Unifying Structure and Texture Similarity” (DISTS), IEEE TPAMI, 2020.',
                                    '[5] R. Zhang et al., “The Unreasonable Effectiveness of Deep Features as a Perceptual Metric” (LPIPS), CVPR 2018.',
                                    '[6] J. Howard, Imagenette dataset, github.com/fastai/imagenette.',
                                    '[7] M. Flierl, “Image Generation using Flow Matching and Original Images,” KTH project description, 2026.',
                                    '[8] A. R. Gosthipaty, “From Noise to Images: Flow Matching Explained,” Hugging Face Space ariG23498/flow-matching (visual idea, re-implemented).',
                                    '[9] Y. Blau and T. Michaeli, “The Perception-Distortion Tradeoff,” CVPR 2018.',
                                    '[10] M. Delbracio and P. Milanfar, “Inversion by Direct Iteration” (InDI), arXiv:2303.11435, 2023.',
                                    'Photos: Imagenette validation and held-out test images. Diagrams, animations, figures and analysis scripts: our own code, written with AI assistance (Claude, Anthropic).',
                                    'GPU runs: KTH H100 (MIG 1g.20gb).'], size=15, gap=6)
    # 24 ------------------------------------------------------------------ backup
    s = d.slide('Backup · Experiments 3 and 4', 'A finer decoder converges, but not to x',
                'Method 1, 256 px (separately trained model), σ = 0.2, midpoint, one validation image. MSE in [−1, 1]. D = 4096 is a numerical reference.',
                'Backup, for the question about different numbers of steps. We fixed the FM code image c, computed with E = 512 encoder steps, and changed only the number of decoder steps D. The decoder output converges: its difference to '
                'the D = 4096 output falls from %s (D = 1024) to %s (D = 3072) for the 10k model. But the error to x does not fall: with D = E = 512 it is %s, with D = 4096 it is %s, about %s times larger (30k model: %s against %s, %s times). '
                'The code itself carries the encoder error, and here the same number of steps on both sides nearly cancels it. Tested D: 256 to 4096. One image only, so this is a diagnostic, not a general result. It agrees with slide 16.' % (
                    p10(FX['10000']['to_4096']['1024']), p10(FX['10000']['to_4096']['3072']), p10(FX['10000']['to_x']['512']), p10(FX['10000']['to_x']['4096']),
                    format(int(round(FX['10000']['to_x']['4096']/FX['10000']['to_x']['512'], -2)), ','), p10(FX['30000']['to_x']['512']), p10(FX['30000']['to_x']['4096']),
                    format(int(round(FX['30000']['to_x']['4096']/FX['30000']['to_x']['512'], -1)), ',')))
    d.box(s, 0.6, 1.65, 3.0, 1.0, fill='FBEDE3', line=ORANGE, lw=2, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    d.text(s, 0.65, 1.65, 2.9, 1.0, [[('FM code image c', {'bold': True, 'color': ORANGE, 'size': 18})], [('fixed, E = 512', {'size': 16})]], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    d.arrow(s, 2.1, 2.7, 2.1, 3.15)
    d.box(s, 0.6, 3.2, 3.0, 1.0, fill=PALE, line=BLUE, lw=2, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    d.text(s, 0.65, 3.2, 2.9, 1.0, [[('FM decoder', {'bold': True, 'color': BLUE, 'size': 18})], [('D steps', {'size': 16})]], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    d.arrow(s, 2.1, 4.25, 2.1, 4.65)
    d.text(s, 0.6, 4.7, 3.0, 0.5, 'output x̂ (D)', size=18, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
    ds = ('256', '512', '1024', '1536', '2048', '3072', '4096')
    cell = lambda k_, what, n: p10(FX[k_][what][n]) if n in FX[k_][what] else '–'
    rows = [['D', 'to D = 4096 (10k)', 'to x (10k)', 'to D = 4096 (30k)', 'to x (30k)']]+[
        [format(int(n), ',')+(' = E' if n == '512' else ''), cell('10000', 'to_4096', n), cell('10000', 'to_x', n), cell('30000', 'to_4096', n), cell('30000', 'to_x', n)] for n in ds]
    d.table(s, 4.0, 1.5, [1.55, 2.0, 1.6, 2.0, 1.6], rows, row_h=0.46, size=16, align=['l', 'c', 'c', 'c', 'c'],
            color_cells={(2, 2): GREEN, (2, 4): GREEN}, fills={(2, j): 'E8F4EE' for j in range(5)})
    d.insight(s, ['The decoder converges as D grows, but the error to x is smallest at D = E.',
                  'The code carries the encoder error; a finer decoder did not remove it (one image).'], y=5.6, h=1.15, size=20)
    d.prs.core_properties.author = 'Naicheng and Oguzhan'
    d.prs.core_properties.title = 'EQ2445 final presentation'
    d.prs.save(out)
    print('saved', out, d.n, 'slides')


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--static']
    main(args[0] if args else os.path.join(HERE, '../EQ2445_Final.pptx'), '--static' in sys.argv)
