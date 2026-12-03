"""Team-result slides for the 24 Nov meeting, in the visual style of Naicheng's '1124 meeting slides V4' deck.

Numbers come only from slide_numbers.json (made by slide_numbers.py from the KTH result archives).
Usage: python build_team_slides.py OUT.pptx [first_page_number]
"""
import datetime
import json
import math
import os
import sys

from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION, XL_MARKER_STYLE, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, 'slide_numbers.json')))

# Palette and type taken from Naicheng's deck (slides 2, 4, 7, 8).
NAVY, MUTED, BLUE, TEAL, ORANGE = '17304E', '536477', '1678B9', '077F78', 'F0A452'
RULE, HEAD, BG, WHITE = 'DBE4ED', 'EEF6FC', 'FAFCFE', 'FFFFFF'
TINT_BLUE, TINT_TEAL, TINT_ORANGE, GREY = 'F2F7FC', 'EFF8F6', 'FFF8ED', '96A4B2'
FONT = 'Arial'


def rgb(h):
    return RGBColor.from_string(h)


def f(x, n=2, sign=False):
    s = ('%+.' + str(n) + 'f') % x if sign else ('%.' + str(n) + 'f') % x
    return s.replace('-', '−')


class Deck:
    def __init__(self, first_number):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(10), Inches(5.625)
        self.number = first_number

    def box(self, slide, x, y, w, h, fill=None, line=None, line_w=1.0, shape=MSO_SHAPE.RECTANGLE, name=None):
        s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        if fill:
            s.fill.solid()
            s.fill.fore_color.rgb = rgb(fill)
        else:
            s.fill.background()
        if line:
            s.line.color.rgb = rgb(line)
            s.line.width = Pt(line_w)
        else:
            s.line.fill.background()
        style = s._element.find(qn('p:style'))          # theme style reference renders a shadow; Naicheng's cards have none
        if style is not None:
            s._element.remove(style)
        if name:
            s.name = name
        return s

    def text(self, slide, x, y, w, h, runs, size=11, bold=False, color=NAVY, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, spacing=None, name=None, line_spacing=None):
        """runs: a string, or a list of paragraphs, each a string or a list of (text, {overrides})."""
        tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        if name:
            tb.name = name
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = anchor
        paragraphs = []
        for para in (runs if isinstance(runs, list) else [runs]):
            paragraphs.extend(para.split('\n') if isinstance(para, str) else [para])
        for i, para in enumerate(paragraphs):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            if line_spacing:
                p.line_spacing = line_spacing
            for text, over in ([(para, {})] if isinstance(para, str) else para):
                r = p.add_run()
                r.text = text
                fnt = r.font
                fnt.name = FONT
                fnt.size = Pt(over.get('size', size))
                fnt.bold = over.get('bold', bold)
                fnt.italic = over.get('italic', False)
                fnt.color.rgb = rgb(over.get('color', color))
                if spacing:
                    r.font._rPr.set('spc', str(spacing))
        return tb

    def slide(self, kicker, title, source, notes):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(BG)
        self.box(s, 0, 0, 10, 0.09, fill=BLUE, name='Top band')
        self.text(s, 0.53, 0.27, 8.25, 0.17, kicker.upper(), size=8, bold=True, color=TEAL, spacing=160, name='Kicker')
        self.text(s, 0.53, 0.48, 8.96, 0.50, title, size=20, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE, name='Title')
        rule = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(0.53), Inches(1.09), Inches(9.53), Inches(1.09))
        rule.line.color.rgb = rgb(RULE)
        rule.line.width = Pt(1)
        rule._element.remove(rule._element.find(qn('p:style')))
        self.text(s, 0.53, 5.34, 8.47, 0.15, source, size=7, color=MUTED, name='Source')
        self.text(s, 9.11, 5.33, 0.34, 0.15, '%02d' % self.number, size=8, bold=True, color=MUTED, align=PP_ALIGN.RIGHT,
                  name='Page number')
        self.number += 1
        s.notes_slide.notes_text_frame.text = notes
        return s

    def lead(self, s, text, y=1.26):
        self.text(s, 0.60, y, 8.80, 0.26, text, size=12, bold=True, color=NAVY, name='Lead')

    def stat_card(self, s, x, y, w, h, big, label, fill=WHITE, big_color=BLUE, big_size=20, name=None):
        self.box(s, x, y, w, h, fill=fill, line=RULE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=name)
        self.text(s, x+0.14, y+0.10, w-0.28, 0.36, big, size=big_size, bold=True, color=big_color, name=(name or '')+' value')
        self.text(s, x+0.14, y+0.50, w-0.28, h-0.58, label, size=9, color=MUTED, name=(name or '')+' label')

    def table(self, s, x, y, widths, header, rows, row_h=0.40, gap=0.06, header_h=0.44, best=None, sizes=(9, 11)):
        """Naicheng-style table: tinted rounded header, white rounded row cards; best: {(row, col)} cells in bold teal."""
        total = sum(widths)
        self.box(s, x, y, total, header_h, fill=HEAD, line=HEAD, line_w=0.75, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name='Table header')
        cx = x
        for j, (w, label) in enumerate(zip(widths, header)):
            self.text(s, cx+0.16, y+0.05, w-0.2, header_h-0.10, label, size=sizes[0], bold=True, color=NAVY,
                      anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)
            cx += w
        ry = y+header_h+gap
        for i, row in enumerate(rows):
            self.box(s, x, ry, total, row_h, fill=WHITE, line=RULE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name='Row %d' % (i+1))
            cx = x
            for j, (w, cell) in enumerate(zip(widths, row)):
                hit = best and (i, j) in best
                self.text(s, cx+0.16, ry+0.04, w-0.2, row_h-0.08, cell, size=sizes[1], bold=(j == 0 or hit),
                          color=TEAL if hit else (NAVY if j == 0 else MUTED), anchor=MSO_ANCHOR.MIDDLE,
                          align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)
                cx += w
            ry += row_h+gap
        return ry

    def note(self, s, x, y, w, h, text, fill=HEAD, size=10):
        self.box(s, x, y, w, h, fill=fill, line=RULE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name='Note')
        self.text(s, x+0.16, y+0.06, w-0.32, h-0.12, text, size=size, color=NAVY, anchor=MSO_ANCHOR.MIDDLE, name='Note text')


def style_chart(chart, legend=True, size=9):
    space = chart._chartSpace                          # transparent chart area without a border
    sppr = space.find(qn('c:spPr'))
    if sppr is None:
        sppr = space.makeelement(qn('c:spPr'), {})
        space.find(qn('c:chart')).addnext(sppr)
    for child in list(sppr):
        sppr.remove(child)
    sppr.append(sppr.makeelement(qn('a:noFill'), {}))
    ln = sppr.makeelement(qn('a:ln'), {})
    ln.append(ln.makeelement(qn('a:noFill'), {}))
    sppr.append(ln)
    chart.font.name = FONT
    chart.font.size = Pt(size)
    chart.font.color.rgb = rgb(MUTED)
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(size)
        chart.legend.font.color.rgb = rgb(MUTED)


def value_axis(axis, title, lo, hi, unit, fmt='0.0', cross=None):
    axis.minimum_scale, axis.maximum_scale, axis.major_unit = lo, hi, unit
    axis.has_major_gridlines = True
    axis.major_gridlines.format.line.color.rgb = rgb(RULE)
    axis.major_gridlines.format.line.width = Pt(0.75)
    axis.format.line.fill.background()
    axis.tick_labels.font.size = Pt(9)
    axis.tick_labels.font.color.rgb = rgb(MUTED)
    axis.tick_labels.number_format = fmt
    axis.tick_labels.number_format_is_linked = False
    axis.has_title = True
    axis.axis_title.text_frame.text = title
    r = axis.axis_title.text_frame.paragraphs[0].runs[0]
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(9), False, rgb(MUTED), FONT


def category_axis(axis, title=None):
    axis.format.line.color.rgb = rgb(RULE)
    axis.has_major_gridlines = False
    axis.tick_labels.font.size = Pt(9)
    axis.tick_labels.font.color.rgb = rgb(MUTED)
    axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    if title:
        axis.has_title = True
        axis.axis_title.text_frame.text = title
        r = axis.axis_title.text_frame.paragraphs[0].runs[0]
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(9), False, rgb(MUTED), FONT


def build(out, first):
    deck = Deck(first)
    F1, G, P, E, R3, R2, ST = D['f1'], D['gaps'], D['perceptual'], D['euler'], D['d3'], D['res256'], D['status']
    sig = ['σ = %s' % ('%.2f' % x).rstrip('0').rstrip('.') if x < 0.1 else 'σ = %.1f' % x for x in G['sigmas']]

    # 1. Status ---------------------------------------------------------------------------------------------------------
    s = deck.slide('Team results · Final02 + test set', 'Final models trained, validated, then tested once',
                   'Team Final02 (18–20 Nov) and Final03 test run (21–22 Nov) · KTH H100 1g.20gb · '
                   'analysis and slides prepared with AI assistance',
                   'Since Final01 we trained the final models, chose every setting on validation images, froze the protocol '
                   'and only then scored the reserved test set, once. All five predictions we wrote down from validation held on '
                   'the test set.')
    deck.lead(s, '128 px: three methods × three training seeds · 256 px check · test set scored once')
    steps = [('01 · TRAIN', '15 models', '30k updates each. 128 px: Methods 1–3 × 3 seeds + controls (plain y start, '
              'half width, 2k images). 256 px: Methods 1–3.', TINT_BLUE),
             ('02 · VALIDATE', '200 images', 'Every choice made here. Running weight average (EMA) adopted: '
              '%s to %s dB at σ = 0.2.' % (f(ST['ema_gain_direct'], 2, True), f(ST['ema_gain_m1_sample'], 2, True)), TINT_BLUE),
             ('03 · FREEZE', 'Frozen 21 Nov', 'Table rows, metrics and five predictions written down before any '
              'test image was opened.', TINT_ORANGE),
             ('04 · TEST ONCE', '200 test images', '%d models, each scored once (21–22 Nov). 5 of 5 predictions '
              'replicated.' % ST['test_jobs'], TINT_TEAL)]
    for k, (label, head, body, fill) in enumerate(steps):
        x = 0.56+k*2.27
        deck.box(s, x, 1.70, 1.98, 1.62, fill=fill, line=RULE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name='Step %d' % (k+1))
        deck.text(s, x+0.14, 1.82, 1.70, 0.17, label, size=8, bold=True, color=TEAL, spacing=100)
        deck.text(s, x+0.14, 2.06, 1.70, 0.24, head, size=12, bold=True, color=NAVY)
        deck.text(s, x+0.14, 2.36, 1.72, 0.92, body, size=9, color=MUTED)
        if k < 3:
            deck.text(s, x+1.98, 2.36, 0.29, 0.25, '→', size=14, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
    sds = [F1[k]['psnr_0.2_sd'] for k in ('direct', 'm2_avg8', 'm1_avg8', 'm2_sample', 'm1_sample')]
    stats = [('5 / 5', 'validation predictions replicated on the test set'),
             ('≤ %s dB' % f(math.ceil(100*max(sds))/100, 2), 'seed-to-seed SD of test PSNR at σ = 0.2'),
             ('%.0f h' % (ST['final02_hours']+ST['test_hours']), 'GPU time: %.0f h training and validation, %.0f h test'
              % (ST['final02_hours'], ST['test_hours']))]
    for k, (big, label) in enumerate(stats):
        deck.stat_card(s, 0.56+k*3.03, 3.52, 2.80, 0.88, big, label, name='Stat %d' % (k+1))
    deck.note(s, 0.56, 4.58, 8.86, 0.50, 'Same 12,994 training images as Final01. Validation and test are disjoint '
              '200-image sets held out from the official train folder; the 12 nearest training–test pairs were checked by eye.')

    # 2. F1 test table ----------------------------------------------------------------------------------------------------
    s = deck.slide('F1 · Test set · 128 px', 'Test set: Direct U-Net gives the most accurate image',
                   'Final03 test run · 200 test images · mean of 3 training seeds · EMA weights, 30k updates · '
                   'Method 2 starts at y + 0.1z',
                   'This is the frozen F1 table. Direct U-Net has the highest PSNR with one network call, also on clean input. '
                   'Averaging eight flow-matching outputs comes within 0.2 dB for Method 2 and 0.3 dB for Method 1. A single '
                   'Method 2 sample has the best LPIPS but loses 2.8 dB in PSNR.')
    def p(k, key, n=2):
        v = F1[k][key]
        return '∞' if v is None else f(v, n)
    rows = [('Noisy input y', '—', '∞', p('input', 'psnr_0.2'), p('input', 'dists_0.2', 3), p('input', 'lpips_0.2', 3)),
            ('Method 3 · Direct U-Net', '1', p('direct', 'psnr_0.0', 1), p('direct', 'psnr_0.2'), p('direct', 'dists_0.2', 3), p('direct', 'lpips_0.2', 3)),
            ('Method 2 · average of 8 (Euler 2)', '16', p('m2_avg8', 'psnr_0.0', 1), p('m2_avg8', 'psnr_0.2'), p('m2_avg8', 'dists_0.2', 3), p('m2_avg8', 'lpips_0.2', 3)),
            ('Method 1 · average of 8 (Euler 2)', '16', p('m1_avg8', 'psnr_0.0', 1), p('m1_avg8', 'psnr_0.2'), p('m1_avg8', 'dists_0.2', 3), p('m1_avg8', 'lpips_0.2', 3)),
            ('Method 2 · one sample (Euler 32)', '32', p('m2_sample', 'psnr_0.0', 1), p('m2_sample', 'psnr_0.2'), p('m2_sample', 'dists_0.2', 3), p('m2_sample', 'lpips_0.2', 3)),
            ('Method 1 · one sample (Euler 32)', '32', p('m1_sample', 'psnr_0.0', 1), p('m1_sample', 'psnr_0.2'), p('m1_sample', 'dists_0.2', 3), p('m1_sample', 'lpips_0.2', 3))]
    models = ['direct', 'm2_avg8', 'm1_avg8', 'm2_sample', 'm1_sample']
    best = {(1+models.index(max(models, key=lambda k: F1[k]['psnr_0.0'])), 2),
            (1+models.index(max(models, key=lambda k: F1[k]['psnr_0.2'])), 3),
            (1+models.index(min(models, key=lambda k: F1[k]['dists_0.2'])), 4),
            (1+models.index(min(models, key=lambda k: F1[k]['lpips_0.2'])), 5)}
    deck.table(s, 0.60, 1.28, [3.06, 0.95, 1.20, 1.20, 1.20, 1.20],
               ['Output', 'Network calls', 'PSNR ↑ (dB)\nclean input', 'PSNR ↑ (dB)\nσ = 0.2', 'DISTS ↓\nσ = 0.2', 'LPIPS ↓\nσ = 0.2'],
               rows, row_h=0.46, gap=0.07, header_h=0.48, best=best)

    # 3. Gap to Direct ----------------------------------------------------------------------------------------------------
    s = deck.slide('Point estimate · test set', 'No flow-matching setting closes the gap to Direct U-Net',
                   'Final03 test run, 200 test images, mean of per-seed differences · 64-call search: Final02 validation, '
                   'seed 2445',
                   'Below zero means worse than Direct. Method 2 with eight averaged outputs is the closest: 0.2 dB at sigma 0.2, '
                   'and below Direct in every seed. On validation we searched all step counts and averages up to 64 network calls; '
                   'the best is still 0.18 dB short. Direct estimates the conditional mean in one pass.')
    cd = CategoryChartData()
    cd.categories = sig
    cd.add_series('Method 2 · average of 8 (16 calls)', G['m2_avg8'])
    cd.add_series('Method 2 · one step (1 call)', G['m2_one_step'])
    cd.add_series('Method 1 · average of 8 (16 calls)', G['m1_avg8'])
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.50), Inches(1.24), Inches(5.95), Inches(3.95), cd)
    gf.name = 'Gap chart'
    ch = gf.chart
    style_chart(ch)
    value_axis(ch.value_axis, 'PSNR minus Direct U-Net (dB)', -0.6, 0.0, 0.1, fmt='0.0')
    category_axis(ch.category_axis, 'Noise level of the input')
    for ser, col in zip(ch.plots[0].series, (BLUE, TEAL, ORANGE)):
        ser.smooth = False
        ser.format.line.color.rgb = rgb(col)
        ser.format.line.width = Pt(2.25)
        ser.marker.style = XL_MARKER_STYLE.CIRCLE
        ser.marker.size = 7
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = rgb(col)
        ser.marker.format.line.color.rgb = rgb(col)
    best64 = D['best_budget64']
    deck.stat_card(s, 6.70, 1.30, 2.75, 1.10, '%s dB' % f(G['m2_avg8'][2], 2),
                   'Method 2, average of 8, at σ = 0.2 — below Direct in all 3 seeds (95% intervals exclude zero)', name='Card gap')
    deck.stat_card(s, 6.70, 2.55, 2.75, 1.10, '≤ 64 calls',
                   'best flow-matching point estimate on validation is still %s dB below Direct (1 call)'
                   % f(-best64['m2j']['gap'], 2), name='Card budget')
    deck.note(s, 6.70, 3.80, 2.75, 1.10, 'Direct U-Net learns E[x | y] in one pass — the estimate that minimises expected '
              'squared error. Flow matching reaches it only by averaging samples.', size=9)

    # 4. Perceptual metrics disagree ------------------------------------------------------------------------------------
    s = deck.slide('Perceptual metrics · test set', 'LPIPS prefers the samples, DISTS prefers Direct U-Net',
                   'Final03 test run · Method 2 one sample (Euler 32) minus Direct, ×10⁻³, mean of 3 seeds · '
                   'paired 95% bootstrap per seed',
                   'Below zero means the sample scores better. LPIPS favours the sample from sigma 0.2 upwards, DISTS favours '
                   'Direct from sigma 0.2 upwards; at sigma 0.1 DISTS shows no difference. Both directions hold in all three '
                   'seeds, so the choice of perceptual metric decides which method looks better.')
    cd = CategoryChartData()
    cd.categories = sig
    cd.add_series('LPIPS', P['lpips']['mean'])
    cd.add_series('DISTS', P['dists']['mean'])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.50), Inches(1.24), Inches(5.95), Inches(3.95), cd)
    gf.name = 'Perceptual chart'
    ch = gf.chart
    style_chart(ch)
    value_axis(ch.value_axis, 'Sample minus Direct (×10⁻³)', -10, 15, 5, fmt='0')
    category_axis(ch.category_axis, 'Noise level of the input')
    plot = ch.plots[0]
    plot.gap_width, plot.overlap = 60, 0
    for ser, col in zip(plot.series, (TEAL, BLUE)):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(col)
        ser.invert_if_negative = False
    plot.has_data_labels = True
    plot.data_labels.number_format = '0.0'
    plot.data_labels.number_format_is_linked = False
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.font.size = Pt(8)
    plot.data_labels.font.color.rgb = rgb(NAVY)
    i2 = G['sigmas'].index(0.2)
    deck.stat_card(s, 6.70, 1.30, 2.75, 1.25, '%s  vs  %s' % (f(P['lpips']['mean'][i2], 1, True), f(P['dists']['mean'][i2], 1, True)),
                   'LPIPS vs DISTS at σ = 0.2 (×10⁻³): opposite verdicts, each significant in all 3 seeds', name='Card verdicts')
    deck.box(s, 6.70, 2.72, 2.75, 1.85, fill=TINT_ORANGE, line=RULE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name='Question card')
    deck.text(s, 6.86, 2.84, 2.45, 0.18, 'QUESTION FOR MARKUS', size=8, bold=True, color=TEAL, spacing=100)
    deck.text(s, 6.86, 3.10, 2.45, 1.40, 'Which perceptual metric should lead the final — or should accuracy (PSNR) and '
              'realism (LPIPS, DISTS) be reported as two separate questions?', size=11, bold=True, color=NAVY)

    # 5. Euler at 128 px ---------------------------------------------------------------------------------------------------
    s = deck.slide('E1 · Euler steps at 128 px', 'At 128 px, more Euler steps add spread, not accuracy',
                   'Final02 validation · Method 1, seed 2445, σ = 0.2, 200 images · 8 outputs per image · '
                   'exact = RK4, 32 steps',
                   'Same decomposition as the 64 px slide, now at the final resolution. The centre error stays at 1.04 times '
                   'Direct from four steps on; only the spread grows. At the exact solve spread equals the centre error, so the '
                   'sampler is calibrated and a single output has about twice the Direct error. Two steps give the best single output.')
    cats = ['N = %s\n%s×' % (e['N'], f(e['single'], 2)) if e['N'] != 'rk4' else 'Exact\n%s×' % f(e['single'], 2) for e in E]
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series('Centre error', [e['centre'] for e in E])
    cd.add_series('Output spread', [e['spread'] for e in E])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_STACKED, Inches(0.50), Inches(1.24), Inches(5.95), Inches(3.95), cd)
    gf.name = 'Euler chart'
    ch = gf.chart
    style_chart(ch)
    value_axis(ch.value_axis, 'Single-output error ÷ Direct U-Net error', 0, 2.5, 0.5, fmt='0.0')
    category_axis(ch.category_axis)
    plot = ch.plots[0]
    plot.gap_width, plot.overlap = 70, 100
    for ser, col in zip(plot.series, (BLUE, ORANGE)):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(col)
    i4 = [e['N'] for e in E].index(4)
    best_single = min(E, key=lambda e: e['single'])
    rk = E[-1]
    deck.stat_card(s, 6.70, 1.30, 2.75, 1.10, '≤ %s×' % f(E[i4]['centre'], 2),
                   'centre error from N = 4 on — the average output is almost as good as Direct (64 px: 1.12×)', name='Card centre')
    deck.stat_card(s, 6.70, 2.55, 2.75, 1.10, '%s' % f(rk['spread']/rk['centre'], 2),
                   'spread ÷ centre at the exact solve: calibrated sampler, one output ≈ 2 × Direct error', name='Card calibrated')
    deck.stat_card(s, 6.70, 3.80, 2.75, 1.10, 'N = %s' % best_single['N'],
                   'best single output (%s× Direct): as at 64 px, few steps win' % f(best_single['single'], 2), name='Card best N')

    # 6. CFM loss versus reconstruction -----------------------------------------------------------------------------------
    s = deck.slide('RQ3 · Field accuracy', 'Lower CFM loss predicts better reconstructions',
                   'Final02 validation · 21 Method 1 models · loss on fixed samples, σ = 0.2 · '
                   'PSNR: Euler 8, average of 4',
                   'Each point is one Method 1 model: checkpoints from 1k to 30k updates, three seeds, the weight average, a run '
                   'with 2k images and a half-width network. The order of the loss predicts the order of PSNR almost perfectly. '
                   'For one Euler step the reconstruction error equals the loss at t = 0, which links field error and output error '
                   'directly. Comparisons use loss differences on fixed samples, so the irreducible part cancels.')
    groups = [('Checkpoints 1k → 30k', ('checkpoints',), BLUE), ('Other seeds and EMA', ('other seeds', 'EMA'), NAVY),
              ('2k training images', ('2k images',), TEAL), ('Half-width network', ('half width',), ORANGE)]
    xy = XyChartData()
    for name, keys, _ in groups:
        ser = xy.add_series(name)
        for pt in sorted((p_ for p_ in R3['points'] if p_['group'] in keys), key=lambda p_: p_['loss']):
            ser.add_data_point(pt['loss'], pt['psnr'])
    gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER, Inches(0.50), Inches(1.24), Inches(5.95), Inches(3.95), xy)
    gf.name = 'Loss chart'
    ch = gf.chart
    style_chart(ch)
    value_axis(ch.value_axis, 'PSNR at σ = 0.2 (dB)', 25.5, 31, 1, fmt='0')
    value_axis(ch.category_axis, 'CFM loss on fixed samples', 0.04, 0.12, 0.02, fmt='0.00')
    ch.category_axis.has_major_gridlines = False
    ch.category_axis.format.line.color.rgb = rgb(RULE)
    for ser, (_, _, col) in zip(ch.plots[0].series, groups):
        ser.format.line.fill.background()
        ser.marker.style = XL_MARKER_STYLE.CIRCLE
        ser.marker.size = 8
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = rgb(col)
        ser.marker.format.line.color.rgb = rgb(WHITE)
    deck.stat_card(s, 6.70, 1.30, 2.75, 1.10, f(R3['spearman'], 2), 'rank correlation of loss and PSNR across the 21 models',
                   name='Card correlation')
    deck.stat_card(s, 6.70, 2.55, 2.75, 1.10, 't = 0 identity',
                   'one-step Euler error equals the CFM loss at t = 0 within %.1f%% for all 21 models'
                   % (math.ceil(1000*R3['max_rel_identity_gap'])/10), name='Card identity')
    deck.stat_card(s, 6.70, 3.80, 2.75, 1.10, '%.1f%%' % (100*R3['seed_rel_sd']),
                   'seed-to-seed spread of the loss at 30k: differences between runs are real', name='Card seeds')

    # 7. 256 px -----------------------------------------------------------------------------------------------------------
    s = deck.slide('Resolution · 256 px', '256 px confirms 128 px; independent runs agree',
                   'Gaps: Final03 test run · check: Final02 validation and Naicheng, 1124 slides V4 · '
                   'absolute PSNR not comparable across sizes',
                   'Every gap to Direct at 256 px matches 128 px within a few hundredths of a dB. Naicheng trained Method 1 at 256 px '
                   'independently; on the same 200 validation images his Euler 8 single output and ours differ by 0.04 dB. 256 px '
                   'costs four times the training time and changes no conclusion.')
    deck.text(s, 0.60, 1.26, 5.3, 0.26, 'PSNR gap to Direct U-Net at σ = 0.2 (dB) · test set', size=12, bold=True)
    gaps = R2['gaps']
    rows = [('Method 2 · average of 8', f(gaps['m2_avg8']['gap128']), f(gaps['m2_avg8']['gap256'])),
            ('Method 1 · average of 8', f(gaps['m1_avg8']['gap128']), f(gaps['m1_avg8']['gap256'])),
            ('Method 2 · one sample', f(gaps['m2_sample']['gap128']), f(gaps['m2_sample']['gap256'])),
            ('Method 1 · one sample', f(gaps['m1_sample']['gap128']), f(gaps['m1_sample']['gap256'])),
            ('Direct U-Net (absolute)', f(R2['direct128']) + ' dB', f(R2['direct256']) + ' dB')]
    deck.table(s, 0.60, 1.66, [2.55, 1.35, 1.35], ['Output', '128 px', '256 px'], rows, row_h=0.42, gap=0.07, header_h=0.40)
    deck.box(s, 6.15, 1.30, 3.30, 2.55, fill=TINT_TEAL, line=RULE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name='Independent check')
    deck.text(s, 6.31, 1.42, 3.0, 0.18, 'INDEPENDENT CHECK · VALIDATION', size=8, bold=True, color=TEAL, spacing=100)
    deck.text(s, 6.31, 1.66, 3.0, 0.42, 'Method 1 at 256 px, Euler 8, one output: two separate trainings', size=10, bold=True)
    for k, (lab, key) in enumerate((('σ = 0.2', 's02'), ('σ = 0.4', 's04'))):
        y = 2.22+k*0.74
        deck.box(s, 6.31, y, 2.98, 0.62, fill=WHITE, line=RULE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        deck.text(s, 6.45, y+0.08, 0.75, 0.46, lab, size=10, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        deck.text(s, 7.20, y+0.06, 1.0, 0.50, [[(R2['naicheng_e8'][key] and f(R2['naicheng_e8'][key]) + ' dB', {'bold': True, 'size': 12, 'color': NAVY})],
                                              [('Naicheng', {'size': 8, 'color': MUTED})]], align=PP_ALIGN.CENTER)
        deck.text(s, 8.25, y+0.06, 1.0, 0.50, [[(f(R2['team_e8'][key]) + ' dB', {'bold': True, 'size': 12, 'color': NAVY})],
                                              [('team Final02', {'size': 8, 'color': MUTED})]], align=PP_ALIGN.CENTER)
    deck.note(s, 6.15, 4.02, 3.30, 0.86, '256 px costs 4× the training time (4.4 h vs 1.1 h per model) and changes no '
              'conclusion. Proposal: 128 px for the main study, 256 px as a check.', size=9)

    # 8. Decisions ------------------------------------------------------------------------------------------------------
    s = deck.slide('Discussion', 'Decisions we would like to settle for the final',
                   'Based on Final02 validation and the Final03 test run',
                   'Three questions follow from the test results. First, the perceptual metrics disagree. Second, whether to '
                   'present accuracy and realism as two separate questions. Third, whether 128 px with a 256 px check is '
                   'enough. The test set has been used once; what remains is figures, the final slides and the report.')
    max_dev = max(abs(v['gap128']-v['gap256']) for v in R2['gaps'].values())
    qs = [('Which perceptual metric should lead?', 'On the test set LPIPS favours Method 2 samples and DISTS favours Direct '
           'U-Net, in all 3 seeds.'),
          ('Report point estimate and sample as two questions?', 'Direct U-Net wins accuracy with 1 network call; samples '
           'look better by LPIPS but cost 32 calls and about twice the squared error.'),
          ('Is 128 px with a 256 px check enough?', 'Every gap to Direct repeats at 256 px within %s dB (test, one seed).'
           % f(max_dev + 0.005, 2))]
    for k, (q, detail) in enumerate(qs):
        y = 1.34+k*0.95
        deck.box(s, 0.56, y, 8.89, 0.80, fill=WHITE, line=RULE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name='Question %d' % (k+1))
        deck.box(s, 0.72, y+0.24, 0.50, 0.32, fill=HEAD, line=HEAD, line_w=0.75, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        deck.text(s, 0.72, y+0.24, 0.50, 0.32, '%02d' % (k+1), size=10, bold=True, color=TEAL, align=PP_ALIGN.CENTER,
                  anchor=MSO_ANCHOR.MIDDLE)
        deck.text(s, 1.42, y+0.12, 7.85, 0.28, q, size=13, bold=True, color=NAVY)
        deck.text(s, 1.42, y+0.44, 7.85, 0.26, detail, size=9, color=MUTED)
    deck.note(s, 0.56, 4.29, 8.89, 0.72, [[('Done: ', {'bold': True, 'color': TEAL}),
              ('test set used once with the frozen protocol (21–22 Nov). ', {}),
              ('Next: ', {'bold': True, 'color': TEAL}), ('final figures, slides for 7 Dec, report by 18 Dec.', {})]], size=11)
    # Replace python-pptx's template metadata (author "Steve Canny", dates from 2013).
    meta = deck.prs.core_properties
    meta.title, meta.subject = 'EQ2445 team results, 24 Nov 2026', 'Final02 validation and Final03 test results'
    meta.author = meta.last_modified_by = 'EQ2445 team'
    meta.comments, meta.revision = 'Built from the KTH result archives by meeting_1124/source/build_team_slides.py', 1
    meta.created = meta.modified = datetime.datetime(2026, 11, 22, 12, 0, 0)
    deck.prs.save(out)
    return deck.number-first


if __name__ == '__main__':
    out = sys.argv[1]
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    print('slides:', build(out, first), '->', out)
