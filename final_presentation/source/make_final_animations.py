"""Round-trip animation for the final deck, drawn with the midterm animation helpers (same fonts, colours, H.264 writer).

Shows real states of the archived unconditional 64 px model (roundtrip_states.npz). Also copies the midterm videos the deck
uses into ../animations (nothing in midterm_presentation is changed).
Run: python3 make_final_animations.py     (system Python: cv2 with H.264)
"""
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE.parent/'animations'
MID = ROOT/'midterm_presentation/v2'
sys.path.insert(0, str(MID/'source/animations'))
import make_animations as ma  # noqa: E402

OUT.mkdir(exist_ok=True)
ma.OUT = OUT                                  # never write into the midterm folder
BLUE, ORANGE = (11, 110, 153), (194, 86, 12)
SUP = str.maketrans('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻')


def p10(v):
    e = math.floor(math.log10(v))
    return v/10**e, e


def xhat(f, x, y, size, color):
    """Italic x with a drawn hat (Arial has no combining circumflex in PIL); returns its width."""
    w = f.rich(x, y, [('x', 'i')], size, color)
    f.line([(x+w*.18, y+size*.27), (x+w*.58, y+size*.06), (x+w*.98, y+size*.27)], color, 2.6)
    return w


def mse_label(f, cx, y, size, color, v):
    """'x-hat   MSE 3.1 x 10^-7' with a real superscript, centred on cx."""
    m, e = p10(v)
    main, sup = '   MSE %.1f × 10' % m, ('−%d' % -e if e < 0 else '%d' % e)
    wide = ma.font(size, 'i').getsize('x')[0]/ma.SS+ma.font(size, 'b').getsize(main)[0]/ma.SS+ma.font(size*.66, 'b').getsize(sup)[0]/ma.SS
    x = cx-wide/2
    x += xhat(f, x, y, size, color)
    x += f.rich(x, y, [(main, 'b')], size, color)
    f.rich(x, y-size*.12, [(sup, 'b')], size*.66, color)


def picture(a, scale=1.0):
    return ma.to_image(np.asarray(a, dtype=np.float64), scale)


def make_round_trip():
    d = np.load(HERE/'roundtrip_states.npz')
    W, H = 1600, 760
    lanes = []
    for key, label, colour in (('fine', 'Midpoint, E = D = 64 steps', BLUE), ('coarse', 'Euler, E = D = 4 steps', ORANGE)):
        n = int(d[key+'_steps'])
        lanes.append(dict(label=label, colour=colour, n=n, mse=float(d[key+'_mse']),
                          enc=[picture(a, 1.0) for a in d[key+'_encode']], dec=[picture(a, 1.0) for a in d[key+'_decode']],
                          code=picture(d[key+'_encode'][-1], 3.0)))
    x = picture(d['x'])
    video = ma.Video('F_round_trip', W, H)
    T = 218
    cols = [40, 430, 900, 1300]               # x, state, c, x-hat

    def lane(f, L, top, enc, dec):
        """enc, dec in [0, 1]: progress of the FM encoder and the FM decoder."""
        f.text(40, top, L['label'], 34, L['colour'], 'b')
        y = top+48
        f.paste(x, cols[0], y, T, T)
        f.rect(cols[0], y, cols[0]+T, y+T, outline=ma.LIGHT, width=2)
        f.rich(cols[0]+T/2, y+T+6, [('original ', 'r'), ('x', 'i')], 30, ma.INK, 'center')
        decoding = dec > 0
        k = int(math.floor((dec if decoding else enc)*L['n']+1e-9))
        img = (L['dec'] if decoding else L['enc'])[k]
        t = k/L['n'] if decoding else 1-k/L['n']
        f.paste(img, cols[1], y, T, T)
        f.rect(cols[1], y, cols[1]+T, y+T, outline=L['colour'], width=4)
        f.rich(cols[1]+T/2, y+T+6, [('FM decoder  ' if decoding else 'FM encoder  ', 'b'), ('t = %.2f' % t, 'r')], 30, L['colour'], 'center')
        f.arrow(cols[0]+T+20, y+T/2, cols[1]-18, y+T/2, L['colour'] if not decoding else ma.LIGHT, 4, 18)
        done_enc = enc >= 1
        if done_enc:
            f.paste(L['code'], cols[2], y, T, T)
        f.rect(cols[2], y, cols[2]+T, y+T, outline=ma.LIGHT, width=2)
        f.rich(cols[2]+T/2, y+T+6, [('FM code image ', 'r'), ('c', 'i')], 30, ma.INK if done_enc else ma.GREY, 'center')
        f.arrow(cols[1]+T+20, y+T/2, cols[2]-18, y+T/2, L['colour'] if done_enc else ma.LIGHT, 4, 18)
        done = dec >= 1
        if done:
            f.paste(L['dec'][-1], cols[3], y, T, T)
        f.rect(cols[3], y, cols[3]+T, y+T, outline=ma.LIGHT, width=2)
        if done:
            mse_label(f, cols[3]+T/2, y+T+6, 30, L['colour'], L['mse'])
        else:
            w = f.rich(cols[3]+6, y+T+6, [('reconstruction ', 'r')], 30, ma.GREY)
            xhat(f, cols[3]+6+w, y+T+6, 30, ma.GREY)
        f.arrow(cols[2]+T+20, y+T/2, cols[3]-18, y+T/2, L['colour'] if done else ma.LIGHT, 4, 18)

    def render(enc, dec):
        f = ma.Frame(W, H)
        lane(f, lanes[0], 14, enc, dec)
        lane(f, lanes[1], 394, enc, dec)
        return f.final()

    timeline = [(0., 0.)]*20+[(float(u), 0.) for u in np.linspace(0, 1, 100)]+[(1., 0.)]*28
    timeline += [(1., max(float(u), 1e-6)) for u in np.linspace(0, 1, 100)]+[(1., 1.)]*75
    for enc, dec in timeline:
        video.add(render(enc, dec))
    info = video.close(render(1., 1.))
    info.update(image=str(d['image']), mse={k: float(d[k+'_mse']) for k in ('fine', 'coarse')},
                note='Archived unconditional 64 px model (10k updates), one validation image; real encoder and decoder states.')
    return info


report = {'F': make_round_trip()}
mid = json.loads((MID/'animations/animation_report.json').read_text())
for key in ('A0', 'A', 'D', 'E', 'C'):
    name = mid[key]['file']
    shutil.copy2(MID/'animations'/name, OUT/name)
    shutil.copy2(MID/'animations'/name.replace('.mp4', '_poster.png'), OUT/name.replace('.mp4', '_poster.png'))
    report[key] = mid[key]
(OUT/'animation_report.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report['F'], indent=1))
