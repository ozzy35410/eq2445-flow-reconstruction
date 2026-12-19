"""Experiment 1 chart (slide 'More steps bring us close to perfect reconstruction'), redrawn at high resolution.

Data: server_files/recon01_results.zip, recon01/jobs/grid_A_128/per_image.csv (unconditional 128 px model,
100 validation images, encoder steps = decoder steps = N), mean of the per-image MSE in [-1, 1] units.
Dashed line: source/gray_baseline.json (each image replaced by its mean gray value).
Run with the system python3 (matplotlib):  python3 source/make_exp1_chart.py
"""
import csv, io, json, os, zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(HERE, '../../server_files/recon01_results.zip')
OUT = os.path.join(HERE, '../assets/exp1_mse_chart.png')
ORANGE, BLUE, GREY, INK, MUTED, RULE = '#C2560C', '#0B6E99', '#8A97A1', '#26313A', '#5F6B74', '#D5DEE3'
NS = [1, 2, 4, 8, 16, 32, 64, 128]

rows = list(csv.DictReader(io.TextIOWrapper(zipfile.ZipFile(ZIP).open('recon01/jobs/grid_A_128/per_image.csv'))))
mse = {}
for m in ('euler', 'midpoint'):
    mse[m] = []
    for n in NS:
        v = [float(r['mse']) for r in rows if r['method'] == m and int(r['encoder_steps']) == n and int(r['decoder_steps']) == n]
        assert len(v) == 100, (m, n, len(v))
        mse[m].append(float(np.mean(v)))
exact = sum(int(r['exact8_image']) for r in rows if r['method'] == 'midpoint' and int(r['encoder_steps']) == 128 and int(r['decoder_steps']) == 128)
gray = json.load(open(os.path.join(HERE, 'gray_baseline.json')))['mean']


def sci(v):
    e = int(np.floor(np.log10(v)))
    return r'$%.1f\times10^{%d}$' % (v / 10**e, e)


plt.rcParams.update({'font.family': 'Arial', 'font.size': 15, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
                     'mathtext.it': 'Arial:italic', 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED})
fig, ax = plt.subplots(figsize=(8.6, 4.75), dpi=300)
ax.plot(NS, [gray]*len(NS), ls=(0, (6, 4)), color=GREY, lw=2, label='mean gray image (no reconstruction)')
ax.plot(NS, mse['euler'], '-o', color=ORANGE, lw=3, ms=8, label='Euler (1 U-Net call per step)')
ax.plot(NS, mse['midpoint'], '-o', color=BLUE, lw=3, ms=8, label='Midpoint (2 U-Net calls per step)')
ax.set_xscale('log', base=2)
ax.set_yscale('log')
ax.set_xticks(NS)
ax.set_xticklabels([str(n) for n in NS])
ax.set_ylim(2e-8, 3)
ax.set_yticks([10.0**k for k in range(0, -8, -1)])
ax.minorticks_off()
ax.set_xlabel('Steps in each direction (encoder = decoder)')
ax.set_ylabel('Mean squared error (log scale)')
ax.grid(axis='y', color=RULE, lw=1)
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
for side in ('left', 'bottom'):
    ax.spines[side].set_color(RULE)
ax.tick_params(length=0, pad=6)
ax.annotate(sci(mse['euler'][-1]), (128, mse['euler'][-1]), xytext=(-14, -10), textcoords='offset points', ha='right', va='top',
            color=ORANGE, fontsize=16, fontweight='bold')
ax.annotate(sci(mse['midpoint'][-1]), (128, mse['midpoint'][-1]), xytext=(-12, -6), textcoords='offset points', ha='right', va='top',
            color=BLUE, fontsize=16, fontweight='bold')
ax.legend(loc='lower left', frameon=False, fontsize=14)
fig.tight_layout(pad=0.4)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=300, transparent=False, facecolor='white')
print('written', OUT, {m: ['%.3g' % v for v in mse[m]] for m in mse}, 'identical at midpoint 128:', exact)
