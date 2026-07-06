#!/usr/bin/env python3
"""Fig 6A: Domain / hotspot enrichment diverging bar chart"""
import os, json, csv, warnings
import numpy as np
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch as mpatches

OUT_DIR  = r'G:\HPInet\newdate\paper_figures'
ATTN_DIR = r'G:\HPInet\newdate\attention_full'
LABEL_CSV = r'G:\HPInet\mode\results\test_set.csv'
POS_C, NEG_C, C_DPF = '#e74c3c', '#3498db', '#238B45'

def wilson(p, n, z=1.96):
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    m = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - m, c + m

rows_bar = [
    ("Hotspot DPF",   20,   0.174, 0.063, 0.015, 2.75, C_DPF),
    ("Hotspot Neg",  1767,  0.205, 0.091, 0.016, 2.26, NEG_C),
    ("Domain DPF",    20,   0.587, 0.268, 0.027, 2.19, C_DPF),
    ("Hotspot Pos",  176,   0.141, 0.073, 0.015, 1.93, POS_C),
    ("Domain Neg",  1767,   0.630, 0.394, 0.025, 1.60, NEG_C),
    ("Domain Pos",   176,   0.574, 0.417, 0.027, 1.38, POS_C),
]

labels_bar = [r[0] for r in rows_bar]
ns_bar  = np.array([r[1] for r in rows_bar]); hits_bar = np.array([r[2] for r in rows_bar])
rands_bar = np.array([r[3] for r in rows_bar]); rsds_bar  = np.array([r[4] for r in rows_bar])
folds_bar = np.array([r[5] for r in rows_bar]); cols_bar  = [r[6] for r in rows_bar]

h_lo = np.array([wilson(hits_bar[i], ns_bar[i])[0] for i in range(len(rows_bar))])
h_hi = np.array([wilson(hits_bar[i], ns_bar[i])[1] for i in range(len(rows_bar))])
dev = hits_bar - rands_bar; dev_lo = h_lo - rands_bar; dev_hi = h_hi - rands_bar
y_bar = np.arange(len(rows_bar))

fig, ax = plt.subplots(figsize=(8, 5))
for i, yi in enumerate(y_bar):
    ax.barh(yi, dev[i], height=0.55, left=0, color=cols_bar[i], alpha=0.82, edgecolor='white', zorder=2)
    ax.errorbar(dev[i], yi, xerr=[[dev[i]-dev_lo[i]], [dev_hi[i]-dev[i]]], fmt='none', ecolor='#333', elinewidth=1.3, capsize=4, zorder=3)
    ltxt = f"+{dev[i]*100:.1f} pp  {folds_bar[i]:.2f}x"
    ci_right = dev_hi[i]; XMAX_D = max(dev_hi.max(), 0.55) * 1.15
    if ci_right + 0.10 < XMAX_D:
        ax.text(ci_right + 0.008, yi, ltxt, va='center', ha='left', fontsize=8, color=cols_bar[i], fontweight='bold')
    else:
        ax.text(dev[i] - 0.008, yi, ltxt, va='center', ha='right', fontsize=8, color='white', fontweight='bold')

avg_sd = np.mean(rsds_bar)
ax.axvspan(0, 1.96*avg_sd, alpha=0.10, color='gray', zorder=1)
ax.axvline(0, color='#555', lw=1.4, zorder=4)
ax.set_yticks(y_bar); ax.set_yticklabels(labels_bar, fontsize=9)
ax.set_xlabel("Deviation from random baseline (pp)", fontsize=10)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

leg = [mpatches(fc=col, alpha=0.85, label=l) for col, l in [(POS_C,'Positive (n=176)'), (NEG_C,'Negative (n=1,767)'), (C_DPF,'DPF high-conf (n=20)'), ('gray','Random noise band')]]
ax.legend(handles=leg, fontsize=7.5, loc='center left', bbox_to_anchor=(0.82, 0.15), framealpha=0.93, edgecolor='#ccc')
plt.tight_layout()
out = fr'{OUT_DIR}\Fig6A_diverging_bar'
plt.savefig(out+'.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig(out+'.pdf', bbox_inches='tight', facecolor='white')
plt.savefig(out+'.svg', bbox_inches='tight', facecolor='white')
plt.close()
print(f"Saved: {out}.{{png,pdf,svg}}")
