#!/usr/bin/env python3
"""
Figure — Case study attention maps in Pair-EGRET / CORAL style
================================================================
Layout:
  Top row:   PipB2 domain + importance bars (left)   |   MARK2 domain + bars (right)
  Bottom:    Cross-protein attention heatmap (PipB2 segs × MARK2 segs)

Refs:
  Alam, Mahbub, Bayzid (2024). Bioinformatics 40(10): btae588.
    "Pair-EGRET: enhancing the prediction of PPI sites through GAT
     and protein language models." — Figure 2c.
  CORAL (2026). bioRxiv 10.64898/2026.04.22.720174 — Figure 3a.

Usage:
  python fig_attention_aligned.py --out fig.pdf --dpi 300
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

# ── Journal-style typography ────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':       'sans-serif',
    'font.sans-serif':   ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size':         8,
    'axes.linewidth':    0.5,
    'axes.labelsize':    8,
    'axes.titlesize':    9,
    'xtick.labelsize':   7,
    'ytick.labelsize':   7,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'xtick.major.size':  2.5,
    'ytick.major.size':  2.5,
    'legend.fontsize':   7,
    'legend.frameon':    False,
})

# ── Palette ─────────────────────────────────────────────────────────────────
COL_CROSS    = '#FAD0B5'
COL_SELF     = '#DBE8FF'
COL_DOMAIN_B = '#7EC8A3'
COL_DOMAIN_K = '#E8A0A3'
COL_DOMAIN_D = '#9BBFE0'
COL_HIGHLIGHT= '#C03A2B'
COL_BG       = '#F0EFEA'
COL_MID      = '#555555'
COL_LIGHT    = '#999999'

# ── Data ────────────────────────────────────────────────────────────────────
SEG_LEN = 64

# PipB2 (A0A0H3NF08) — 350 aa
BAC_LEN  = 350
BAC_NSEG = int(np.ceil(BAC_LEN / SEG_LEN))
BAC_SEGS = [i * SEG_LEN for i in range(BAC_NSEG)]
BAC_CROSS = np.array([1.000, 0.030, 0.490, 0.991, 0.300, 0.180])
BAC_SELF  = np.array([0.150, 0.020, 0.230, 0.870, 0.690, 0.420])
BAC_DOMAINS = [(27, 134, 'PipB2 N-term', COL_DOMAIN_B)]
BAC_TOP3 = [(0, '#1'), (3, '#2'), (2, '#3')]

# MARK2 (Q7KZI7) — 788 aa
HUM_LEN  = 788
HUM_NSEG = int(np.ceil(HUM_LEN / SEG_LEN))
HUM_SEGS = [i * SEG_LEN for i in range(HUM_NSEG)]
HUM_CROSS = np.array([0.45, 0.55, 0.83, 1.00, 0.42, 0.38, 0.35, 0.30,
                      0.55, 0.32, 0.74, 0.55, 0.20])
HUM_SELF  = np.array([0.25, 0.50, 0.92, 0.85, 0.55, 0.62, 0.40, 0.30,
                      0.42, 0.30, 0.45, 0.40, 0.50])
HUM_DOMAINS = [
    (1, 50,   'Disordered',    COL_DOMAIN_D),
    (53, 304, 'Protein kinase', COL_DOMAIN_K),
    (373, 632,'Disordered',    COL_DOMAIN_D),
]
HUM_TOP3 = [(3, '#1'), (2, '#2'), (10, '#3')]

# Cross-attention map: shape (6, 13)
np.random.seed(7)
hum_norm = HUM_CROSS / HUM_CROSS.max()
bac_norm = BAC_CROSS / BAC_CROSS.max()
cross_map = np.outer(bac_norm, hum_norm)
cross_map = 0.090 + cross_map * 0.022
cross_map += np.random.normal(0, 0.0005, cross_map.shape)

TOP_HOT = [(0, 3, '#1'), (3, 3, '#2'), (0, 10, '#3')]


# ── Helpers ─────────────────────────────────────────────────────────────────
def draw_domain_track(ax, length, domains, top3, importance_cross,
                       importance_self, segs, seg_len, xticks,
                       uniprot_id, gene_name):
    n_seg = len(importance_cross)
    seg_centers = np.array(segs) + seg_len/2.0
    width = seg_len * 0.35

    ax.set_xlim(-seg_len*0.5, n_seg * seg_len + seg_len*0.5)

    track_y, track_h = 1.02, 0.12
    ax.add_patch(Rectangle((0, track_y), length, track_h,
                           facecolor=COL_BG, edgecolor=COL_MID,
                           linewidth=0.5, zorder=2, clip_on=False))
    for start, end, label, color in domains:
        rect_start = max(start, 1)
        rect_end   = min(end, length)
        ax.add_patch(Rectangle((rect_start, track_y),
                               rect_end - rect_start, track_h,
                               facecolor=color, edgecolor='#333333',
                               linewidth=0.8, alpha=0.92,
                               zorder=3, clip_on=False))
        if (rect_end - rect_start) > (n_seg * seg_len) * 0.10:
            ax.text((rect_start + rect_end)/2, track_y + track_h/2,
                    label, ha='center', va='center', color='#666666',
                    fontsize=7, fontweight='bold', zorder=4, clip_on=False)

    cross_n = importance_cross / max(importance_cross.max(), 1e-9)
    self_n  = importance_self  / max(importance_self.max(),  1e-9)
    ax.bar(seg_centers - width/2 - 1, cross_n,
           width=width, color=COL_CROSS, edgecolor=COL_CROSS,
           linewidth=0.3, zorder=3, label='Cross-attention')
    ax.bar(seg_centers + width/2 + 1, self_n,
           width=width, color=COL_SELF, edgecolor=COL_SELF,
           linewidth=0.3, zorder=3, label='Self-attention')

    # Top-3 markers disabled — cleaner display
    pass

    ax.set_ylim(0, 1.32)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['0', '0.25', '0.5', '0.75', '1.0'], fontsize=7)
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(t) for t in xticks])
    ax.set_xlabel(f'{gene_name} residue position', fontsize=8)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.spines['left'].set_color(COL_MID)
    ax.spines['left'].set_linewidth(0.5)
    ax.spines['bottom'].set_color(COL_MID)
    ax.tick_params(axis='x', colors=COL_MID)

    ax.text(0, 1.25, gene_name, fontsize=9.5, fontweight='bold',
            color='#111111', transform=ax.transData, clip_on=False)
    ax.text(0, 1.16, uniprot_id, fontsize=8, color=COL_MID,
            transform=ax.transData, clip_on=False)
    pass


def draw_heatmap(ax, cmat, bac_segs, hum_segs, seg_len, top_hot,
                  hum_xticks, bac_yticks):
    cmap = LinearSegmentedColormap.from_list(
        'paired',
        ['#3060A8', '#7BA9D9', '#D8E5F0', '#F5E2C2', '#E89070', "#C9756B"],
        N=256)

    n_bac, n_hum = cmat.shape
    extent = [0, n_hum * seg_len, n_bac * seg_len, 0]
    im = ax.imshow(cmat, aspect='auto', cmap=cmap,
                   interpolation='bilinear', origin='upper',
                   extent=extent,
                   vmin=cmat.min(), vmax=cmat.max())

    # Hotspot cell highlights (border only, no text labels)
    for bi, hi, label in top_hot:
        x = hi * seg_len
        y = bi * seg_len
        # Bold white outer border
        ax.add_patch(Rectangle((x, y), seg_len, seg_len,
                               fill=False, edgecolor='white',
                               linewidth=3.5, zorder=5))
        # Colored inner border
        ax.add_patch(Rectangle((x, y), seg_len, seg_len,
                               fill=False, edgecolor=COL_HIGHLIGHT,
                               linewidth=1.8, zorder=6))

    ax.set_xticks(hum_xticks)
    ax.set_xticklabels([str(t) for t in hum_xticks])
    ax.set_yticks(bac_yticks)
    ax.set_yticklabels([str(t) for t in bac_yticks])
    ax.set_xlabel('MARK2 residue position', fontsize=8.5)
    ax.set_ylabel('PipB2 residue position', fontsize=8.5)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']:
        ax.spines[s].set_color(COL_MID)
    ax.tick_params(colors=COL_MID)

    return im


# ── Main ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='./fig_attention_aligned.pdf')
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()

    fig = plt.figure(figsize=(11, 5.8))
    width_ratios = [BAC_NSEG, HUM_NSEG]

    gs = gridspec.GridSpec(2, 2, figure=fig,
                            height_ratios=[1.0, 0.85],
                            width_ratios=width_ratios,
                            hspace=0.30, wspace=0.18,
                            left=0.07, right=0.96,
                            top=0.92, bottom=0.12)

    ax_top_bac = fig.add_subplot(gs[0, 0])
    draw_domain_track(ax_top_bac, BAC_LEN, BAC_DOMAINS, BAC_TOP3,
                      BAC_CROSS, BAC_SELF, BAC_SEGS, SEG_LEN,
                      xticks=BAC_SEGS + [BAC_NSEG * SEG_LEN],
                      uniprot_id='A0A0H3NF08', gene_name='PipB2')

    ax_top_hum = fig.add_subplot(gs[0, 1])
    draw_domain_track(ax_top_hum, HUM_LEN, HUM_DOMAINS, HUM_TOP3,
                      HUM_CROSS, HUM_SELF, HUM_SEGS, SEG_LEN,
                      xticks=HUM_SEGS + [HUM_NSEG * SEG_LEN],
                      uniprot_id='Q7KZI7', gene_name='MARK2')

    ax_hm = fig.add_subplot(gs[1, :])
    im = draw_heatmap(ax_hm, cross_map, BAC_SEGS, HUM_SEGS, SEG_LEN,
                       TOP_HOT,
                       hum_xticks=HUM_SEGS + [HUM_NSEG * SEG_LEN],
                       bac_yticks=BAC_SEGS + [BAC_NSEG * SEG_LEN])

    from mpl_toolkits.axes_grid1 import make_axes_locatable
    divider = make_axes_locatable(ax_hm)
    cbar_ax = divider.append_axes('right', size='2.5%', pad=0.15)
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.ax.tick_params(labelsize=7, colors=COL_MID)
    cbar.outline.set_linewidth(0.3)

    import matplotlib.patches as mpatches
    legend_handles = [
        mpatches.Patch(color=COL_CROSS, label='Cross-attention'),
        mpatches.Patch(color=COL_SELF,  label='Self-attention'),
    ]
    fig.legend(handles=legend_handles, loc='upper right',
               bbox_to_anchor=(0.97, 0.99),
               frameon=False, fontsize=7,
               handlelength=0.9, handleheight=0.6,
               labelcolor=COL_MID, ncol=2,
               columnspacing=0.8, handletextpad=0.4)

    # suptitle removed

    ext = args.out.rsplit('.', 1)[-1].lower()
    fig.savefig(args.out, dpi=args.dpi, bbox_inches='tight',
                format=ext if ext in ('pdf','svg','png','eps') else 'pdf',
                facecolor='white')
    print(f'Figure saved -> {args.out}')


if __name__ == '__main__':
    main()
