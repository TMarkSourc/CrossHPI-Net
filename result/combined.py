#!/usr/bin/env python3
"""Fig 7: 2x2 scatter (A-D) + weighted lollipop-bar (E)
E panel: bar thickness reflects sample size (n_pos + n_neg) — statistical weight."""
import os, json, csv, warnings
import numpy as np
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from scipy.stats import spearmanr, wilcoxon

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
    'font.size': 10,
})

OUT_DIR   = r'G:\HPInet\newdate\paper_figures'
ATTN_DIR  = r'G:\HPInet\newdate\attention_full'
LABEL_CSV = r'G:\HPInet\mode\results\test_set.csv'

# ── 配色 ──
C_RATIO   = '#71C7E9'
C_ABS_POS = '#F4A460'
C_NEG     = '#999999'
C_BAR_POS = '#F4A460'
C_BAR_NEG = '#999999'


def load_samples(attn_dir, label_csv):
    label_map = {}
    with open(label_csv) as f:
        for row in csv.DictReader(f):
            label_map[(row['pathogen_protein_id'].strip(),
                       row['human_protein_id'].strip())] = int(row['label'])
    samples = []
    for fname in os.listdir(attn_dir):
        if not fname.endswith('_meta.json'):
            continue
        with open(os.path.join(attn_dir, fname)) as fp:
            m = json.load(fp)
        key = (m.get('pathogen_id', ''), m.get('human_id', ''))
        lbl = label_map.get(key)
        if lbl is None:
            continue
        sn = float(m.get('sn_magnitude', 0))
        sp = float(m.get('sp_magnitude', 0))
        if sp <= 0:
            continue
        nb = m.get('n_bac_segments', 1)
        nh = m.get('n_hum_segments', 1)
        cp = np.nan
        try:
            npz = np.load(os.path.join(attn_dir, fname.replace('_meta.json', '.npz')))
            cr  = npz.get('bac2hum_cross_attn', np.ones((1, 1)))
            cp  = float(cr[1:1+nb, 1:1+nh].max()) if cr.ndim >= 2 else np.nan
        except:
            pass
        samples.append({
            'pathogen_id': m['pathogen_id'],
            'human_id':    m['human_id'],
            'label':       lbl,
            'sn':          sn,
            'sp':          sp,
            'total_mag':   sn + sp,
            'ratio':       sn / sp,
            'cross_peak':  cp,
            'total_len':   (nb + nh) * 64,
        })
    return samples


def draw_scatter_panel(ax, samples, metric, title, ylabel, panel_label):
    proxy = 'total_len'
    mv  = np.array([s[metric] for s in samples], dtype=float)
    pv  = np.array([s[proxy]  for s in samples], dtype=float)
    lbs = np.array([s['label'] for s in samples])
    mask = ~(np.isnan(mv) | np.isnan(pv))

    is_ratio = (metric == 'ratio')
    c = C_RATIO if is_ratio else C_ABS_POS

    ax.scatter(pv[mask][lbs[mask] == 1], mv[mask][lbs[mask] == 1],
               s=18, alpha=0.55, color=c, label='Positive')
    ax.scatter(pv[mask][lbs[mask] == 0], mv[mask][lbs[mask] == 0],
               s=18, alpha=0.55, color=C_NEG, label='Negative')

    if mask.sum() > 2:
        z = np.polyfit(pv[mask], mv[mask], 1)
        xr = np.linspace(pv[mask].min(), pv[mask].max(), 50)
        ax.plot(xr, np.polyval(z, xr), 'k--', lw=1.4)

    ax.set_xlabel('Total protein length (aa)', fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=12, color='black')
    ax.legend(fontsize=8, loc='lower right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.2)

    ax.text(-0.12, 1.05, panel_label, transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='top', ha='left')


def draw_weighted_bar_panel(ax, samples, min_pairs=2):
    """E: 气泡条形——条形高度随样本量(n_pos + n_neg)变化"""
    by_p = {}
    for s in samples:
        by_p.setdefault(s['pathogen_id'], []).append(s)

    records = []
    for pid, grp in by_p.items():
        pos = [g['ratio'] for g in grp if g['label'] == 1]
        neg = [g['ratio'] for g in grp if g['label'] == 0]
        if len(pos) >= min_pairs and len(neg) >= min_pairs:
            records.append({'pid': pid,
                            'delta': np.mean(pos) - np.mean(neg),
                            'n_pos': len(pos), 'n_neg': len(neg)})
    if not records:
        for pid, grp in by_p.items():
            pos = [g['ratio'] for g in grp if g['label'] == 1]
            neg = [g['ratio'] for g in grp if g['label'] == 0]
            if pos and neg:
                records.append({'pid': pid,
                                'delta': np.mean(pos) - np.mean(neg),
                                'n_pos': len(pos), 'n_neg': len(neg)})

    deltas  = np.array([r['delta'] for r in records])
    n_total = len(records)
    n_pos   = int((deltas > 0).sum())
    frac    = n_pos / n_total if n_total else 0
    wp      = np.nan
    if len(deltas) >= 6:
        try:
            _, wp = wilcoxon(deltas, alternative='greater')
        except:
            pass

    records_sorted = sorted(records, key=lambda x: x['delta'])

    # ── 关键：条形高度由 n_total = n_pos + n_neg 决定 ──
    n_totals = np.array([r['n_pos'] + r['n_neg'] for r in records_sorted])
    n_min, n_max = n_totals.min(), n_totals.max()
    # 归一化到 [0.25, 0.85] 范围
    if n_max > n_min:
        heights = 0.25 + (n_totals - n_min) / (n_max - n_min) * 0.60
    else:
        heights = np.full_like(n_totals, 0.55, dtype=float)

    colors = [C_BAR_POS if r['delta'] > 0 else C_BAR_NEG for r in records_sorted]
    y_positions = np.arange(len(records_sorted))

    # 主条形
    bars = ax.barh(y_positions,
                   [r['delta'] for r in records_sorted],
                   color=colors, alpha=0.85,
                   height=heights,
                   edgecolor='white', linewidth=0.5)

    # 端点小圆点（强调条形末端 = 实际 Δ 值）
    for y, r, c in zip(y_positions, records_sorted, colors):
        ax.scatter(r['delta'], y, s=24, color=c, zorder=5,
                   edgecolor='white', linewidth=0.8)

    # 在每个条形右侧标注样本量 (n_pos / n_neg)
    x_max = max(abs(np.array([r['delta'] for r in records_sorted])))
    x_offset = x_max * 0.04
    for y, r in zip(y_positions, records_sorted):
        x_text = r['delta'] + (x_offset if r['delta'] > 0 else -x_offset)
        ha = 'left' if r['delta'] > 0 else 'right'
        ax.text(x_text, y,
                f"({r['n_pos']}+{r['n_neg']})",
                fontsize=6, color='#555', va='center', ha=ha)

    ax.axvline(0, color='black', lw=1.2, zorder=4)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([r['pid'] for r in records_sorted],
                       fontsize=7, fontfamily='monospace')
    ax.set_xlabel(r'$\Delta$ SN/SP ratio  (pos mean $-$ neg mean, within same pathogen)',
                  fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.2, axis='x')

    # 扩展 x 范围给标注留空间
    x_lim = ax.get_xlim()
    ax.set_xlim(x_lim[0] - x_max * 0.12, x_lim[1] + x_max * 0.12)

    title = (f'Within-pathogen control  '
             f'({n_pos}/{n_total} = {frac:.0%} pos > neg)')
    if not np.isnan(wp):
        title += f'   Wilcoxon  p = {wp:.2e}'
    ax.set_title(title, fontsize=12, color='black', loc='left')

    ax.text(-0.05, 1.03, 'E', transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='top', ha='left')

    # 样本量图例（三档参考）
    legend_n = [n_min, int((n_min + n_max) / 2), n_max]
    legend_h = [0.25, 0.55, 0.85]
    handles = [
        Line2D([0], [0], marker='s', color='w',
               markerfacecolor='#888', markersize=h*14, alpha=0.85,
               label=f'n = {n}')
        for n, h in zip(legend_n, legend_h)
    ]
    ax.legend(handles=handles, loc='lower right',
              fontsize=7, title='Sample size\n(pos + neg)',
              title_fontsize=7, frameon=True, framealpha=0.85,
              labelspacing=1.1, borderpad=0.8)

    return {'n': n_total, 'n_pos': n_pos, 'frac': frac, 'wilcoxon_p': wp}


def main():
    samples = load_samples(ATTN_DIR, LABEL_CSV)
    n_pos = sum(s['label'] == 1 for s in samples)
    n_neg = sum(s['label'] == 0 for s in samples)
    print(f'Loaded {len(samples)} samples (pos={n_pos}, neg={n_neg})\n')

    fig = plt.figure(figsize=(22, 10))
    gs  = gridspec.GridSpec(2, 4, figure=fig,
                            height_ratios=[1, 2.0],
                            hspace=0.40, wspace=0.28)

    ax_A = fig.add_subplot(gs[0, 0])
    ax_B = fig.add_subplot(gs[0, 1])
    ax_C = fig.add_subplot(gs[0, 2])
    ax_D = fig.add_subplot(gs[0, 3])
    ax_E = fig.add_subplot(gs[1, :])

    cfg = [
        (ax_A, 'sn',         'SN magnitude',    'sn',         'A'),
        (ax_B, 'total_mag',  'Total magnitude', 'total mag',  'B'),
        (ax_C, 'cross_peak', 'Cross-attn peak', 'cross peak', 'C'),
        (ax_D, 'ratio',      'SN/SP ratio',     'ratio',      'D'),
    ]
    for ax, metric, title, ylabel, lbl in cfg:
        draw_scatter_panel(ax, samples, metric, title, ylabel, lbl)

    stats = draw_weighted_bar_panel(ax_E, samples, min_pairs=2)

    os.makedirs(OUT_DIR, exist_ok=True)
    base = os.path.join(OUT_DIR, 'Fig7_combined_weighted')
    fig.savefig(base + '.png', dpi=400, bbox_inches='tight', facecolor='white')
    fig.savefig(base + '.pdf',            bbox_inches='tight', facecolor='white')
    fig.savefig(base + '.svg',            bbox_inches='tight', facecolor='white')
    plt.close(fig)

    print("Fig 7a — Validation 1 (Spearman):")
    proxy = 'total_len'
    for m in ['sn', 'sp', 'total_mag', 'cross_peak', 'ratio']:
        mv = np.array([s[m] for s in samples], dtype=float)
        pv = np.array([s[proxy] for s in samples], dtype=float)
        mask = ~(np.isnan(mv) | np.isnan(pv))
        r, p = spearmanr(mv[mask], pv[mask])
        print(f"  {m:15s}: |r|={abs(r):.3f}, p={p:.2e}")

    print(f"\nFig 7e — Within-pathogen:  "
          f"{stats['n_pos']}/{stats['n']} ({stats['frac']:.0%}) pos>neg, "
          f"Wilcoxon p={stats['wilcoxon_p']:.2e}")
    print(f"\nSaved: {base}.{{png,pdf,svg}}")


if __name__ == '__main__':
    main()