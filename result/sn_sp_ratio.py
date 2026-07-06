#!/usr/bin/env python3
"""
Figure 6: SN/SP Ratio 作为 PPI 特异性可解释信号的完整证据

四个 panel:
 a

用法:
  python make_figure_6_sn_sp_ratio.py \
    --attn_dir ../attention_full \
    --label_csv ../mode/results/test_set.csv \
    --out figure_6_real.png
"""
import os, sys, json, csv, argparse
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats


def load_data(attn_dir, label_csv):
    """从 _meta.json + test CSV 加载 label/pred/sn/sp"""
    label_map = {}
    with open(label_csv) as f:
        for row in csv.DictReader(f):
            label_map[(row['pathogen_protein_id'].strip(), row['human_protein_id'].strip())] = int(row['label'])

    pos_ratio, pos_pred = [], []
    neg_ratio, neg_pred = [], []

    for fname in os.listdir(attn_dir):
        if not fname.endswith('_meta.json'): continue
        with open(os.path.join(attn_dir, fname)) as fp:
            m = json.load(fp)
        key = (m.get('pathogen_id', ''), m.get('human_id', ''))
        lbl = label_map.get(key)
        if lbl is None: continue
        pred = m.get('prediction', 0)
        sn = m.get('sn_magnitude', 0)
        sp = m.get('sp_magnitude', 0)
        ratio = sn / (sp + 1e-8)
        if lbl == 1:
            pos_ratio.append(ratio); pos_pred.append(pred)
        else:
            neg_ratio.append(ratio); neg_pred.append(pred)

    return (np.array(pos_ratio), np.array(pos_pred),
            np.array(neg_ratio), np.array(neg_pred))


def simple_lowess(x, y, frac=0.4, n_points=50):
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    n = len(xs)
    window = max(10, int(frac * n))
    grid = np.linspace(xs.min(), xs.max(), n_points)
    smoothed = []
    for x0 in grid:
        idx = np.argsort(np.abs(xs - x0))[:window]
        wx, wy = xs[idx], ys[idx]
        w = np.exp(-((wx - x0) ** 2) / (2 * (np.std(wx) + 1e-6) ** 2))
        smoothed.append(np.average(wy, weights=w))
    return grid, np.array(smoothed)


def make_figure(pos_ratio, pos_pred, neg_ratio, neg_pred, metric_table, out_path):
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.30,
                          left=0.07, right=0.97, top=0.92, bottom=0.07)
    POS_C, NEG_C, C_DPF = '#e74c3c', '#3498db', '#238B45'  # red, blue, DPF green

    # =========================================================================
    # Panel A: Diverging bar — domain/hotspot enrichment deviation (top-left)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])

    def wilson(p, n, z=1.96):
        d = 1 + z**2 / n
        c = (p + z**2 / (2 * n)) / d
        m = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
        return c - m, c + m

    rows_bar = [
        ("Hotspot DPF",      20,    0.174, 0.063,  0.015,  2.75, C_DPF),
        ("Hotspot Neg",    1767,    0.205, 0.091,  0.016,  2.26, NEG_C),
        ("Domain DPF",       20,    0.587, 0.268,  0.027,  2.19, C_DPF),
        ("Hotspot Pos",     176,    0.141, 0.073,  0.015,  1.93, POS_C),
        ("Domain Neg",     1767,    0.630, 0.394,  0.025,  1.60, NEG_C),
        ("Domain Pos",      176,    0.574, 0.417,  0.027,  1.38, POS_C),
    ]

    labels_bar = [r[0] for r in rows_bar]
    ns_bar      = np.array([r[1] for r in rows_bar])
    hits_bar    = np.array([r[2] for r in rows_bar])
    rands_bar   = np.array([r[3] for r in rows_bar])
    rsds_bar    = np.array([r[4] for r in rows_bar])
    folds_bar   = np.array([r[5] for r in rows_bar])
    cols_bar    = [r[6] for r in rows_bar]

    h_lo = np.array([wilson(hits_bar[i], ns_bar[i])[0] for i in range(len(rows_bar))])
    h_hi = np.array([wilson(hits_bar[i], ns_bar[i])[1] for i in range(len(rows_bar))])
    dev   = hits_bar - rands_bar
    dev_lo = h_lo - rands_bar
    dev_hi = h_hi - rands_bar

    y_bar = np.arange(len(rows_bar))

    for i, yi in enumerate(y_bar):
        ax.barh(yi, dev[i], height=0.55, left=0,
                color=cols_bar[i], alpha=0.82, edgecolor='white', zorder=2)
        ax.errorbar(dev[i], yi,
                    xerr=[[dev[i] - dev_lo[i]], [dev_hi[i] - dev[i]]],
                    fmt='none', ecolor='#333', elinewidth=1.3,
                    capsize=4, zorder=3)
        label_text = f"+{dev[i]*100:.1f} pp  {folds_bar[i]:.2f}x"
        ci_right = dev_hi[i]
        XMAX_D = max(dev_hi.max(), 0.55) * 1.15
        if ci_right + 0.10 < XMAX_D:
            ax.text(ci_right + 0.008, yi, label_text,
                    va='center', ha='left',
                    fontsize=8, color=cols_bar[i], fontweight='bold')
        else:
            ax.text(dev[i] - 0.008, yi, label_text,
                    va='center', ha='right',
                    fontsize=8, color='white', fontweight='bold')

    avg_sd = np.mean(rsds_bar)
    ax.axvspan(0, 1.96 * avg_sd, alpha=0.10, color='gray', zorder=1)
    ax.axvline(0, color='#555', lw=1.4, zorder=4)
    ax.text(1.96 * avg_sd + 0.005, len(y_bar) - 0.25,
            f"Random noise\n(+/-1.96SD = +/-{1.96*avg_sd:.3f})",
            ha='left', va='top', fontsize=7.5, color='#666', style='italic')

    ax.set_yticks(y_bar)
    ax.set_yticklabels(labels_bar, fontsize=9)
    ax.set_xlabel("Deviation from random baseline (pp)", fontsize=10)
    ax.set_title('A. Domain / hotspot enrichment: model vs random baseline',
                 fontsize=12, loc='left', fontweight='bold')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    from matplotlib.patches import Patch as mpatches
    legend_bar = [
        mpatches(fc=POS_C, alpha=0.85, label=f'Positive (n=176)'),
        mpatches(fc=NEG_C, alpha=0.85, label=f'Negative (n=1,767)'),
        mpatches(fc=C_DPF, alpha=0.85, label=f'DPF high-conf (n=20)'),
        mpatches(fc='gray', alpha=0.18, label='Random noise band'),
    ]
    ax.legend(handles=legend_bar, fontsize=7.5, loc='lower right',
              framealpha=0.93, edgecolor='#ccc')

    # =========================================================================
    # Panel B: Violin plot — SN/SP ratio distribution (top-right)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 1])
    parts = ax.violinplot([pos_ratio, neg_ratio], positions=[1, 2],
                          showmeans=False, showmedians=True, widths=0.7)
    for pc, color in zip(parts['bodies'], [POS_C, NEG_C]):
        pc.set_facecolor(color); pc.set_alpha(0.65)
        pc.set_edgecolor('black'); pc.set_linewidth(1)
    for key in ['cmedians', 'cmaxes', 'cmins', 'cbars']:
        if key in parts: parts[key].set_color('black'); parts[key].set_linewidth(1.2)
    for i, (data, c) in enumerate([(pos_ratio, POS_C), (neg_ratio, NEG_C)]):
        x_jit = (i + 1) + np.random.normal(0, 0.04, len(data))
        ax.scatter(x_jit, data, s=8, color=c, alpha=0.4, edgecolor='black', linewidth=0.2, zorder=3)
    ax.scatter([1, 2], [pos_ratio.mean(), neg_ratio.mean()], s=80, marker='D', color='black', zorder=5)
    ax.annotate(f'{pos_ratio.mean():.3f}', xy=(1, pos_ratio.mean()),
                xytext=(1.15, pos_ratio.mean()), fontsize=9, va='center', fontweight='bold')
    ax.annotate(f'{neg_ratio.mean():.3f}', xy=(2, neg_ratio.mean()),
                xytext=(2.15, neg_ratio.mean()), fontsize=9, va='center', fontweight='bold')
    _, p_val = stats.mannwhitneyu(pos_ratio, neg_ratio, alternative='greater')
    p_str = f'p = {p_val:.2e}'
    ax.axhline(1.0, color='gray', linestyle=':', alpha=0.6)
    ax.set_xticks([1, 2])
    ax.set_xticklabels([f'Positive\n(n={len(pos_ratio)})', f'Negative\n(n={len(neg_ratio)})'], fontsize=10)
    ax.set_ylabel('SN / SP path magnitude ratio', fontsize=11)
    ax.set_title('B. SN/SP ratio distribution (full test set)', fontsize=12, loc='left', fontweight='bold')
    y_top = max(pos_ratio.max(), neg_ratio.max())
    ax.plot([1, 1, 2, 2], [y_top*1.03, y_top*1.05, y_top*1.05, y_top*1.03], color='black', linewidth=1)
    ax.text(1.5, y_top*1.06, f'*** {p_str}', ha='center', fontsize=10, fontweight='bold')
    ax.set_xlim(0.5, 2.8); ax.set_ylim(min(pos_ratio.min(), neg_ratio.min())*0.97, y_top*1.12)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    # =========================================================================
    # Panel C: High-confidence subset histogram (bottom-left)
    # =========================================================================
    ax = fig.add_subplot(gs[1, 0])
    pos_hi = pos_ratio[pos_pred > 0.7]
    neg_hi = neg_ratio[neg_pred < 0.3]
    bins = np.linspace(min(pos_hi.min(), neg_hi.min()) - 0.02, max(pos_hi.max(), neg_hi.max()) + 0.02, 30)
    ax.hist(neg_hi, bins=bins, alpha=0.55, color=NEG_C, edgecolor='black', linewidth=0.4,
            label=f'High-conf negative (pred<0.3) n={len(neg_hi)}, mu={neg_hi.mean():.3f}')
    ax.hist(pos_hi, bins=bins, alpha=0.65, color=POS_C, edgecolor='black', linewidth=0.4,
            label=f'High-conf positive (pred>0.7) n={len(pos_hi)}, mu={pos_hi.mean():.3f}')
    ax.axvline(pos_hi.mean(), color=POS_C, linestyle='--', linewidth=2)
    ax.axvline(neg_hi.mean(), color=NEG_C, linestyle='--', linewidth=2)
    if len(pos_hi) > 1 and len(neg_hi) > 1:
        _, p_hi = stats.mannwhitneyu(pos_hi, neg_hi, alternative='greater')
        d_full = pos_ratio.mean() - neg_ratio.mean()
        d_hi = pos_hi.mean() - neg_hi.mean()
        ax.text(0.97, 0.96, f'D(full)={d_full:.3f}  D(hi)={d_hi:.3f}\namp: {d_hi/(d_full+1e-8):.2f}x  p={p_hi:.1e}',
                transform=ax.transAxes, ha='right', va='top', fontsize=9, family='monospace',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='gray', alpha=0.95))
    ax.set_xlabel('SN / SP ratio', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)
    ax.set_title('C. Effect amplification in high-confidence subset', fontsize=12, loc='left', fontweight='bold')
    ax.legend(loc='upper left', fontsize=8.5)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    # =========================================================================
    # Panel D: Scatter + LOWESS — ratio vs confidence (bottom-right)
    # =========================================================================
    ax = fig.add_subplot(gs[1, 1])
    ax.scatter(pos_pred, pos_ratio, s=25, color=POS_C, alpha=0.55, edgecolor='black', linewidth=0.3, label=f'Positive (n={len(pos_pred)})')
    ax.scatter(neg_pred, neg_ratio, s=25, color=NEG_C, alpha=0.55, edgecolor='black', linewidth=0.3, label=f'Negative (n={len(neg_pred)})')
    all_pred = np.concatenate([pos_pred, neg_pred])
    all_ratio = np.concatenate([pos_ratio, neg_ratio])
    gx, gy = simple_lowess(all_pred, all_ratio, frac=0.5)
    ax.plot(gx, gy, color='black', linewidth=2.2, label='LOWESS trend', zorder=5)
    r_all, p_all = stats.spearmanr(all_pred, all_ratio)
    r_pos, _ = stats.spearmanr(pos_pred, pos_ratio)
    r_neg, _ = stats.spearmanr(neg_pred, neg_ratio)
    ax.text(0.02, 0.98, f'Spearman r = {r_all:.3f}, p = {p_all:.1e}\nPos r = {r_pos:.3f}    Neg r = {r_neg:.3f}',
            transform=ax.transAxes, ha='left', va='top', fontsize=9, family='monospace',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='gray', alpha=0.95))
    ax.axhline(1.0, color='gray', linestyle=':', alpha=0.5)
    ax.set_xlabel('Model prediction probability', fontsize=11)
    ax.set_ylabel('SN / SP ratio', fontsize=11)
    ax.set_title('D. Continuous coupling between ratio and confidence', fontsize=12, loc='left', fontweight='bold')
    ax.legend(loc='lower right', fontsize=8.5)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'[OK] saved {out_path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--attn_dir',  required=True, help='_meta.json directory')
    ap.add_argument('--label_csv', required=True, help='test_set.csv with ground truth labels')
    ap.add_argument('--out',       default='figure_6_real.png')
    args = ap.parse_args()

    pos_ratio, pos_pred, neg_ratio, neg_pred = load_data(args.attn_dir, args.label_csv)
    print(f'Real data: pos n={len(pos_ratio)}, neg n={len(neg_ratio)}')

    metric_table = [
        {'name': 'Domain enrichment',  'pos': '1.38x', 'neg': '1.60x',
         'p': '0.000',     'verdict': '✗ inverted', 'winner': False},
        {'name': 'Hotspot enrichment', 'pos': '1.93x', 'neg': '2.26x',
         'p': '0.000',     'verdict': '✗ inverted', 'winner': False},
        {'name': 'Cross-attn peak',    'pos': '0.117', 'neg': '0.137',
         'p': '1.000',     'verdict': '✗',          'winner': False},
        {'name': 'Cross-attn entropy', 'pos': '3.99',  'neg': '3.93',
         'p': '0.643',     'verdict': '✗',          'winner': False},
        {'name': 'DPF gate deviation', 'pos': '0.014', 'neg': '0.017',
         'p': '0.992',     'verdict': '✗',          'winner': False},
        {'name': 'SN magnitude',       'pos': '11.41', 'neg': '12.01',
         'p': '0.999',     'verdict': '✗',          'winner': False},
        {'name': 'SN / SP ratio (ours)', 'pos': '1.053', 'neg': '1.005',
         'p': '2e-13',     'verdict': '✓ strong',   'winner': True},
    ]

    make_figure(pos_ratio, pos_pred, neg_ratio, neg_pred, metric_table, args.out)


if __name__ == '__main__':
    main()
