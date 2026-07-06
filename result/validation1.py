#!/usr/bin/env python3
"""Fig 7a: 2x2 scatter — Absolute metrics track protein length; SN/SP ratio is independent"""
import os, json, csv, warnings
import numpy as np
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'svg.fonttype': 'none',
    'pdf.fonttype': 42,
    'font.size': 10,
})

OUT_DIR  = r'G:\HPInet\newdate\paper_figures'
ATTN_DIR = r'G:\HPInet\newdate\attention_full'
LABEL_CSV = r'G:\HPInet\mode\results\test_set.csv'


def load_samples(attn_dir, label_csv):
    label_map = {}
    with open(label_csv) as f:
        for row in csv.DictReader(f):
            label_map[(row['pathogen_protein_id'].strip(),
                       row['human_protein_id'].strip())] = int(row['label'])
    samples = []
    for fname in os.listdir(attn_dir):
        if not fname.endswith('_meta.json'): continue
        with open(os.path.join(attn_dir, fname)) as fp: m = json.load(fp)
        key = (m.get('pathogen_id', ''), m.get('human_id', ''))
        lbl = label_map.get(key)
        if lbl is None: continue
        sn = float(m.get('sn_magnitude', 0))
        sp = float(m.get('sp_magnitude', 0))
        if sp <= 0: continue
        nb = m.get('n_bac_segments', 1); nh = m.get('n_hum_segments', 1)
        cp = np.nan
        try:
            npz = np.load(os.path.join(attn_dir, fname.replace('_meta.json', '.npz')))
            cr = npz.get('bac2hum_cross_attn', np.ones((1, 1)))
            cp = float(cr[1:1+nb, 1:1+nh].max()) if cr.ndim >= 2 else np.nan
        except: pass
        samples.append({
            'label': lbl,
            'sn': sn, 'sp': sp, 'total_mag': sn+sp, 'ratio': sn/sp,
            'cross_peak': cp, 'total_len': (nb+nh)*64,
        })
    return samples


def main():
    samples = load_samples(ATTN_DIR, LABEL_CSV)
    print(f'Loaded {len(samples)} samples (pos={sum(s["label"]==1 for s in samples)}, '
          f'neg={sum(s["label"]==0 for s in samples)})\n')

    proxy = 'total_len'
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    titles  = ['SN magnitude', 'Total magnitude', 'Cross-attn peak', 'SN/SP ratio']
    metrics = ['sn', 'total_mag', 'cross_peak', 'ratio']

    for ax, m, title in zip(axes, metrics, titles):
        mv = np.array([s[m] for s in samples], dtype=float)
        pv = np.array([s[proxy] for s in samples], dtype=float)
        lbs = np.array([s['label'] for s in samples])
        mask = ~(np.isnan(mv) | np.isnan(pv))
        r, p = spearmanr(mv[mask], pv[mask])
        is_ratio = (m == 'ratio')
        c = "#71C7E9" if is_ratio else '#F4A460'

        ax.scatter(pv[mask][lbs[mask] == 1], mv[mask][lbs[mask] == 1],
                   s=18, alpha=0.55, color=c, label='Positive')
        ax.scatter(pv[mask][lbs[mask] == 0], mv[mask][lbs[mask] == 0],
                   s=18, alpha=0.55, color='#999', label='Negative')
        if mask.sum() > 2:
            z = np.polyfit(pv[mask], mv[mask], 1)
            ax.plot(np.linspace(pv[mask].min(), pv[mask].max(), 50),
                    np.polyval(z, np.linspace(pv[mask].min(), pv[mask].max(), 50)),
                    'k--', lw=1.4)

        ax.set_xlabel('Total protein length (aa)', fontsize=10)
        ax.set_ylabel(m.replace('_', ' '), fontsize=10)
        ax.set_title(title, fontsize=12, color='black')
        ax.legend(fontsize=8, loc='lower right')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(alpha=0.2)


    base = os.path.join(OUT_DIR, 'Fig7a_validation1')
    fig.savefig(base + '.png', dpi=400, bbox_inches='tight', facecolor='white')
    fig.savefig(base + '.pdf', bbox_inches='tight', facecolor='white')
    fig.savefig(base + '.svg', bbox_inches='tight', facecolor='white')
    plt.close(fig)

    print("Fig 7a — Validation 1:")
    for m in ['sn', 'sp', 'total_mag', 'cross_peak', 'ratio']:
        mv = np.array([s[m] for s in samples], dtype=float)
        pv = np.array([s[proxy] for s in samples], dtype=float)
        mask = ~(np.isnan(mv) | np.isnan(pv))
        r, p = spearmanr(mv[mask], pv[mask])
        print(f"  {m:15s}: |r|={abs(r):.3f}, p={p:.2e}")
    print(f'\nSaved: {base}.{{png,pdf,svg}}')


if __name__ == '__main__':
    main()
