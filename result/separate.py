#!/usr/bin/env python3
"""Fig 7 panels A–E saved as separate figures"""
import os, json, csv, warnings
import numpy as np
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, wilcoxon

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'svg.fonttype': 'none', 'pdf.fonttype': 42, 'font.size': 10,
})

OUT_DIR   = r'G:\HPInet\newdate\paper_figures'
ATTN_DIR  = r'G:\HPInet\newdate\attention_full'
LABEL_CSV = r'G:\HPInet\mode\results\test_set.csv'

C_POS = '#FFA07A'; C_NEG = '#999999'; C_RATIO = '#6BAED6'
C_BAR_POS = '#E07B00'; C_BAR_NEG = '#888888'


def load_samples(attn_dir, label_csv):
    label_map = {}
    with open(label_csv) as f:
        for row in csv.DictReader(f):
            label_map[(row['pathogen_protein_id'].strip(), row['human_protein_id'].strip())] = int(row['label'])
    samples = []
    for fname in os.listdir(attn_dir):
        if not fname.endswith('_meta.json'): continue
        with open(os.path.join(attn_dir, fname)) as fp: m = json.load(fp)
        key = (m.get('pathogen_id',''), m.get('human_id',''))
        lbl = label_map.get(key)
        if lbl is None: continue
        sn, sp = float(m.get('sn_magnitude',0)), float(m.get('sp_magnitude',0))
        if sp <= 0: continue
        nb, nh = m.get('n_bac_segments',1), m.get('n_hum_segments',1)
        cp = np.nan
        try:
            npz = np.load(os.path.join(attn_dir, fname.replace('_meta.json','.npz')))
            cr = npz.get('bac2hum_cross_attn', np.ones((1,1)))
            cp = float(cr[1:1+nb, 1:1+nh].max()) if cr.ndim>=2 else np.nan
        except: pass
        samples.append({'pathogen_id': m['pathogen_id'], 'human_id': m['human_id'],
                        'label':lbl, 'sn':sn, 'sp':sp, 'total_mag':sn+sp,
                        'ratio':sn/sp, 'cross_peak':cp, 'total_len':(nb+nh)*64})
    return samples


def draw_scatter(samples, metric, title, ylabel, out_name, is_ratio=False):
    proxy = 'total_len'
    mv  = np.array([s[metric] for s in samples], dtype=float)
    pv  = np.array([s[proxy]  for s in samples], dtype=float)
    lbs = np.array([s['label'] for s in samples])
    mask = ~(np.isnan(mv) | np.isnan(pv))
    r, p = spearmanr(mv[mask], pv[mask])

    fig, ax = plt.subplots(figsize=(5, 4.5))
    if is_ratio:
        ax.scatter(pv[mask][lbs[mask]==0], mv[mask][lbs[mask]==0], s=14, alpha=0.45, color=C_NEG, label='Negative')
        ax.scatter(pv[mask][lbs[mask]==1], mv[mask][lbs[mask]==1], s=14, alpha=0.65, color=C_RATIO, label='Positive')
    else:
        ax.scatter(pv[mask][lbs[mask]==0], mv[mask][lbs[mask]==0], s=14, alpha=0.45, color=C_NEG, label='Negative')
        ax.scatter(pv[mask][lbs[mask]==1], mv[mask][lbs[mask]==1], s=14, alpha=0.65, color=C_POS, label='Positive')
    if mask.sum()>2:
        z = np.polyfit(pv[mask], mv[mask], 1)
        xr = np.linspace(pv[mask].min(), pv[mask].max(), 100)
        ax.plot(xr, np.polyval(z, xr), 'k--', lw=1.3)

    ax.set_xlabel('Total protein length (aa)')
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, color='black')
    ax.legend(fontsize=9, loc='lower right')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.18)

    base = os.path.join(OUT_DIR, out_name)
    fig.savefig(base + '.png', dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(base + '.pdf', bbox_inches='tight', facecolor='white')
    fig.savefig(base + '.svg', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  {out_name}: |r|={abs(r):.3f}, p={p:.2e}')


def draw_bar(samples, min_pairs=2):
    by_p = {}
    for s in samples: by_p.setdefault(s['pathogen_id'],[]).append(s)
    records = []
    for pid, grp in by_p.items():
        pos=[g['ratio'] for g in grp if g['label']==1]
        neg=[g['ratio'] for g in grp if g['label']==0]
        if len(pos)>=min_pairs and len(neg)>=min_pairs:
            records.append({'pid':pid, 'delta':np.mean(pos)-np.mean(neg), 'n_pos':len(pos), 'n_neg':len(neg)})
    if not records:
        for pid, grp in by_p.items():
            pos=[g['ratio'] for g in grp if g['label']==1]
            neg=[g['ratio'] for g in grp if g['label']==0]
            if pos and neg:
                records.append({'pid':pid, 'delta':np.mean(pos)-np.mean(neg), 'n_pos':len(pos), 'n_neg':len(neg)})
    deltas=np.array([r['delta'] for r in records])
    n_total=len(records); n_pos=int((deltas>0).sum()); frac=n_pos/n_total if n_total else 0
    wp=np.nan
    if len(deltas)>=6:
        try: _,wp=wilcoxon(deltas, alternative='greater')
        except: pass
    records_sorted=sorted(records, key=lambda x:x['delta'])
    colors=[C_BAR_POS if r['delta']>0 else C_BAR_NEG for r in records_sorted]

    fig, ax = plt.subplots(figsize=(10, max(4,0.32*n_total+1.5)))
    ax.barh(range(len(records_sorted)), [r['delta'] for r in records_sorted], color=colors, alpha=0.88, height=0.72)
    ax.axvline(0, color='black', lw=1.2)
    ax.set_yticks(range(len(records_sorted)))
    ax.set_yticklabels([r['pid'] for r in records_sorted], fontsize=6.5, fontfamily='monospace')
    ax.set_xlabel(r'$\Delta$ SN/SP ratio  (pos mean $-$ neg mean)')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.18, axis='x')
    t = f'({n_pos}/{n_total} = {frac:.0%}  pos > neg)'
    if not np.isnan(wp): t += f'   Wilcoxon p = {wp:.2e}'
    ax.set_title(t, fontsize=12, color='black', loc='left')

    base = os.path.join(OUT_DIR, 'Fig7e_within_pathogen')
    fig.savefig(base + '.png', dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(base + '.pdf', bbox_inches='tight', facecolor='white')
    fig.savefig(base + '.svg', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  Fig7e: {n_pos}/{n_total} ({frac:.0%}) pos>neg, p={wp:.2e}')


def main():
    samples = load_samples(ATTN_DIR, LABEL_CSV)
    print(f'Loaded {len(samples)} samples\n')

    draw_scatter(samples, 'sn',        'SN magnitude',   'sn',        'Fig7a_sn_scatter',        False)
    draw_scatter(samples, 'total_mag', 'Total magnitude', 'total mag', 'Fig7b_total_mag_scatter',  False)
    draw_scatter(samples, 'cross_peak','Cross-attn peak', 'cross peak','Fig7c_cross_peak_scatter', False)
    draw_scatter(samples, 'ratio',     'SN/SP ratio',     'ratio',     'Fig7d_snsp_ratio_scatter', True)
    draw_bar(samples, min_pairs=2)
    print(f'\nSaved: {OUT_DIR}/')


if __name__ == '__main__':
    main()
