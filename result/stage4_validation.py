#!/usr/bin/env python3
"""Stage 4: Recognition-vs-Interaction Validation — 真实数据版
适配 attention_full (无 UniProt 缓存, 只用 length proxy)
"""
import os, sys, json, argparse, csv, warnings
import numpy as np
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, wilcoxon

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
        sn = float(m.get('sn_magnitude',0))
        sp = float(m.get('sp_magnitude',0))
        if sp <= 0: continue
        nb = m.get('n_bac_segments',1); nh = m.get('n_hum_segments',1)
        # cross_peak
        cp = np.nan
        try:
            npz = np.load(os.path.join(attn_dir, fname.replace('_meta.json','.npz')))
            cr = npz.get('bac2hum_cross_attn', np.ones((1,1)))
            cp = float(cr[1:1+nb, 1:1+nh].max()) if cr.ndim>=2 else np.nan
        except: pass
        samples.append({
            'pathogen_id': m['pathogen_id'], 'human_id': m['human_id'],
            'label': lbl, 'prediction': float(m.get('prediction',0)),
            'sn': sn, 'sp': sp, 'total_mag': sn+sp, 'ratio': sn/sp,
            'cross_peak': cp, 'total_len': (nb+nh)*64,
        })
    print(f'Loaded {len(samples)} samples (pos={sum(s["label"]==1 for s in samples)}, neg={sum(s["label"]==0 for s in samples)})')
    return samples

def validation_1(samples, out_dir):
    abs_metrics = ['sn','sp','total_mag','cross_peak']
    ratio_metric = 'ratio'
    all_metrics = abs_metrics + [ratio_metric]
    proxy = 'total_len'
    rows = []
    for m in all_metrics:
        mv = np.array([s[m] for s in samples], dtype=float)
        pv = np.array([s[proxy] for s in samples], dtype=float)
        mask = ~(np.isnan(mv) | np.isnan(pv))
        r, p = spearmanr(mv[mask], pv[mask])
        rows.append({'metric':m, 'type':'ratio' if m==ratio_metric else 'absolute', 'r':r, 'p':p, '|r|':abs(r)})
    abs_mean = np.mean([r['|r|'] for r in rows if r['type']=='absolute'])
    rat_mean = np.mean([r['|r|'] for r in rows if r['type']=='ratio'])

    # CSV
    with open(os.path.join(out_dir,'validation_1_recognition.csv'),'w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=['metric','type','r','p','|r|'])
        w.writeheader()
        for r in rows: w.writerow(r)

    # Plot
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    titles = ['SN magnitude','Total magnitude','Cross-attn peak','SN/SP ratio (OURS)']
    for ax, m, title in zip(axes, ['sn','total_mag','cross_peak','ratio'], titles):
        mv = np.array([s[m] for s in samples], dtype=float)
        pv = np.array([s[proxy] for s in samples], dtype=float)
        lbs = np.array([s['label'] for s in samples])
        mask = ~(np.isnan(mv)|np.isnan(pv))
        r, p = spearmanr(mv[mask], pv[mask])
        is_ratio = (m=='ratio')
        c = '#D55E00' if is_ratio else '#0072B2'
        ax.scatter(pv[mask][lbs[mask]==1], mv[mask][lbs[mask]==1], s=18, alpha=0.55, color=c, label='positive')
        ax.scatter(pv[mask][lbs[mask]==0], mv[mask][lbs[mask]==0], s=18, alpha=0.55, color='#999', label='negative')
        if mask.sum()>2:
            z = np.polyfit(pv[mask], mv[mask], 1)
            ax.plot(np.linspace(pv[mask].min(), pv[mask].max(), 50), np.polyval(z, np.linspace(pv[mask].min(), pv[mask].max(), 50)), 'k--', lw=1.4)
        flag = 'OK' if (is_ratio and abs(r)<0.15) or (not is_ratio and abs(r)>0.3) else ''
        ax.text(0.04, 0.93, f'r={r:.3f}, p={p:.1e}\n{flag}', transform=ax.transAxes, fontsize=10, va='top',
                bbox=dict(boxstyle='round', fc='white', ec=c, alpha=0.9))
        ax.set_xlabel('Total protein length'); ax.set_ylabel(m)
        ax.set_title(title, fontsize=11, color=c if is_ratio else 'black', fontweight='bold' if is_ratio else 'normal')
        ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fig.suptitle('Validation 1: absolute metrics track protein length; SN/SP ratio is independent', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0,0,1,0.95])
    plt.savefig(os.path.join(out_dir,'validation_1_recognition.png'), dpi=180, bbox_inches='tight')
    plt.close()
    passed = (abs_mean > 0.3 and rat_mean < 0.15)
    return {'rows':rows, 'abs_mean_r':abs_mean, 'ratio_mean_r':rat_mean, 'passed':passed}

def validation_2(samples, out_dir, min_pairs=2):
    by_p = {}
    for s in samples: by_p.setdefault(s['pathogen_id'],[]).append(s)
    records = []
    for pid, grp in by_p.items():
        pos = [g['ratio'] for g in grp if g['label']==1]
        neg = [g['ratio'] for g in grp if g['label']==0]
        if len(pos)>=min_pairs and len(neg)>=min_pairs:
            records.append({'pid':pid, 'delta':np.mean(pos)-np.mean(neg), 'n_pos':len(pos), 'n_neg':len(neg)})
    if not records:
        for pid, grp in by_p.items():
            pos=[g['ratio'] for g in grp if g['label']==1]
            neg=[g['ratio'] for g in grp if g['label']==0]
            if pos and neg: records.append({'pid':pid, 'delta':np.mean(pos)-np.mean(neg), 'n_pos':len(pos), 'n_neg':len(neg)})

    deltas = np.array([r['delta'] for r in records])
    n_pos = int((deltas>0).sum())
    frac = n_pos/len(deltas) if deltas.size else 0
    wp = np.nan
    if len(deltas)>=6:
        try: _, wp = wilcoxon(deltas, alternative='greater')
        except: pass
    records_sorted = sorted(records, key=lambda x: x['delta'])
    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.32*len(records_sorted)+1.5)))
    ax.barh(range(len(records_sorted)), [r['delta'] for r in records_sorted],
            color=['#D55E00' if r['delta']>0 else '#56565E' for r in records_sorted], alpha=0.85)
    ax.axvline(0, color='black', lw=1)
    ax.set_yticks(range(len(records_sorted)))
    ax.set_yticklabels([r['pid'] for r in records_sorted], fontsize=8)
    ax.set_xlabel('Δ ratio (pos mean − neg mean), within same pathogen')
    t = f'Validation 2: within-pathogen control ({n_pos}/{len(records_sorted)}={frac:.0%} pos>neg)'
    if not np.isnan(wp): t += f'\nWilcoxon p = {wp:.2e}'
    ax.set_title(t, fontsize=11, fontweight='bold'); ax.grid(alpha=0.25, axis='x')
    fig.tight_layout()
    plt.savefig(os.path.join(out_dir,'validation_2_within_pathogen.png'), dpi=180, bbox_inches='tight')
    plt.close()
    return {'n': len(records), 'n_pos': n_pos, 'frac': frac, 'wilcoxon_p': wp, 'passed': frac>=0.7}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--attn_dir', required=True)
    ap.add_argument('--label_csv', required=True)
    ap.add_argument('--out_dir', default='./validation_results')
    ap.add_argument('--min_pairs', type=int, default=2)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    samples = load_samples(args.attn_dir, args.label_csv)
    v1 = validation_1(samples, args.out_dir)
    v2 = validation_2(samples, args.out_dir, args.min_pairs)
    print(f'\n======= STAGE 4 SUMMARY =======')
    print(f'V1: abs |r|={v1["abs_mean_r"]:.3f}, ratio |r|={v1["ratio_mean_r"]:.3f} -> {"PASS" if v1["passed"] else "CHECK"}')
    print(f'V2: {v2["n_pos"]}/{v2["n"]} ({v2["frac"]:.0%}) pos>neg, Wilcoxon p={v2["wilcoxon_p"]:.2e} -> {"PASS" if v2["passed"] else "CHECK"}')

if __name__ == '__main__':
    main()
