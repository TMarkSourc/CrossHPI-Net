#!/usr/bin/env python3
"""验证: 绝对值反映识别, 比值反映互作"""
import os, sys, json, argparse, csv
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

def load_data(attn_dir, label_csv):
    label_map = {}
    with open(label_csv) as f:
        for row in csv.DictReader(f):
            label_map[(row['pathogen_protein_id'].strip(), row['human_protein_id'].strip())] = int(row['label'])

    samples = []
    for fname in os.listdir(attn_dir):
        if not fname.endswith('_meta.json'): continue
        with open(os.path.join(attn_dir, fname)) as fp: m = json.load(fp)
        key = (m.get('pathogen_id', ''), m.get('human_id', ''))
        lbl = label_map.get(key)
        if lbl is None: continue
        pred = m.get('prediction', 0)
        sn = m.get('sn_magnitude', 0)
        sp = m.get('sp_magnitude', 0)
        nb = m.get('n_bac_segments', 1)
        nh = m.get('n_hum_segments', 1)
        try:
            npz = np.load(os.path.join(attn_dir, fname.replace('_meta.json', '.npz')))
            cross = npz.get('bac2hum_cross_attn', np.ones((1,1)))
            cross_peak = float(cross[1:1+nb, 1:1+nh].max()) if cross.ndim >= 2 else np.nan
        except:
            cross_peak = np.nan
        samples.append({
            'pathogen_id': m['pathogen_id'], 'human_id': m['human_id'],
            'label': lbl, 'prediction': pred,
            'sn_magnitude': sn, 'sp_magnitude': sp,
            'sn_sp_ratio': sn/(sp+1e-8), 'cross_peak': cross_peak,
            'bac_length': nb*64, 'hum_length': nh*64,
            'total_length': (nb+nh)*64,
        })
    df = pd.DataFrame(samples)
    df['sn_plus_sp'] = df['sn_magnitude'] + df['sp_magnitude']
    print(f'Loaded {len(df)} samples (pos={sum(df.label==1)}, neg={sum(df.label==0)})')
    return df

def validation_1(df, out_dir):
    print('\n=== Validation 1: Recognition Correlation ===')
    abs_metrics = {'sn_magnitude':'SN magnitude','sp_magnitude':'SP magnitude','cross_peak':'Cross-attn peak','sn_plus_sp':'SN+SP'}
    ratio_metrics = {'sn_sp_ratio':'SN/SP ratio'}
    rows = []
    for pk in ['total_length']:
        for mk, mn in {**abs_metrics, **ratio_metrics}.items():
            v = df[[pk, mk]].dropna()
            if len(v) < 10: continue
            r, p = stats.spearmanr(v[pk], v[mk])
            rows.append({'Proxy':pk, 'Metric':mn, 'Type':'ratio' if 'ratio' in mk else 'absolute', 'r':r, 'p':p, '|r|':abs(r)})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir,'validation_1_recognition.csv'), index=False)
    abs_r = res[res.Type=='absolute']['|r|'].mean()
    rat_r = res[res.Type=='ratio']['|r|'].mean()
    print(res.to_string(index=False))
    print(f'\n绝对值 |r|={abs_r:.3f}, 比值 |r|={rat_r:.3f}')
    print('✅ 比值独立于识别度量' if abs_r > rat_r*1.5 else '⚠️ 差距不够大')

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for (mk, ax, c, t) in [('sn_magnitude',axes[0,0],'#e74c3c','SN magnitude'),('sp_magnitude',axes[0,1],'#3498db','SP magnitude'),('cross_peak',axes[1,0],'#f39c12','Cross-attn peak'),('sn_sp_ratio',axes[1,1],'#27ae60','SN/SP ratio')]:
        v = df[['total_length',mk]].dropna()
        ax.scatter(v['total_length'], v[mk], s=18, color=c, alpha=0.5, edgecolor='black', linewidth=0.2)
        r, p = stats.spearmanr(v['total_length'], v[mk])
        ax.set_xlabel('Total protein length'); ax.set_ylabel(t)
        ax.set_title(f'{t}\nr={r:.3f}, p={p:.2e}', fontsize=10)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir,'validation_1_recognition.png'), dpi=300, bbox_inches='tight')
    plt.close()
    return abs_r, rat_r

def validation_2(df, out_dir, min_pairs=3):
    print('\n=== Validation 2: Within-Pathogen Consistency ===')
    groups = df.groupby('pathogen_id').filter(lambda g: len(g) >= min_pairs)
    rows, deltas = [], []
    for pid, g in groups.groupby('pathogen_id'):
        pos = g[g.label==1].sn_sp_ratio.values
        neg = g[g.label==0].sn_sp_ratio.values
        if len(pos)<1 or len(neg)<1: continue
        d = pos.mean() - neg.mean()
        deltas.append(d)
        rows.append({'pathogen_id':pid, 'n_pos':len(pos), 'n_neg':len(neg), 'delta':d})
    res = pd.DataFrame(rows).sort_values('delta', ascending=False)
    res.to_csv(os.path.join(out_dir,'validation_2_within_pathogen.csv'), index=False)
    n_correct = sum(1 for d in deltas if d > 0)
    try:
        _, wp = stats.wilcoxon(deltas)
    except:
        wp = np.nan
    print(res.to_string(index=False))
    print(f'\n{n_correct}/{len(deltas)} ({100*n_correct//max(1,len(deltas))}%) pos>neg, Wilcoxon p={wp:.4e}')

    fig, ax = plt.subplots(figsize=(12, max(5, len(rows)*0.35)))
    colors = ['#e74c3c' if d>0 else '#95a5a6' for d in deltas]
    ax.barh(range(len(deltas)), sorted(deltas, reverse=True), color=sorted(colors, reverse=True), edgecolor='black', linewidth=0.5)
    ax.axvline(0, color='black', linewidth=1.2)
    ax.set_xlabel('Δ SN/SP ratio (pos - neg)')
    ax.set_title(f'Within-pathogen consistency ({n_correct}/{len(deltas)} pos>neg, Wilcoxon p={wp:.2e})', fontsize=11)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir,'validation_2_within_pathogen.png'), dpi=300, bbox_inches='tight')
    plt.close()
    return 100*n_correct//max(1,len(deltas)), len(rows)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--attn_dir', required=True)
    p.add_argument('--label_csv', required=True)
    p.add_argument('--out_dir', default='./validation_results')
    p.add_argument('--min_pairs', type=int, default=3)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    df = load_data(args.attn_dir, args.label_csv)
    abs_r, rat_r = validation_1(df, args.out_dir)
    v2_pct, v2_n = validation_2(df, args.out_dir, args.min_pairs)
    print(f'\n======= DONE =======')
    print(f'V1: abs |r|={abs_r:.3f}, ratio |r|={rat_r:.3f}')
    print(f'V2: {v2_pct}% pos>neg (n={v2_n} groups)')
    print(f'Output: {args.out_dir}/')

if __name__ == '__main__':
    main()
