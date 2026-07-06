#!/usr/bin/env python3
"""Fig 6 B/C/D panels: SN/SP ratio distribution + high-conf + scatter"""
import os, json, csv, warnings
import numpy as np
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

OUT_DIR  = r'G:\HPInet\newdate\paper_figures'
ATTN_DIR = r'G:\HPInet\newdate\attention_full'
LABEL_CSV = r'G:\HPInet\mode\results\test_set.csv'
POS_C, NEG_C = '#e74c3c', '#3498db'

# Load data
label_map = {}
with open(LABEL_CSV) as f:
    for row in csv.DictReader(f):
        label_map[(row['pathogen_protein_id'].strip(), row['human_protein_id'].strip())] = int(row['label'])
pos_ratio, pos_pred, neg_ratio, neg_pred = [], [], [], []
for fname in os.listdir(ATTN_DIR):
    if not fname.endswith('_meta.json'): continue
    with open(os.path.join(ATTN_DIR, fname)) as fp: m = json.load(fp)
    key = (m.get('pathogen_id',''), m.get('human_id',''))
    lbl = label_map.get(key)
    if lbl is None: continue
    pred = m.get('prediction',0); sn = m.get('sn_magnitude',0); sp = m.get('sp_magnitude',0)
    ratio = sn/(sp+1e-8)
    if lbl==1: pos_ratio.append(ratio); pos_pred.append(pred)
    else: neg_ratio.append(ratio); neg_pred.append(pred)
pos_ratio=np.array(pos_ratio); pos_pred=np.array(pos_pred)
neg_ratio=np.array(neg_ratio); neg_pred=np.array(neg_pred)
print(f'pos n={len(pos_ratio)}, neg n={len(neg_ratio)}')

def simple_lowess(x, y, frac=0.4, n_points=50):
    order = np.argsort(x); xs, ys = x[order], y[order]
    window = max(10, int(frac*len(xs)))
    grid = np.linspace(xs.min(), xs.max(), n_points)
    smoothed = []
    for x0 in grid:
        idx = np.argsort(np.abs(xs-x0))[:window]
        w = np.exp(-((xs[idx]-x0)**2)/(2*(np.std(xs[idx])+1e-6)**2))
        smoothed.append(np.average(ys[idx], weights=w))
    return grid, np.array(smoothed)

# ── Panel B: Violin plot ──
fig, ax = plt.subplots(figsize=(5, 4.5))
parts = ax.violinplot([pos_ratio, neg_ratio], positions=[1,2], showmeans=False, showmedians=True, widths=0.7)
for pc, color in zip(parts['bodies'], [POS_C, NEG_C]):
    pc.set_facecolor(color); pc.set_alpha(0.65); pc.set_edgecolor('black'); pc.set_linewidth(1)
for key in ['cmedians','cmaxes','cmins','cbars']:
    if key in parts: parts[key].set_color('black'); parts[key].set_linewidth(1.2)
for i, (data, c) in enumerate([(pos_ratio,POS_C),(neg_ratio,NEG_C)]):
    x_jit = (i+1)+np.random.normal(0,0.04,len(data))
    ax.scatter(x_jit, data, s=8, color=c, alpha=0.4, edgecolor='black', linewidth=0.2, zorder=3)
ax.scatter([1,2],[pos_ratio.mean(),neg_ratio.mean()], s=80, marker='D', color='black', zorder=5)
ax.annotate(f'{pos_ratio.mean():.3f}', xy=(1,pos_ratio.mean()), xytext=(1.15,pos_ratio.mean()), fontsize=9, va='center', fontweight='bold')
ax.annotate(f'{neg_ratio.mean():.3f}', xy=(2,neg_ratio.mean()), xytext=(2.15,neg_ratio.mean()), fontsize=9, va='center', fontweight='bold')
_, p_val = stats.mannwhitneyu(pos_ratio, neg_ratio, alternative='greater')
p_str = f'p = {p_val:.2e}'
ax.axhline(1.0, color='gray', linestyle=':', alpha=0.6)
ax.set_xticks([1,2])
ax.set_xticklabels([f'Positive\n(n={len(pos_ratio)})', f'Negative\n(n={len(neg_ratio)})'], fontsize=10)
ax.set_ylabel('SN / SP path magnitude ratio', fontsize=11)
y_top = max(pos_ratio.max(), neg_ratio.max())
ax.plot([1,1,2,2],[y_top*1.03,y_top*1.05,y_top*1.05,y_top*1.03], color='black', linewidth=1)
ax.text(1.5, y_top*1.06, p_str, ha='center', fontsize=10, fontweight='bold')
ax.set_xlim(0.5, 2.8); ax.set_ylim(min(pos_ratio.min(),neg_ratio.min())*0.97, y_top*1.12)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
out = fr'{OUT_DIR}\Fig6B_violin'; fig.savefig(out+'.png',dpi=300,bbox_inches='tight',facecolor='white'); fig.savefig(out+'.pdf',bbox_inches='tight',facecolor='white'); fig.savefig(out+'.svg',bbox_inches='tight',facecolor='white')
plt.close()
print(f"B: {out}")

# ── Panel C: High-confidence histogram ──
fig, ax = plt.subplots(figsize=(5, 4.5))
pos_hi = pos_ratio[pos_pred>0.7]; neg_hi = neg_ratio[neg_pred<0.3]
bins = np.linspace(min(pos_hi.min(),neg_hi.min())-0.02, max(pos_hi.max(),neg_hi.max())+0.02, 30)
ax.hist(neg_hi, bins=bins, alpha=0.55, color=NEG_C, edgecolor='black', linewidth=0.4, label='High-conf negative')
ax.hist(pos_hi, bins=bins, alpha=0.65, color=POS_C, edgecolor='black', linewidth=0.4, label='High-conf positive')
ax.axvline(pos_hi.mean(), color=POS_C, linestyle='--', linewidth=2)
ax.axvline(neg_hi.mean(), color=NEG_C, linestyle='--', linewidth=2)
if len(pos_hi)>1 and len(neg_hi)>1:
    pass
ax.set_xlabel('SN / SP ratio', fontsize=11); ax.set_ylabel('Count', fontsize=11)
ax.legend(loc='upper left', fontsize=8.5)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
out = fr'{OUT_DIR}\Fig6C_high_conf'; fig.savefig(out+'.png',dpi=300,bbox_inches='tight',facecolor='white'); fig.savefig(out+'.pdf',bbox_inches='tight',facecolor='white'); fig.savefig(out+'.svg',bbox_inches='tight',facecolor='white')
plt.close()
print(f"C: {out}")

# ── Panel D: Scatter + LOWESS ──
fig, ax = plt.subplots(figsize=(5, 4.5))
ax.scatter(pos_pred, pos_ratio, s=25, color=POS_C, alpha=0.55, edgecolor='black', linewidth=0.3, label=f'Positive (n={len(pos_pred)})')
ax.scatter(neg_pred, neg_ratio, s=25, color=NEG_C, alpha=0.55, edgecolor='black', linewidth=0.3, label=f'Negative (n={len(neg_pred)})')
all_pred = np.concatenate([pos_pred,neg_pred]); all_ratio = np.concatenate([pos_ratio,neg_ratio])
gx, gy = simple_lowess(all_pred, all_ratio, frac=0.3)
ax.plot(gx, gy, color='black', linewidth=2.2, label='LOWESS trend', zorder=5)
ax.axhline(1.0, color='gray', linestyle=':', alpha=0.5)
ax.set_xlabel('Model prediction probability', fontsize=11); ax.set_ylabel('SN / SP ratio', fontsize=11)
ax.legend(loc='lower right', fontsize=8.5)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
out = fr'{OUT_DIR}\Fig6D_scatter'; fig.savefig(out+'.png',dpi=300,bbox_inches='tight',facecolor='white'); fig.savefig(out+'.pdf',bbox_inches='tight',facecolor='white'); fig.savefig(out+'.svg',bbox_inches='tight',facecolor='white')
plt.close()
print(f"D: {out}")
print("Done")
