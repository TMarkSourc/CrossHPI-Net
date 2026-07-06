#!/usr/bin/env python3
"""Fig 7E standalone — within-pathogen bar only"""

import os, json, csv, warnings
import numpy as np
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 10,
})

OUT_DIR   = r"G:\HPInet\newdate\paper_figures"
ATTN_DIR  = r"G:\HPInet\newdate\attention_full"
LABEL_CSV = r"G:\HPInet\mode\results\test_set.csv"
C_BAR_POS = "#F4A460"
C_BAR_NEG = "#888888"


def load_samples(attn_dir, label_csv):
    label_map = {}
    with open(label_csv) as f:
        for row in csv.DictReader(f):
            label_map[(row["pathogen_protein_id"].strip(), row["human_protein_id"].strip())] = int(row["label"])
    samples = []
    for fname in os.listdir(attn_dir):
        if not fname.endswith("_meta.json"): continue
        with open(os.path.join(attn_dir, fname)) as fp: m = json.load(fp)
        key = (m.get("pathogen_id", ""), m.get("human_id", ""))
        lbl = label_map.get(key)
        if lbl is None: continue
        sn = float(m.get("sn_magnitude", 0)); sp = float(m.get("sp_magnitude", 0))
        if sp <= 0: continue
        nb, nh = m.get("n_bac_segments", 1), m.get("n_hum_segments", 1)
        cp = np.nan
        try:
            npz = np.load(os.path.join(attn_dir, fname.replace("_meta.json", ".npz")))
            cr = npz.get("bac2hum_cross_attn", np.ones((1, 1)))
            cp = float(cr[1:1 + nb, 1:1 + nh].max()) if cr.ndim >= 2 else np.nan
        except: pass
        samples.append({
            "pathogen_id": m["pathogen_id"], "human_id": m["human_id"], "label": lbl,
            "sn": sn, "sp": sp, "total_mag": sn + sp, "ratio": sn / sp,
            "cross_peak": cp, "total_len": (nb + nh) * 64,
        })
    return samples


def draw_bar_panel(ax, samples, min_pairs=2):
    by_p = {}
    for s in samples: by_p.setdefault(s["pathogen_id"], []).append(s)
    records = []
    for pid, grp in by_p.items():
        pos = [g["ratio"] for g in grp if g["label"] == 1]
        neg = [g["ratio"] for g in grp if g["label"] == 0]
        if len(pos) >= min_pairs and len(neg) >= min_pairs:
            records.append({"pid": pid, "delta": np.mean(pos) - np.mean(neg), "n_pos": len(pos), "n_neg": len(neg)})
    if not records:
        for pid, grp in by_p.items():
            pos = [g["ratio"] for g in grp if g["label"] == 1]
            neg = [g["ratio"] for g in grp if g["label"] == 0]
            if pos and neg:
                records.append({"pid": pid, "delta": np.mean(pos) - np.mean(neg), "n_pos": len(pos), "n_neg": len(neg)})
    if len(records) == 0: raise RuntimeError("No valid pathogen records found.")
    deltas = np.array([r["delta"] for r in records])
    n_total, n_pos = len(records), int((deltas > 0).sum())
    frac = n_pos / n_total if n_total else 0
    wp = np.nan
    if len(deltas) >= 6:
        try: _, wp = wilcoxon(deltas, alternative="greater")
        except: pass
    records_sorted = sorted(records, key=lambda x: x["delta"])
    colors = [C_BAR_POS if r["delta"] > 0 else C_BAR_NEG for r in records_sorted]
    ax.barh(range(len(records_sorted)), [r["delta"] for r in records_sorted], color=colors, alpha=0.88, height=0.72)
    ax.axvline(0, color="black", lw=1.2)
    ax.set_yticks(range(len(records_sorted)))
    ax.set_yticklabels([r["pid"] for r in records_sorted], fontsize=6.5, fontfamily="monospace")
    ax.set_xlabel("")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.18, axis="x")
    return {"n": n_total, "n_pos": n_pos, "frac": frac, "wilcoxon_p": wp}


def main():
    samples = load_samples(ATTN_DIR, LABEL_CSV)
    n_pos = sum(s["label"] == 1 for s in samples)
    n_neg = sum(s["label"] == 0 for s in samples)
    print(f"Loaded {len(samples)} samples  (pos={n_pos}, neg={n_neg})")
    fig, ax_E = plt.subplots(figsize=(10, 4.2))
    stats = draw_bar_panel(ax_E, samples, min_pairs=2)
    plt.tight_layout(pad=0.4)
    os.makedirs(OUT_DIR, exist_ok=True)
    base = os.path.join(OUT_DIR, "Fig7e_only")
    fig.savefig(base + ".png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(base + ".pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(base + ".svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nWithin-pathogen: {stats['n_pos']}/{stats['n']} ({stats['frac']:.0%}) pos>neg, p={stats['wilcoxon_p']:.2e}")
    print(f"Saved: {base}.{{png,pdf,svg}}")


if __name__ == "__main__":
    main()
