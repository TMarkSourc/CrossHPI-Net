"""
data/dataset_esm2amp.py
=================================================================
ESM2_AMP 三粒度特征数据加载器

每条蛋白加载: dict (来自 extract_esm2_full.py)
    {'cls': (D,), 'residues': (L, D), 'eos': (D,)}

按 ESM2_AMP 论文方案, 把 residues 切成固定长度 segments:
    segment_len = 64 (论文默认)
    每个 segment 内做 mean pooling → (D,)
    一条蛋白得到 N_seg = ceil(L / 64) 个 segment 向量

最终每条蛋白产出:
    cls:      (D,)
    segments: (N_seg, D)        ← 数量随蛋白长度变
    eos:      (D,)

Padding 策略:
    同 batch 内不同蛋白的 N_seg 不同, 用 max(N_seg) 做 padding,
    并返回 seg_mask 标记哪些 segment 是有效的.
=================================================================
"""

import os
import csv
import math
import torch
from torch.utils.data import Dataset, DataLoader


def make_segments(residues: torch.Tensor, segment_len: int = 64) -> torch.Tensor:
    """
    把 (L, D) 残基特征切成 (N_seg, D) 段特征, 每段内 mean pool.
      N_seg = ceil(L / segment_len)
    最后一段可能不足 segment_len, 也做 mean pool.
    """
    L, D = residues.shape
    n_seg = math.ceil(L / segment_len)
    segs = []
    for k in range(n_seg):
        s = k * segment_len
        e = min(s + segment_len, L)
        segs.append(residues[s:e].mean(dim=0))
    return torch.stack(segs, dim=0)   # (N_seg, D)


class HPInetESM2AMPDataset(Dataset):
    def __init__(self, csv_path, esm_dir,
                 segment_len: int = 64, max_residues: int = 1024):
        self.esm_dir = esm_dir
        self.segment_len = segment_len
        self.max_residues = max_residues
        self.samples = []
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.samples.append({
                    'pathogen_id': row['pathogen_protein_id'],
                    'human_id': row['human_protein_id'],
                    'label': int(row['label']),
                })
        self._cache = {}

    def __len__(self):
        return len(self.samples)

    def _load_one(self, protein_id):
        if protein_id in self._cache:
            return self._cache[protein_id]

        path = os.path.join(self.esm_dir, f"{protein_id}.pt")
        if not os.path.exists(path):
            raise FileNotFoundError(f"ESM2 feature not found: {path}")

        obj = torch.load(path, map_location='cpu')
        cls = obj['cls']                # (D,)
        residues = obj['residues']      # (L, D)
        eos = obj['eos']                # (D,)

        if residues.size(0) > self.max_residues:
            residues = residues[:self.max_residues]

        segments = make_segments(residues, self.segment_len)   # (N_seg, D)

        self._cache[protein_id] = (cls, segments, eos)
        return cls, segments, eos

    def __getitem__(self, idx):
        s = self.samples[idx]
        bac_cls, bac_seg, bac_eos = self._load_one(s['pathogen_id'])
        hum_cls, hum_seg, hum_eos = self._load_one(s['human_id'])
        label = torch.tensor([s['label']], dtype=torch.float32)
        return {
            'bac_cls': bac_cls, 'bac_seg': bac_seg, 'bac_eos': bac_eos,
            'hum_cls': hum_cls, 'hum_seg': hum_seg, 'hum_eos': hum_eos,
            'label': label,
            'pathogen_id': s['pathogen_id'],
            'human_id': s['human_id'],
        }


def collate_fn_esm2amp(batch):
    """对 segments 做 padding, 同时返回 mask."""
    B = len(batch)
    D = batch[0]['bac_cls'].size(0)

    bac_cls = torch.stack([item['bac_cls'] for item in batch], dim=0)   # (B, D)
    hum_cls = torch.stack([item['hum_cls'] for item in batch], dim=0)
    bac_eos = torch.stack([item['bac_eos'] for item in batch], dim=0)
    hum_eos = torch.stack([item['hum_eos'] for item in batch], dim=0)

    max_bac_seg = max(item['bac_seg'].size(0) for item in batch)
    max_hum_seg = max(item['hum_seg'].size(0) for item in batch)

    bac_seg = torch.zeros(B, max_bac_seg, D)
    hum_seg = torch.zeros(B, max_hum_seg, D)
    # True = padding (供 nn.MultiheadAttention 的 key_padding_mask 直接使用)
    bac_seg_mask = torch.ones(B, max_bac_seg, dtype=torch.bool)
    hum_seg_mask = torch.ones(B, max_hum_seg, dtype=torch.bool)

    labels = torch.zeros(B, 1)
    pathogen_ids, human_ids = [], []

    for i, item in enumerate(batch):
        nb = item['bac_seg'].size(0)
        nh = item['hum_seg'].size(0)
        bac_seg[i, :nb] = item['bac_seg']
        hum_seg[i, :nh] = item['hum_seg']
        bac_seg_mask[i, :nb] = False
        hum_seg_mask[i, :nh] = False
        labels[i] = item['label']
        pathogen_ids.append(item['pathogen_id'])
        human_ids.append(item['human_id'])

    return {
        'bac_cls': bac_cls, 'bac_seg': bac_seg, 'bac_seg_mask': bac_seg_mask, 'bac_eos': bac_eos,
        'hum_cls': hum_cls, 'hum_seg': hum_seg, 'hum_seg_mask': hum_seg_mask, 'hum_eos': hum_eos,
        'label': labels,
        'pathogen_ids': pathogen_ids,
        'human_ids': human_ids,
    }


def get_esm2amp_dataloaders(train_csv, test_csv, esm_dir,
                            segment_len=64, max_residues=1024,
                            batch_size=32, num_workers=4):
    train_ds = HPInetESM2AMPDataset(train_csv, esm_dir, segment_len, max_residues)
    test_ds  = HPInetESM2AMPDataset(test_csv,  esm_dir, segment_len, max_residues)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn_esm2amp, num_workers=num_workers,
        pin_memory=True, drop_last=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn_esm2amp, num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader