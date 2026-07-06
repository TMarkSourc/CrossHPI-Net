# CrossHPI-Net

Interpretable prediction of host-pathogen protein-protein interactions (HPI) using ESM-2 three-granularity features, bidirectional cross-attention, and VF-Fuse dual-path gated fusion.

## Install

```bash
git clone https://github.com/your-username/CrossHPI-Net
cd CrossHPI-Net
conda env create --file environment.yml
conda activate crosshpi
```

## Data Preparation

1. Download protein sequences in FASTA format
2. Extract ESM-2 embeddings (three-granularity: CLS / segment / EOS):

```bash
python scripts/Extract_esm2_full.py --input proteins.fasta --out_dir esm2_full/
```

3. Prepare train/test CSV with columns: `pathogen_protein_id,human_protein_id,label`

## Training

```bash
python scripts/Train_APM.py \
    --train_csv data/train_set.csv \
    --test_csv  data/test_set.csv \
    --esm_dir   esm2_full/ \
    --output_dir checkpoints/ \
    --model esm2amp \
    --segment_len 64 --max_segments 16 --enc_layers 2 \
    --batch_size 16 --lr 3e-5 --focal_alpha 0.25 \
    --epochs 30 --patience 8 --val_ratio 0.1 --cv_folds 5
```

### Ablation Experiments

```bash
# Remove CSE Transformer self-attention
python scripts/Train_APM.py --model esm2amp --ablation no_encoder ...

# Remove cross-attention
python scripts/Train_APM.py --model esm2amp --ablation no_cross_attn ...

# Remove DPF fusion
python scripts/Train_APM.py --model esm2amp --ablation no_dpf ...
```

## Inference & Interpretability

```python
import torch
from models.hpinet_esm2amp import HPInetESM2AMP
from data.dataset_esm2amp import HPInetESM2AMPDataset, collate_fn_esm2amp
from torch.utils.data import DataLoader

# Load model
model = HPInetESM2AMP({'ablation': 'none'})
model.load_state_dict(torch.load('checkpoints/best_model.pt'))
model.eval()

# Load data
dataset = HPInetESM2AMPDataset('data/test_set.csv', 'esm2_full/', segment_len=64)
loader = DataLoader(dataset, batch_size=8, collate_fn=collate_fn_esm2amp)

# Inference with interpretability
for batch in loader:
    logits, info = model(
        batch['bac_cls'].cuda(), batch['bac_seg'].cuda(),
        batch['bac_seg_mask'].cuda(), batch['bac_eos'].cuda(),
        batch['hum_cls'].cuda(), batch['hum_seg'].cuda(),
        batch['hum_seg_mask'].cuda(), batch['hum_eos'].cuda(),
        return_attention=True
    )
    probs = torch.sigmoid(logits)
    # SN/SP ratio — the only PPI-specific interpretability signal
    sn = info['gate_info']['sn_magnitude'].mean().item()
    sp = info['gate_info']['sp_magnitude'].mean().item()
    print(f"P={probs.item():.4f}, SN/SP={sn:.3f}/{sp:.3f}")
    break
```

## Architecture

```
ESM-2 (33 layers) → Three-granularity CSE → Self-Attention
    → BCAF Cross-Attention (bidirectional)
    → VF-Fuse DPF (SN/SP dual-path gated fusion)
    → Classifier
```

## Key Results

- **AUPRC 0.713** on independent test set, highest among 8 compared methods
- **SN/SP ratio** is the only interpretability signal that distinguishes positive from negative PPI pairs (p=2×10⁻¹³)
- Ablation shows all modules contribute <0.01 ΔAUROC — their value is in interpretability, not accuracy

## Citation

[paper citation placeholder]

## License

MIT
