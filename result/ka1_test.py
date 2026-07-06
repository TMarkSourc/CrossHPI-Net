"""KA1 / Delta-KA1 prediction test — matches checkpoint_5fold architecture"""
import sys, os, torch, json, importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Use the v2 backup model (matches checkpoints_5fold architecture)
m = importlib.import_module('Hpinet esm2amp_v2_backup')
HPInetESM2AMP = m.HPInetESM2AMP
print(f'Model from: {m.__file__}')

pipb2 = torch.load(r'G:\HPInet\newdate\to\esm2_full\A0A0H3NF08.pt', map_location='cpu')
mark2 = torch.load(r'G:\HPInet\newdate\to\esm2_full\Q7KZI7.pt', map_location='cpu')

ka1_start = 681; seg_len, max_seg = 64, 16

def make_cse(res):
    n = min((res.size(0)+seg_len-1)//seg_len, max_seg)
    segs = [res[k*seg_len:min((k+1)*seg_len,res.size(0))].mean(dim=0) for k in range(n)]
    seg_tensor = torch.stack(segs) if segs else torch.zeros(1,1280)
    mask = torch.zeros(max(len(segs),1), dtype=torch.bool)
    return res.mean(dim=0), seg_tensor[:max_seg], mask[:max_seg], (res[-1] if res.size(0)>0 else res.mean(dim=0))

bc, bs, bm, be = make_cse(pipb2['residues'])
hum_full = mark2['residues']
variants = [
    ('Full MARK2', hum_full),
    ('KA1 only',   hum_full[ka1_start:]),
    ('Delta-KA1',  hum_full[:ka1_start]),
]
for name, res in variants:
    print(f'{name}: {res.shape[0]} aa')

# Try checkpoints — load with proper config from config.json
for ckpt_dir in [r'G:\HPInet\newdate\checkpoints_5fold',
                  r'G:\HPInet\newdate\checkpoints_v2',
                  r'G:\HPInet\newdate\checkpoints_dpf_v2']:
    ckpt_file = os.path.join(ckpt_dir, 'best_model.pt')
    cfg_file  = os.path.join(ckpt_dir, 'config.json')
    if not os.path.exists(ckpt_file): continue

    # Build config: load saved, then override with architecture-matching values
    if os.path.exists(cfg_file):
        with open(cfg_file) as f:
            cfg = json.load(f)
    else:
        cfg = {}
    # Override with values that match the checkpoint architecture
    cfg.update({'dpf_hidden': 256, 'dpf_heads': 4, 'dpf_lambda': 0.1,
                'classifier_hidden': 256, 'ablation': 'none'})

    print(f'\n=== {ckpt_dir} ===')
    print(f'Config: enc={cfg.get("enc_layers","?")}L, cross={cfg.get("cross_layers","?")}L, '
          f'max_seg={cfg.get("max_segments","?")}, d_model={cfg.get("d_model","?")}')

    model = HPInetESM2AMP(cfg)
    # Override output_dim + rebuild classifier to match checkpoint
    model.dpf.output_dim = 1024
    drop = cfg.get('dropout', 0.1)
    import torch.nn as nn
    model.classifier = nn.Sequential(
        nn.Linear(1024, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(drop),
        nn.Linear(256, 128), nn.GELU(), nn.Dropout(drop),
        nn.Linear(128, 1),
    )
    state = torch.load(ckpt_file, map_location='cpu')
    if 'model_state_dict' in state:
        state = state['model_state_dict']
    model.load_state_dict(state)
    model.eval()

    for name, res in variants:
        hc, hs, hm, he = make_cse(res)
        with torch.no_grad():
            logits = model(
                bc.unsqueeze(0), bs.unsqueeze(0), bm.unsqueeze(0), be.unsqueeze(0),
                hc.unsqueeze(0), hs.unsqueeze(0), hm.unsqueeze(0), he.unsqueeze(0),
            )
            p = torch.sigmoid(logits).item()
        print(f'  {name:15s} ({res.shape[0]}aa): P(interact) = {p:.4f}')
