"""
models

"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ESM2AMP_CSE_Encoder(nn.Module):
    """Multi-granularity Transformer encoder based on the original ESM2_AMP_CSE design."""

    def __init__(
        self,
        d_in: int = 1280,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        max_segments: int = 32,
        dropout: float = 0.1,
        skip_transformer: bool = False,   # Ablation: skip the Transformer
    ):
        super().__init__()
        self.d_model = d_model

        self.proj_cls = nn.Linear(d_in, d_model)
        self.proj_seg = nn.Linear(d_in, d_model)
        self.proj_eos = nn.Linear(d_in, d_model)

        self.type_emb = nn.Embedding(3, d_model)
        self.seg_pos_emb = nn.Parameter(torch.randn(1, max_segments, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * 4, dropout=dropout,
            activation='gelu', batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.out_norm = nn.LayerNorm(d_model)
        self.skip_transformer = skip_transformer  # Ablation switch

    def forward(self, cls_vec, seg_vecs, eos_vec, seg_mask, output_attentions=False):
        B, N, _ = seg_vecs.shape
        device = seg_vecs.device

        cls_t = self.proj_cls(cls_vec).unsqueeze(1)
        seg_t = self.proj_seg(seg_vecs)
        eos_t = self.proj_eos(eos_vec).unsqueeze(1)

        if N > self.seg_pos_emb.size(1):
            seg_t = seg_t[:, :self.seg_pos_emb.size(1)]
            seg_mask = seg_mask[:, :self.seg_pos_emb.size(1)]
            N = seg_t.size(1)
        seg_t = seg_t + self.seg_pos_emb[:, :N]

        cls_t = cls_t + self.type_emb(torch.tensor([0], device=device))
        seg_t = seg_t + self.type_emb(torch.tensor([1], device=device)).unsqueeze(0)
        eos_t = eos_t + self.type_emb(torch.tensor([2], device=device))

        tokens = torch.cat([cls_t, seg_t, eos_t], dim=1)
        cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=device)
        eos_mask = torch.zeros(B, 1, dtype=torch.bool, device=device)
        full_mask = torch.cat([cls_mask, seg_mask, eos_mask], dim=1)

        if self.skip_transformer:
            # Ablation: skip the Transformer and keep projection, type/position encoding, and LayerNorm only
            out = self.out_norm(tokens)
            protein_repr = out[:, 0]
            return out, protein_repr, full_mask, None

        if output_attentions:
            last_layer_input = [None]
            last_layer = self.transformer.layers[-1]

            def hook(module, input):
                last_layer_input[0] = input[0]

            handle = last_layer.register_forward_pre_hook(hook)
            out = self.transformer(tokens, src_key_padding_mask=full_mask)
            handle.remove()

            if last_layer_input[0] is not None:
                x_last = last_layer_input[0]
                if last_layer.norm_first:
                    x_norm = last_layer.norm1(x_last)
                    _, self_attn = last_layer.self_attn(
                        x_norm, x_norm, x_norm,
                        key_padding_mask=full_mask,
                        need_weights=True, average_attn_weights=False)
                else:
                    _, self_attn = last_layer.self_attn(
                        x_last, x_last, x_last,
                        key_padding_mask=full_mask,
                        need_weights=True, average_attn_weights=False)
            else:
                self_attn = None
        else:
            out = self.transformer(tokens, src_key_padding_mask=full_mask)
            self_attn = None

        out = self.out_norm(out)
        protein_repr = out[:, 0]
        return out, protein_repr, full_mask, self_attn



class ProteinCrossAttention(nn.Module):

    def __init__(self, d_model=256, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.layers_p2h = nn.ModuleList()
        self.layers_h2p = nn.ModuleList()
        self.norms_p = nn.ModuleList(); self.norms_h = nn.ModuleList()
        self.ffns_p = nn.ModuleList();  self.ffns_h = nn.ModuleList()
        self.ffn_norms_p = nn.ModuleList(); self.ffn_norms_h = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)

        for _ in range(n_layers):
            self.layers_p2h.append(
                nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True))
            self.layers_h2p.append(
                nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True))
            self.norms_p.append(nn.LayerNorm(d_model))
            self.norms_h.append(nn.LayerNorm(d_model))
            self.ffns_p.append(nn.Sequential(
                nn.Linear(d_model, d_model*2), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(d_model*2, d_model), nn.Dropout(dropout)))
            self.ffns_h.append(nn.Sequential(
                nn.Linear(d_model, d_model*2), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(d_model*2, d_model), nn.Dropout(dropout)))
            self.ffn_norms_p.append(nn.LayerNorm(d_model))
            self.ffn_norms_h.append(nn.LayerNorm(d_model))

    def forward(self, p_tokens, h_tokens, p_mask, h_mask, return_weights=False):
        p, h = p_tokens, h_tokens
        last_p2h, last_h2p = None, None
        for i in range(len(self.layers_p2h)):
            p_n = self.norms_p[i](p)
            out_p, w_p2h = self.layers_p2h[i](
                query=p_n, key=h, value=h, key_padding_mask=h_mask,
                need_weights=return_weights, average_attn_weights=False)
            last_p2h = w_p2h
            p = p + self.dropout(out_p)
            p = p + self.ffns_p[i](self.ffn_norms_p[i](p))

            h_n = self.norms_h[i](h)
            out_h, w_h2p = self.layers_h2p[i](
                query=h_n, key=p, value=p, key_padding_mask=p_mask,
                need_weights=return_weights, average_attn_weights=False)
            last_h2p = w_h2p
            h = h + self.dropout(out_h)
            h = h + self.ffns_h[i](self.ffn_norms_h[i](h))

        if return_weights:
            return p, h, {'p2h': last_p2h, 'h2p': last_h2p}
        return p, h



class ImprovedDeltaProductBlock(nn.Module):
    """
    VF-Fuse Stage 4: pathway-specific refinement (corresponding to Eqs. 24-25).
    The original version uses iterative low-rank updates; this is a vector-level equivalent because the input is (B, d) rather than a sequence.
    The residual structure and nonlinearity are retained with equivalent functional intent.
    """

    def __init__(self, d: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1  = nn.Linear(d, d * 2)
        self.fc2  = nn.Linear(d * 2, d)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):               # x: (B, d)
        h = self.norm(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.fc2(h)
        h = self.drop(h)
        return x + h                    # Residual connection


# =============================================================
# 4. VF-Fuse DPF fusion (six stages)
# =============================================================
class VFDPFFusion(nn.Module):


    def __init__(
        self,
        d_in:     int   = 256,    # Aligned with d_model
        d_hidden: int   = 128,    # Width of each pathway
        n_heads:  int   = 4,
        dropout:  float = 0.1,
        cross_lambda: float = 0.1,
    ):
        super().__init__()
        self.cross_lambda = cross_lambda

        # ── Stage 1: Independent projection ─────────────────────
        self.proj_sn = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.BatchNorm1d(d_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.proj_sp = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.BatchNorm1d(d_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # ── Stage 2: Four-way adaptive gating ───────────────────
        # gate_out: [w_bac→sn, w_hum→sn, w_bac→sp, w_hum→sp]
        self.gate_compress = nn.Sequential(
            nn.Linear(d_hidden * 2, 64),
            nn.ReLU(),
        )
        self.gate_output = nn.Linear(64, 4)

        # ── Stage 3: Pathway self-attention ─────────────────────
        self.sn_self_norm = nn.LayerNorm(d_hidden)
        self.sp_self_norm = nn.LayerNorm(d_hidden)
        self.sn_self_attn = nn.MultiheadAttention(
            d_hidden, n_heads, dropout=dropout, batch_first=True)
        self.sp_self_attn = nn.MultiheadAttention(
            d_hidden, n_heads, dropout=dropout, batch_first=True)

        # ── Stage 4: ImprovedDeltaProductBlock ─────────────────
        self.sn_block = ImprovedDeltaProductBlock(d_hidden, dropout)
        self.sp_block = ImprovedDeltaProductBlock(d_hidden, dropout)

        # ── Stage 5: Cross-path attention (lambda=0.1) ──────────
        self.sn_cross_attn = nn.MultiheadAttention(
            d_hidden, n_heads, dropout=dropout, batch_first=True)
        self.sp_cross_attn = nn.MultiheadAttention(
            d_hidden, n_heads, dropout=dropout, batch_first=True)

        # ── Stage 6: Adaptive fusion MLP + learnable alpha ──────
        self.adaptive_fusion = nn.Sequential(
            nn.Linear(d_hidden * 2, d_hidden * 2),
            nn.LayerNorm(d_hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # sigmoid(0) = 0.5: equal pathway weights at initialization
        self.balance_factor = nn.Parameter(torch.zeros(1))

        self.output_dim = d_hidden * 2   # Used by the external classification head

    def forward(self, bac_repr, hum_repr):
        """
        bac_repr: (B, d_in)
        hum_repr: (B, d_in)
        Returns: fused (B, d_hidden*2), alpha (float)
        """
        # Stage 1
        sn_proj = self.proj_sn(bac_repr)   # (B, d_hidden) pathogen-side projection
        sp_proj = self.proj_sp(hum_repr)   # (B, d_hidden) host-side projection

        # Stage 2: Four-way gated fusion
        gate_in = torch.cat([sn_proj, sp_proj], dim=-1)   # (B, 2h)
        gate_w  = torch.sigmoid(
            self.gate_output(self.gate_compress(gate_in)))  # (B, 4)
        w_bac_sn, w_hum_sn, w_bac_sp, w_hum_sp = gate_w.chunk(4, dim=-1)  # (B,1) each

        sn = w_bac_sn * sn_proj + w_hum_sn * sp_proj      # Pathogen-dominant SN pathway
        sp = w_bac_sp * sn_proj + w_hum_sp * sp_proj      # Host-dominant SP pathway

        # Stage 3: Pathway self-attention (unsqueeze -> seq_len=1 -> squeeze)
        sn_q = self.sn_self_norm(sn).unsqueeze(1)   # (B, 1, h)
        sn_o, _ = self.sn_self_attn(sn_q, sn_q, sn_q)
        sn = sn + sn_o.squeeze(1)

        sp_q = self.sp_self_norm(sp).unsqueeze(1)
        sp_o, _ = self.sp_self_attn(sp_q, sp_q, sp_q)
        sp = sp + sp_o.squeeze(1)

        # Stage 4: DeltaProductBlock
        sn = self.sn_block(sn)
        sp = self.sp_block(sp)

        # Stage 5: Cross-path interaction, lambda=0.1
        sn_u = sn.unsqueeze(1); sp_u = sp.unsqueeze(1)
        sn_cross, _ = self.sn_cross_attn(sn_u, sp_u, sp_u)
        sp_cross, _ = self.sp_cross_attn(sp_u, sn_u, sn_u)
        sn = sn + self.cross_lambda * sn_cross.squeeze(1)
        sp = sp + self.cross_lambda * sp_cross.squeeze(1)

        # Stage 6: Concatenate -> MLP -> alpha balancing -> output
        combined = torch.cat([sn, sp], dim=-1)          # (B, 2h)
        fused    = self.adaptive_fusion(combined)        # (B, 2h)
        f_sn, f_sp = fused.chunk(2, dim=-1)             # (B, h) each
        alpha = torch.sigmoid(self.balance_factor)       # scalar in (0,1)
        final = alpha * f_sn + (1 - alpha) * f_sp       # (B, h)

        # Duplicate the final vector to preserve output_dim = 2h (corresponding to Eq. 31)
        out = torch.cat([final, final], dim=-1)          # (B, 2h)

        # ── Sample-level gating signals for interpretation ──────
        with torch.no_grad():
            eps = 1e-8
            bac_dom_sn = (w_bac_sn / (w_bac_sn + w_hum_sn + eps)).squeeze(-1)  # (B,)
            bac_dom_sp = (w_bac_sp / (w_bac_sp + w_hum_sp + eps)).squeeze(-1)  # (B,)

        gate_info = {
            'alpha':            alpha.item(),             # float, global
            'gate_weights':     gate_w.detach().cpu(),    # (B, 4), per sample
            'bac_dominance_sn': bac_dom_sn.detach().cpu(),  # (B,)
            'bac_dominance_sp': bac_dom_sp.detach().cpu(),  # (B,)
            'sn_magnitude':     sn.norm(dim=-1).detach().cpu(),  # (B,)
            'sp_magnitude':     sp.norm(dim=-1).detach().cpu(),  # (B,)
        }
        return out, gate_info


# =============================================================
# 5. Main model
# =============================================================
class HPInetESM2AMP(nn.Module):

    def __init__(self, config=None):
        super().__init__()
        defaults = {
            'd_in':              1280,
            'd_model':           256,
            'enc_layers':        4,
            'enc_heads':         16,
            'max_segments':      16,
            'cross_layers':      1,
            'cross_heads':       16,
            'dropout':           0.1,
            'dpf_hidden':        128,
            'dpf_heads':         4,
            'dpf_lambda':        0.1,
            'classifier_hidden': 128,
            'ablation':          'none',
        }
        config = {**defaults, **(config or {})}
        self.config = config
        d = config['d_model']
        ablation = config.get('ablation', 'none')

        # ── Feature extraction: ESM2_AMP_CSE ────────────────────
        skip_enc = (ablation == 'no_encoder')
        self.encoder = ESM2AMP_CSE_Encoder(
            d_in=config['d_in'], d_model=d,
            n_layers=config['enc_layers'], n_heads=config['enc_heads'],
            max_segments=config['max_segments'], dropout=config['dropout'],
            skip_transformer=skip_enc,
        )

        # ── Cross-protein interaction modeling ───────────────────
        self.use_cross_attn = ablation not in ('no_cross_attn', 'no_cross+dpf')
        if self.use_cross_attn:
            self.cross_attn = ProteinCrossAttention(
                d_model=d, n_heads=config['cross_heads'],
                n_layers=config['cross_layers'], dropout=config['dropout'],
            )
        else:
            self.cross_attn = None  # Ablation: disable cross-protein attention

        # ── Fusion module ────────────────────────────────────────
        self.use_dpf = ablation not in ('no_dpf', 'no_cross+dpf')
        if self.use_dpf:
            self.dpf = VFDPFFusion(
                d_in=d,
                d_hidden=config['dpf_hidden'],
                n_heads=config['dpf_heads'],
                dropout=config['dropout'],
                cross_lambda=config['dpf_lambda'],
            )
            fuse_dim = self.dpf.output_dim
        else:
            self.dpf = None  # Ablation: disable DPF
            fuse_dim = d * 6  # [bac_CLS, hum_CLS, bac*hum, |bac-hum|, bac_CLS-sum, hum_CLS-sum]

        # ── Classification head ──────────────────────────────────
        ch = config['classifier_hidden']
        self.classifier = nn.Sequential(
            nn.Linear(fuse_dim, ch),
            nn.LayerNorm(ch), nn.GELU(),
            nn.Dropout(config['dropout']),
            nn.Linear(ch, 1),
        )

    def forward(
        self,
        bac_cls, bac_seg, bac_seg_mask, bac_eos,
        hum_cls, hum_seg, hum_seg_mask, hum_eos,
        return_attention: bool = False,
    ):
        oa = return_attention

        # 1. ESM2_AMP multi-granularity encoding
        bac_tokens, _, bac_full_mask, bac_self_attn = self.encoder(
            bac_cls, bac_seg, bac_eos, bac_seg_mask, output_attentions=oa)
        hum_tokens, _, hum_full_mask, hum_self_attn = self.encoder(
            hum_cls, hum_seg, hum_eos, hum_seg_mask, output_attentions=oa)

        # 2. Cross-protein attention (ablative)
        if self.use_cross_attn:
            if oa:
                bac_x, hum_x, cross_weights = self.cross_attn(
                    bac_tokens, hum_tokens, bac_full_mask, hum_full_mask,
                    return_weights=True)
            else:
                bac_x, hum_x = self.cross_attn(
                    bac_tokens, hum_tokens, bac_full_mask, hum_full_mask)
                cross_weights = None
            bac_repr = bac_x[:, 0]
            hum_repr = hum_x[:, 0]
        else:
            # Ablation no_cross_attn: use CLS tokens directly
            bac_repr = bac_tokens[:, 0]
            hum_repr = hum_tokens[:, 0]
            cross_weights = None

        # 3. Fusion module (DPF or simple concatenation)
        if self.use_dpf:
            fused, gate_info = self.dpf(bac_repr, hum_repr)
        else:
            # Ablation no_dpf: replace DPF with six-way concatenation
            fused = torch.cat([
                bac_repr,
                hum_repr,
                bac_repr * hum_repr,
                (bac_repr - hum_repr).abs(),
                bac_repr.sum(dim=-1, keepdim=True).expand_as(bac_repr),
                hum_repr.sum(dim=-1, keepdim=True).expand_as(hum_repr),
            ], dim=-1)
            gate_info = {'alpha': 0.5, 'ablation': 'no_dpf'}

        # 4. Classification
        logits = self.classifier(fused)

        if oa:
            return logits, {
                'bac_self_attn': bac_self_attn,
                'hum_self_attn': hum_self_attn,
                'cross_attn':    cross_weights,
                'bac_repr':      bac_repr,
                'hum_repr':      hum_repr,
                'gate_info':     gate_info,
            }
        return logits

    def predict_proba(self, *args, **kwargs):
        return torch.sigmoid(self.forward(*args, **kwargs))


# =============================================================
# Utilities
# =============================================================
def count_parameters(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


class FocalLoss(nn.Module):
    """Binary focal loss for the imbalanced interaction labels."""

    def __init__(self, alpha=0.25, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        probabilities = torch.sigmoid(logits)
        p_t = probabilities * targets + (1 - probabilities) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = alpha_t * (1 - p_t).pow(self.gamma) * bce

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        raise ValueError(f"Unsupported reduction: {self.reduction}")


# =============================================================
# Self-test
# =============================================================
if __name__ == '__main__':
    torch.manual_seed(42)

    model = HPInetESM2AMP()
    total, trainable = count_parameters(model)
    print(f"HPInetESM2AMP (+VF-Fuse DPF) total parameters: {total:,}  trainable: {trainable:,}")

    B, Nb, Nh = 2, 8, 16
    bac_cls = torch.randn(B, 1280); bac_eos = torch.randn(B, 1280)
    hum_cls = torch.randn(B, 1280); hum_eos = torch.randn(B, 1280)
    bac_seg = torch.randn(B, Nb, 1280)
    hum_seg = torch.randn(B, Nh, 1280)
    bac_seg_mask = torch.zeros(B, Nb, dtype=torch.bool)
    hum_seg_mask = torch.zeros(B, Nh, dtype=torch.bool)
    bac_seg_mask[1, 5:] = True
    hum_seg_mask[1, 10:] = True

    # Standard forward pass
    logits = model(bac_cls, bac_seg, bac_seg_mask, bac_eos,
                   hum_cls, hum_seg, hum_seg_mask, hum_eos)
    print(f"logits: {logits.shape}  ✓")

    # return_attention=True
    logits2, info = model(bac_cls, bac_seg, bac_seg_mask, bac_eos,
                          hum_cls, hum_seg, hum_seg_mask, hum_eos,
                          return_attention=True)
    print(f"logits (attn): {logits2.shape}  ✓")
    print(f"bac_self_attn: {info['bac_self_attn'].shape}  ✓")
    print(f"cross p2h:     {info['cross_attn']['p2h'].shape}  ✓")

    gi = info['gate_info']
    print(f"gate_alpha (global SN/SP weight): {gi['alpha']:.4f}")
    print(f"gate_weights (per-sample four-way gating): {gi['gate_weights'].shape}")
    print(f"bac_dom_sn (pathogen contribution in SN): {gi['bac_dominance_sn'].tolist()}")
    print(f"bac_dom_sp (pathogen contribution in SP): {gi['bac_dominance_sp'].tolist()}")
    print()
    print("Module parameter distribution:")
    for name, mod in [
        ('ESM2_AMP Encoder (Siamese)', model.encoder),
        ('ProteinCrossAttention',      model.cross_attn),
        ('VF-Fuse DPF',               model.dpf),
        ('Classifier',                 model.classifier),
    ]:
        n = sum(p.numel() for p in mod.parameters())
        print(f"  {name:<35} {n:>10,}")
    print()
    print("✅ HPInetESM2AMP (+VF-Fuse DPF) self-test passed")
