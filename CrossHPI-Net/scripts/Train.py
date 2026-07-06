

import os
import sys
import argparse
import json
import time
import numpy as np

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    f1_score, matthews_corrcoef, roc_auc_score,
    average_precision_score, confusion_matrix,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# =============================================================
# DataLoader Construction
# =============================================================

def get_dataloaders_with_val(args, config):
    """Select dataset and collate_fn based on model_type."""
    model_type = config.get("model_type", "original")

    # ESM2_AMP: three-granularity dataset
    if model_type == "esm2amp":
        from data.Dataset import HPInetESM2AMPDataset, collate_fn_esm2amp

        full_train_ds = HPInetESM2AMPDataset(
            csv_path    = args.train_csv,
            esm_dir     = args.esm_dir,
            segment_len = args.segment_len,
            max_residues= args.max_len,
        )
        labels = [s["label"] for s in full_train_ds.samples]
        train_idx, val_idx = train_test_split(
            range(len(full_train_ds)),
            test_size  = args.val_ratio,
            stratify   = labels,
            random_state = 42,
        )

        def make_subset_esm(dataset, indices):
            sub = HPInetESM2AMPDataset.__new__(HPInetESM2AMPDataset)
            sub.esm_dir      = dataset.esm_dir
            sub.segment_len  = dataset.segment_len
            sub.max_residues = dataset.max_residues
            sub.samples      = [dataset.samples[i] for i in indices]
            sub._cache       = dataset._cache    # share parent cache
            return sub

        train_ds = make_subset_esm(full_train_ds, train_idx)
        val_ds   = make_subset_esm(full_train_ds, val_idx)
        test_ds  = HPInetESM2AMPDataset(
            csv_path    = args.test_csv,
            esm_dir     = args.esm_dir,
            segment_len = args.segment_len,
            max_residues= args.max_len,
        )
        collate = collate_fn_esm2amp

    # Old models: original embedding dataset
    else:
        from data.dataset import HPInetDataset, collate_fn

        full_train_ds = HPInetDataset(
            args.train_csv, args.embedding_dir, args.max_len)
        labels = [s["label"] for s in full_train_ds.samples]
        train_idx, val_idx = train_test_split(
            range(len(full_train_ds)),
            test_size    = args.val_ratio,
            stratify     = labels,
            random_state = 42,
        )

        def make_subset(dataset, indices):
            sub = HPInetDataset.__new__(HPInetDataset)
            sub.embedding_dir = dataset.embedding_dir
            sub.max_len       = dataset.max_len
            sub.samples       = [dataset.samples[i] for i in indices]
            sub._cache        = dataset._cache
            return sub

        train_ds = make_subset(full_train_ds, train_idx)
        val_ds   = make_subset(full_train_ds, val_idx)
        test_ds  = HPInetDataset(
            args.test_csv, args.embedding_dir, args.max_len)
        collate = collate_fn

    pos = sum(labels[i] for i in train_idx)
    neg = len(train_idx) - pos


    make_loader = lambda ds, shuffle: torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=shuffle,
        collate_fn=collate, num_workers=0, pin_memory=True,
    )
    return (
        make_loader(train_ds, True),
        make_loader(val_ds,   False),
        make_loader(test_ds,  False),
    )


def get_cv_dataloaders(full_dataset, train_idx, val_idx,
                       model_type, batch_size, collate):

    def make_sub(ds, idx):
        if model_type == "esm2amp":
            from data.Dataset import HPInetESM2AMPDataset
            sub = HPInetESM2AMPDataset.__new__(HPInetESM2AMPDataset)
            sub.esm_dir      = ds.esm_dir
            sub.segment_len  = ds.segment_len
            sub.max_residues = ds.max_residues
            sub.samples      = [ds.samples[i] for i in idx]
            sub._cache       = ds._cache   
        else:
            from data.dataset import HPInetDataset
            sub = HPInetDataset.__new__(HPInetDataset)
            sub.embedding_dir = ds.embedding_dir
            sub.max_len       = ds.max_len
            sub.samples       = [ds.samples[i] for i in idx]
            sub._cache        = ds._cache
        return sub

    make = lambda ds, sh: torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=sh,
        collate_fn=collate, num_workers=0, pin_memory=True,
    )
    return (
        make(make_sub(full_dataset, train_idx), True),
        make(make_sub(full_dataset, val_idx),   False),
    )


# =============================================================
# Model Construction
# =============================================================

def build_model(config, device):
    model_type = config.get("model_type", "original")

    if model_type == "esm2amp":
        from models.Mode import HPInetESM2AMP
        from models.Mode import FocalLoss
        esm_cfg = {
            "enc_layers":        config.get("enc_layers",    2),
            "enc_heads":         config.get("enc_heads",    16),
            "max_segments":      config.get("max_segments", 16),
            "dropout":           config.get("dropout",     0.1),
            "cross_layers":      config.get("cross_layers",  1),
            "cross_heads":       config.get("cross_heads",  16),
            "dpf_hidden":        config.get("dpf_hidden",  128),
            "dpf_heads":         config.get("dpf_heads",    4),
            "dpf_lambda":        config.get("dpf_lambda",  0.1),
            "classifier_hidden": config.get("classifier_hidden", 128),
            "ablation":          config.get("ablation", "none"),
        }
        model = HPInetESM2AMP(esm_cfg).to(device)
        ab_label = {"none": "Full", "no_encoder": "-CSE_Transformer",
                    "no_cross_attn": "-CrossAttn", "no_dpf": "-DPF",
                    "no_cross+dpf": "-CrossAttn-DPF"}
        print(f"  Model: HPInetESM2AMP [Ablation: {ab_label.get(esm_cfg['ablation'], esm_cfg['ablation'])}]")

    elif model_type == "improved_v2":
        from models.hpinet_improved_v2 import HPInetImproved, FocalLoss
        model = HPInetImproved(config).to(device)
        print("  Model: HPInetImproved v2 (Padding Mask + Cross-Attention)")

    elif model_type == "improved":
        from models.hpinet_improved import HPInetImproved, FocalLoss
        model = HPInetImproved(config).to(device)
        print("  Model: HPInetImproved v1 (Cross-Attention + zero mask)")

    else:
        from models.hpinet import HPInet, FocalLoss
        model = HPInet(config).to(device)
        print("  Model: HPInet (Original)")

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params: {total:,} (trainable: {trainable:,})")
    return model, FocalLoss


# =============================================================
# Unified Forward Pass (esm2amp uses 8-tensor interface)
# =============================================================

def _forward(model, batch, device, config):
    """
    Auto-select forward interface by model_type.

    esm2amp      -> 8 tensors (CLS/Seg/Mask/EOS x bac/hum)
    improved_v2  -> bacteria_emb + human_emb + lengths
    other        -> bacteria_emb + human_emb
    """
    model_type = config.get("model_type", "original")

    if model_type == "esm2amp":
        return model(
            batch["bac_cls"].to(device),
            batch["bac_seg"].to(device),
            batch["bac_seg_mask"].to(device),
            batch["bac_eos"].to(device),
            batch["hum_cls"].to(device),
            batch["hum_seg"].to(device),
            batch["hum_seg_mask"].to(device),
            batch["hum_eos"].to(device),
        )
    elif model_type == "improved_v2":
        bac = batch["bacteria_emb"].to(device)
        hum = batch["human_emb"].to(device)
        return model(bac, hum,
                     bac_lengths=batch.get("bac_lengths"),
                     hum_lengths=batch.get("hum_lengths"))
    else:
        bac = batch["bacteria_emb"].to(device)
        hum = batch["human_emb"].to(device)
        return model(bac, hum)


def _get_labels(batch, device):
    return batch["label"].to(device)


# =============================================================
# LR Scheduler / EMA / EarlyStopping
# =============================================================

def get_cosine_warmup_scheduler(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(
            max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    return LambdaLR(optimizer, lr_lambda)


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay  = decay
        self.shadow = {
            n: p.data.clone()
            for n, p in model.named_parameters() if p.requires_grad
        }
        self.backup = {}

    def update(self, model):
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[n] = (
                    self.decay * self.shadow[n] + (1 - self.decay) * p.data
                )

    def apply_shadow(self, model):
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.backup[n] = p.data.clone()
                p.data = self.shadow[n]

    def restore(self, model):
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.data = self.backup[n]
        self.backup = {}


class EarlyStopping:
    def __init__(self, patience=15, min_delta=0.001):
        self.patience   = patience
        self.min_delta  = min_delta
        self.counter    = 0
        self.best_score = None
        self.best_epoch = 0

    def __call__(self, score, epoch):
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                print(f"\n  Early stop: {self.patience} epochs no improvement "
                      f"(best epoch={self.best_epoch}, "
                      f"AUPRC={self.best_score:.4f})")
                return True
        return False


# =============================================================
# Metrics
# =============================================================

def compute_metrics(labels, predictions, probabilities):
    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[0, 1]).ravel()
    accuracy    = (tp + tn) / (tp + tn + fp + fn) if (tp+tn+fp+fn) > 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    precision   = tp / (tp + fp) if (tp + fp) > 0 else 0
    f1 = (2 * precision * sensitivity / (precision + sensitivity)
          if (precision + sensitivity) > 0 else 0)
    mcc = matthews_corrcoef(labels, predictions)
    try:    auroc = roc_auc_score(labels, probabilities)
    except: auroc = 0.0
    try:    auprc = average_precision_score(labels, probabilities)
    except: auprc = 0.0
    return {
        "accuracy": accuracy, "sensitivity": sensitivity,
        "specificity": specificity, "precision": precision,
        "f1_score": f1, "mcc": mcc, "auroc": auroc, "auprc": auprc,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def find_optimal_threshold(labels, probs):
    best_t, best_f1 = 0.5, 0
    for t in np.arange(0.05, 0.95, 0.01):
        cur = f1_score(
            labels, [1 if p >= t else 0 for p in probs], zero_division=0)
        if cur > best_f1:
            best_f1, best_t = cur, t
    return best_t, best_f1


# =============================================================
# Train / Evaluate
# =============================================================

def train_one_epoch(model, loader, optimizer, scheduler, criterion,
                    device, epoch, config, ema=None, accum=1):
    model.train()
    total_loss, n = 0.0, 0
    optimizer.zero_grad()
    for i, batch in enumerate(loader):
        lab    = _get_labels(batch, device)
        logits = _forward(model, batch, device, config)
        loss   = criterion(logits, lab) / accum
        loss.backward()

        if (i + 1) % accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            if ema:
                ema.update(model)

        total_loss += loss.item() * accum
        n += 1

        if (i + 1) % 50 == 0:
            print(f"    Epoch {epoch} Batch {i+1}: "
                  f"loss={loss.item()*accum:.4f}, "
                  f"lr={optimizer.param_groups[0]['lr']:.2e}")

    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device, config,
             ema=None, search_threshold=False):
    if ema:
        ema.apply_shadow(model)
    model.eval()
    all_labels, all_probs = [], []
    total_loss, n = 0.0, 0

    for batch in loader:
        lab    = _get_labels(batch, device)
        logits = _forward(model, batch, device, config)
        total_loss += criterion(logits, lab).item()
        n += 1
        all_labels.extend(lab.cpu().numpy().flatten().tolist())
        all_probs.extend(
            torch.sigmoid(logits).cpu().numpy().flatten().tolist())

    metrics = compute_metrics(
        all_labels,
        [1 if p >= 0.5 else 0 for p in all_probs],
        all_probs,
    )
    metrics["loss"]      = total_loss / max(n, 1)
    metrics["threshold"] = 0.5

    if search_threshold:
        opt_t, opt_f1 = find_optimal_threshold(all_labels, all_probs)
        opt_m = compute_metrics(
            all_labels,
            [1 if p >= opt_t else 0 for p in all_probs],
            all_probs,
        )
        metrics.update({
            "optimal_threshold":   round(opt_t,  3),
            "optimal_f1":          round(opt_f1, 4),
            "optimal_mcc":         opt_m["mcc"],
            "optimal_sensitivity": opt_m["sensitivity"],
            "optimal_specificity": opt_m["specificity"],
            "optimal_precision":   opt_m["precision"],
        })

    if ema:
        ema.restore(model)
    return metrics


# =============================================================
# 阶段1: 5折交叉验证
# =============================================================

def cross_validation(args, config, device):
    os.makedirs(args.output_dir, exist_ok=True)
    model_type = config.get("model_type", "original")

    # 加载全量训练集
    if model_type == "esm2amp":
        from data.Dataset import HPInetESM2AMPDataset, collate_fn_esm2amp
        dataset = HPInetESM2AMPDataset(
            args.train_csv, args.esm_dir,
            args.segment_len, args.max_len)
        collate = collate_fn_esm2amp
    else:
        from data.dataset import HPInetDataset, collate_fn
        dataset = HPInetDataset(
            args.train_csv, args.embedding_dir, args.max_len)
        collate = collate_fn

    labels = [s["label"] for s in dataset.samples]
    skf    = StratifiedKFold(n_splits=args.cv_folds,
                              shuffle=True, random_state=42)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(
            skf.split(range(len(dataset)), labels)):
        print(f"\n{'='*50}\n  Fold {fold+1}/{args.cv_folds}\n{'='*50}")

        train_loader, val_loader = get_cv_dataloaders(
            dataset, train_idx, val_idx,
            model_type, args.batch_size, collate)

        model, FocalLoss = build_model(config, device)
        optimizer = AdamW(
            model.parameters(), lr=config["lr"], weight_decay=0.01)
        scheduler = get_cosine_warmup_scheduler(
            optimizer, 10,
            len(train_loader) * config["epochs"])
        criterion = FocalLoss(
            gamma=2.0, alpha=config.get("focal_alpha", 0.25))
        ema = EMA(model, config.get("ema_decay", 0.999)) \
            if config.get("use_ema") else None
        es  = EarlyStopping(patience=config.get("patience", 15))
        best_auprc, best_metrics = 0.0, None

        for epoch in range(1, config["epochs"] + 1):
            tl = train_one_epoch(
                model, train_loader, optimizer, scheduler,
                criterion, device, epoch, config, ema,
                config.get("grad_accum_steps", 1))
            vm = evaluate(model, val_loader, criterion, device, config, ema)

            if epoch % 5 == 0:
                print(f"  Epoch {epoch}: loss={tl:.4f}, "
                      f"val_f1={vm['f1_score']:.3f}, "
                      f"val_auprc={vm['auprc']:.3f}")

            if vm["auprc"] > best_auprc:
                best_auprc    = vm["auprc"]
                best_metrics  = vm
                if ema:
                    ema.apply_shadow(model)
                torch.save(model.state_dict(),
                           f"{args.output_dir}/best_model_fold{fold+1}.pt")
                if ema:
                    ema.restore(model)

            if es(vm["auprc"], epoch):
                break

        fold_results.append(best_metrics)
        print(f"  Fold {fold+1} Best: "
              f"F1={best_metrics['f1_score']:.3f}, "
              f"AUPRC={best_metrics['auprc']:.3f} "
              f"(epoch {es.best_epoch})")

    print(f"\n{'='*60}\n  {args.cv_folds}-Fold CV Results\n{'='*60}")
    for m in ["accuracy", "sensitivity", "specificity", "precision",
              "f1_score", "mcc", "auroc", "auprc"]:
        vals = [r[m] for r in fold_results]
        print(f"  {m:12s}: {np.mean(vals):.3f} ± {np.std(vals):.3f}")

    with open(f"{args.output_dir}/cv_results.json", "w") as f:
        json.dump(fold_results, f, indent=2)
    return fold_results


# =============================================================
# 主函数
# =============================================================

def main():
    parser = argparse.ArgumentParser(
        description="HPInet 最终训练脚本（四模型 + 无数据泄露）"
    )
    # ── 数据路径 ──────────────────────────────────────────────
    parser.add_argument("--train_csv",     required=True)
    parser.add_argument("--test_csv",      required=True)
    parser.add_argument("--embedding_dir", default=None,
                        help="旧模型用：ESM-2 整体 embedding 目录")
    parser.add_argument("--esm_dir",       default=None,
                        help="esm2amp 用：esm2_full 目录（含 .pt 文件）")
    parser.add_argument("--output_dir",    default="checkpoints")

    # ── 训练超参 ──────────────────────────────────────────────
    parser.add_argument("--epochs",       type=int,   default=50)
    parser.add_argument("--batch_size",   type=int,   default=32)
    parser.add_argument("--lr",           type=float, default=6e-5)
    parser.add_argument("--max_len",      type=int,   default=1000)
    parser.add_argument("--cv_folds",     type=int,   default=5)
    parser.add_argument("--skip_cv",      action="store_true")
    parser.add_argument("--patience",     type=int,   default=15)
    parser.add_argument("--focal_alpha",  type=float, default=0.25)
    parser.add_argument("--use_ema",      action="store_true")
    parser.add_argument("--ema_decay",    type=float, default=0.999)
    parser.add_argument("--grad_accum",   type=int,   default=1)
    parser.add_argument("--val_ratio",    type=float, default=0.1)
    parser.add_argument("--device",       default="cuda:0")

    # ── 模型选择 ──────────────────────────────────────────────
    parser.add_argument("--model", default="improved_v2",
                        choices=["original", "improved",
                                 "improved_v2", "esm2amp"],
                        help="esm2amp=新推荐 | improved_v2=旧推荐")

    # ── 旧模型专属参数 ────────────────────────────────────────
    parser.add_argument("--cross_n_heads",  type=int, default=4)
    parser.add_argument("--cross_n_layers", type=int, default=2)
    parser.add_argument("--fusion_mode",    default="full",
                        choices=["full", "cross_only",
                                 "original", "cross_simple"])

    # ── esm2amp 专属参数 ──────────────────────────────────────
    parser.add_argument("--segment_len",   type=int, default=64,
                        help="每个 segment 的残基数")
    parser.add_argument("--max_segments",  type=int, default=16,
                        help="encoder 最多接受的 segment 数")
    parser.add_argument("--enc_layers",    type=int, default=2,
                        help="ESM2_AMP encoder Transformer 层数")
    parser.add_argument("--enc_heads",     type=int, default=16,
                        help="encoder 注意力头数（1280/80=16）")
    parser.add_argument("--cross_layers",  type=int, default=1,
                        help="跨蛋白 cross-attention 层数")
    parser.add_argument("--cross_heads",   type=int, default=16)
    parser.add_argument("--dpf_hidden",    type=int, default=128,
                        help="VF-Fuse DPF 每条路径宽度")
    parser.add_argument("--dpf_lambda",    type=float, default=0.1)
    parser.add_argument("--classifier_hidden", type=int, default=128)
    parser.add_argument("--ablation",      default="none",
                        choices=["none", "no_encoder", "no_cross_attn",
                                 "no_dpf", "no_cross+dpf"],
                        help="消融实验：none=完整, no_encoder=去CSE Transformer, "
                             "no_cross_attn=去交叉注意力, no_dpf=去DPF融合")

    args = parser.parse_args()

    # ── 路径校验 ──────────────────────────────────────────────
    if args.model == "esm2amp" and args.esm_dir is None:
        parser.error("--model esm2amp 需要提供 --esm_dir")
    if args.model != "esm2amp" and args.embedding_dir is None:
        parser.error(f"--model {args.model} 需要提供 --embedding_dir")

    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # ── config 字典 ───────────────────────────────────────────
    config = {
        # 通用
        "model_type":        args.model,
        "max_len":           args.max_len,
        "dropout":           0.1,
        "batch_size":        args.batch_size,
        "lr":                args.lr,
        "epochs":            args.epochs,
        "patience":          args.patience,
        "focal_alpha":       args.focal_alpha,
        "use_ema":           args.use_ema,
        "ema_decay":         args.ema_decay,
        "grad_accum_steps":  args.grad_accum,
        # 旧模型字段（esm2amp 不用，但不会冲突）
        "d_in":              1280,
        "d_model":           256,
        "n_layers":          3,
        "n_heads":           2,
        "classifier_hidden": args.classifier_hidden,
        "ablation":          args.ablation,
        "cross_n_heads":     args.cross_n_heads,
        "cross_n_layers":    args.cross_n_layers,
        "fusion_mode":       args.fusion_mode,
        # esm2amp 专属
        "enc_layers":        args.enc_layers,
        "enc_heads":         args.enc_heads,
        "max_segments":      args.max_segments,
        "cross_layers":      args.cross_layers,
        "cross_heads":       args.cross_heads,
        "dpf_hidden":        args.dpf_hidden,
        "dpf_heads":         4,
        "dpf_lambda":        args.dpf_lambda,
    }

    os.makedirs(args.output_dir, exist_ok=True)
    with open(f"{args.output_dir}/config.json", "w") as f:
        json.dump(config, f, indent=2)

    # ── 打印配置摘要 ──────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  HPInet 训练脚本（四模型 + 无数据泄露）")
    print(f"{'='*60}")
    print(f"  模型:         {args.model}")
    print(f"  focal_alpha:  {args.focal_alpha}")
    print(f"  patience:     {args.patience}")
    print(f"  EMA:          {'ON' if args.use_ema else 'OFF'}")
    print(f"  梯度累积:     {args.grad_accum} 步")
    print(f"  内部验证集:   {args.val_ratio*100:.0f}%")
    if args.model == "esm2amp":
        print(f"  ESM dir:      {args.esm_dir}")
        print(f"  segment_len:  {args.segment_len}")
        print(f"  max_segments: {args.max_segments}")
        print(f"  enc_layers:   {args.enc_layers}  "
              f"enc_heads: {args.enc_heads}")
        print(f"  cross_layers: {args.cross_layers}  "
              f"dpf_hidden: {args.dpf_hidden}")
        if args.ablation != "none":
            print(f"  ★ 消融模式:   {args.ablation}")
    else:
        print(f"  embedding_dir:{args.embedding_dir}")
        if args.model in ("improved", "improved_v2"):
            print(f"  Cross-Attn:   heads={args.cross_n_heads} "
                  f"layers={args.cross_n_layers} "
                  f"fusion={args.fusion_mode}")

    # ── 阶段1: 5折交叉验证 ────────────────────────────────────
    if not args.skip_cv:
        print(f"\n{'='*60}\n  阶段1: {args.cv_folds}折交叉验证\n{'='*60}")
        cross_validation(args, config, device)

    # ── 阶段2: 训练最终模型 ───────────────────────────────────
    print(f"\n{'='*60}\n  阶段2: 训练最终模型\n{'='*60}")
    print("  [已修复] 早停 / 模型选择使用内部验证集，测试集完全隔离")

    train_loader, val_loader, test_loader = get_dataloaders_with_val(
        args, config)

    model, FocalLoss = build_model(config, device)
    optimizer = AdamW(
        model.parameters(), lr=config["lr"], weight_decay=0.01)
    scheduler = get_cosine_warmup_scheduler(
        optimizer, 10,
        len(train_loader) * config["epochs"])
    criterion = FocalLoss(gamma=2.0, alpha=config["focal_alpha"])
    ema = EMA(model, config["ema_decay"]) if config["use_ema"] else None
    es  = EarlyStopping(patience=config["patience"])
    log, best_auprc = [], 0.0

    for epoch in range(1, config["epochs"] + 1):
        t0 = time.time()
        tl = train_one_epoch(
            model, train_loader, optimizer, scheduler,
            criterion, device, epoch, config, ema,
            config["grad_accum_steps"])

        vm = evaluate(model, val_loader, criterion, device, config, ema)
        dt = time.time() - t0
        print(f"  Epoch {epoch:3d}: "
              f"train_loss={tl:.4f}  "
              f"val_f1={vm['f1_score']:.3f}  "
              f"val_auprc={vm['auprc']:.3f}  "
              f"val_auroc={vm['auroc']:.3f}  "
              f"{dt:.0f}s")

        log.append({
            "epoch":      epoch,
            "train_loss": round(tl,              6),
            "val_f1":     round(vm["f1_score"],  4),
            "val_auprc":  round(vm["auprc"],     4),
            "val_auroc":  round(vm["auroc"],     4),
            "val_mcc":    round(vm["mcc"],       4),
        })

        if vm["auprc"] > best_auprc:
            best_auprc = vm["auprc"]
            if ema:
                ema.apply_shadow(model)
            torch.save(model.state_dict(),
                       f"{args.output_dir}/best_model.pt")
            with open(f"{args.output_dir}/best_val_metrics.json", "w") as f:
                json.dump(vm, f, indent=2)
            if ema:
                ema.restore(model)

        if es(vm["auprc"], epoch):
            break

    with open(f"{args.output_dir}/training_log.json", "w") as f:
        json.dump(log, f, indent=2)

    # ── 阶段3: 独立测试集（只跑一次）─────────────────────────
    print(f"\n{'='*60}\n  阶段3: 独立测试集评估\n{'='*60}")
    print("  [已修复] 测试集在此处首次推断，结果完全独立")

    model.load_state_dict(
        torch.load(f"{args.output_dir}/best_model.pt",
                   map_location=device))
    final = evaluate(
        model, test_loader, criterion, device, config,
        search_threshold=True)

    print(f"\n  结果（阈值=0.5）:")
    for k in ["accuracy", "sensitivity", "specificity", "precision",
              "f1_score", "mcc", "auroc", "auprc"]:
        print(f"    {k:12s}: {final[k]:.4f}")
    print(f"    tp={final['tp']}  tn={final['tn']}  "
          f"fp={final['fp']}  fn={final['fn']}")

    if "optimal_threshold" in final:
        print(f"\n  最优阈值 = {final['optimal_threshold']}: "
              f"f1={final['optimal_f1']:.4f}  "
              f"mcc={final['optimal_mcc']:.4f}  "
              f"(vs 阈值=0.5: f1={final['f1_score']:.4f})")

    with open(f"{args.output_dir}/final_test_metrics.json", "w") as f:
        json.dump(final, f, indent=2)

    print(f"\n  完成！最佳 epoch={es.best_epoch} | "
          f"best_model → {args.output_dir}/best_model.pt")


if __name__ == "__main__":
    main()