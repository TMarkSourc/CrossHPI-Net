# CrossHPI-Net 实验对话记录

## 模型架构

- ESM-2 (esm2_t33_650M_UR50D) 提取三粒度特征：CLS + 64aa segment mean pool + EOS
- CSE Encoder (Contextual Segment Encoder)：Type Embedding + Segment Position Encoding + Transformer
- BCAF (Bidirectional Cross-Attention Fusion)：双向残基级交叉注意力
- VF-Fuse DPF：SN/SP 双路径门控融合（六 Stage）
- 消融开关：'none' | 'no_encoder' | 'no_cross_attn' | 'no_dpf' | 'no_cross+dpf'

## 关键实验数据

### 模型性能
- Test: AUROC=0.918, AUPRC=0.713, F1=0.558, MCC=0.576
- 5-Fold CV: AUROC=0.923±0.010, AUPRC=0.705±0.023
- Optimal threshold (0.34): F1=0.661, MCC=0.628

### 消融实验（5-Fold CV）
- 完整：AUROC=0.923, AUPRC=0.705
- no_encoder：AUROC=0.923, AUPRC=0.705（无差异）
- no_cross_attn：AUROC=0.925, AUPRC=0.698
- no_cross+dpf：AUROC=0.924, AUPRC=0.710
- ESM-2 mean pool：AUROC=0.914, AUPRC=0.726
- 结论：所有模块对预测精度贡献 ΔAUROC<0.01，价值全在可解释性

### 可解释性 7 指标对比
| Signal | Positive | Negative | Distinguish |
|--------|:---:|:---:|:--:|
| Domain enrichment | 1.38× | 1.60× | ✗ (inverted) |
| Hotspot enrichment | 1.93× | 2.26× | ✗ (inverted) |
| Cross-attn peak | 0.117 | 0.137 | ✗ |
| Cross-attn entropy | 3.99 | 3.93 | ✗ |
| DPF gate deviation | 0.014 | 0.017 | ✗ |
| SN magnitude | 11.41 | 12.01 | ✗ |
| **SN/SP ratio** | **1.053** | **1.005** | **✓** (p=2×10⁻¹³) |

### 识别 vs 互作（长度相关）
- Cross-attn peak: |r|=0.631 (strong, recognition)
- SN/SP ratio: |r|=0.077 (independent, interaction)

### Spearman 层内分解
- All: r=0.315 (p=6×10⁻⁴⁶)
- Within-pos: r=0.465 (p=8×10⁻¹¹)
- Within-neg: r=0.274 (p=1×10⁻³¹)

### Within-pathogen control
- 17/24 (71%) Δratio>0, Wilcoxon p=1.12×10⁻³

### 对比实验
- TUnA: AUROC=0.931, AUPRC=0.720
- HPIP: AUROC=0.917, AUPRC=0.703
- SENSE-PPI: AUROC=0.902, AUPRC=0.646
- PLM-interact: AUROC=0.872, AUPRC=0.597
- PIPR: AUROC=0.891, AUPRC=0.539
- D-SCRIPT: AUROC=0.707, AUPRC=0.212
- Topsy-Turvy: AUROC=0.473, AUPRC=0.098

### ESM-2 + ML Baselines (CSE full, 15360-dim)
- LGBM: CV AUROC=0.916, Test AUPRC=0.694
- XGBoost: CV AUROC=0.914, Test AUPRC=0.685
- RF: CV AUROC=0.913, Test AUPRC=0.640
- LR: CV AUROC=0.864, Test AUPRC=0.570
- SVM Linear: CV AUROC=0.848, Test AUPRC=0.535
- SVM PCA256+RBF: CV AUROC=0.926, Test AUPRC=0.620

### 分泌类型分层
- T3SS (n=736): CrossHPI-Net AUPRC=0.767
- T4SS (n=658): CrossHPI-Net AUPRC=0.537

## 核心代码文件

### 训练
- Train_APM.py：训练脚本（5-折 CV + 消融）
- dataset_esm2amp.py：三粒度数据加载
- Extract_esm2_full.py：ESM-2 嵌入提取

### 模型
- Hpinet esm2amp.py：完整模型（CSE + BCAF + DPF）
- hpinet_esm2amp.py（models/）：消融版本

### 可解释性
- make_figure_6_sn_sp_ratio.py：SN/SP ratio 四面板
- stage4_validation.py：长度相关 + within-pathogen
- validate_recognition_vs_interaction.py：7 指标对比
- fig_attention_aligned.py：PipB2-MARK2 case study

## 消融实验配置
```python
config['ablation'] = 'none'          # 完整模型
config['ablation'] = 'no_encoder'    # 去 Self-Attention
config['ablation'] = 'no_cross_attn' # 去 Cross-Attention
config['ablation'] = 'no_dpf'        # 去 DPF（六路拼接替代）
config['ablation'] = 'no_cross+dpf'  # 去 Cross + DPF
```

## 训练命令
```bash
python Train_APM.py \
    --train_csv train_set.csv \
    --test_csv test_set.csv \
    --esm_dir esm2_full/ \
    --output_dir checkpoints/ \
    --model esm2amp \
    --segment_len 64 --max_segments 16 --enc_layers 2 \
    --batch_size 16 --lr 3e-5 --focal_alpha 0.25 \
    --epochs 30 --patience 8 --val_ratio 0.1 --cv_folds 5 \
    --ablation none
```
