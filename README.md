# CrossHPI-Net

CrossHPI-Net is an interpretable deep-learning framework for predicting
bacterial effector--human host protein interactions. It combines frozen ESM-2
representations at CLS, segment, and EOS granularity with a Siamese Transformer
encoder, bidirectional cross-protein attention, and dual-pathway gated fusion.

![CrossHPI-Net architecture](figures/model_architecture.png)

## Repository contents

```text
analysis/       Interpretability and figure-generation scripts
checkpoints/    Trained CrossHPI-Net checkpoints
data/           Train/test pairs and small demonstration features
figures/        Manuscript figures and architecture diagram
models/         CrossHPI-Net model implementation
scripts/        Feature extraction and training entry points
sequences/      Bacterial and human protein FASTA files
```

The included pair-level split contains 17,494 training pairs and 1,943 held-out
test pairs. Putative negatives are computationally generated and should not be
interpreted as experimentally validated non-interactions. The released split
tests unseen protein-pair combinations; individual proteins are not required
to be disjoint between training and test sets.

## Installation

```bash
git clone https://github.com/HongTao017/CrossHPI-Net.git
cd CrossHPI-Net
conda env create --file environment.yml
conda activate CrossHPI-Net
```

The experiments were run with Python 3.9 and PyTorch on an NVIDIA GPU. ESM-2
feature extraction can run on CPU but is substantially slower.

## ESM-2 feature extraction

ESM-2 embeddings are not committed because of their size. Generate the required
CLS, residue, and EOS tensors from the released FASTA files:

```bash
python scripts/extract_esm2.py \
  --input sequences/bacteria_protein/bacteria_protein_sequences.fasta \
          sequences/human_protein/human_protein_sequences.fasta \
  --output_dir esm2_full \
  --max_residues 1000
```

CrossHPI-Net uses `esm2_t33_650M_UR50D`. Consistent with the released training
configuration, sequences longer than 1,000 residues are truncated during
feature extraction and model input construction.

## Training and independent testing

The following command matches the principal manuscript configuration:

```bash
python scripts/Train.py \
  --train_csv data/train_set.csv \
  --test_csv data/test_set.csv \
  --esm_dir esm2_full \
  --output_dir outputs/main \
  --model esm2amp \
  --segment_len 64 \
  --max_len 1000 \
  --max_segments 16 \
  --enc_layers 4 \
  --enc_heads 16 \
  --cross_layers 1 \
  --cross_heads 16 \
  --batch_size 32 \
  --lr 6e-5 \
  --epochs 30 \
  --patience 15 \
  --focal_alpha 0.25 \
  --val_ratio 0.1 \
  --cv_folds 5
```

Model selection and early stopping use an internal validation subset. The
independent test set is evaluated only after final model selection, using the
fixed decision threshold of 0.5. The script writes the resolved configuration,
fold checkpoints, training log, best model, and final test metrics to the
selected output directory.

## Reported independent-test performance

| Model | AUROC | AUPRC | F1 | MCC |
|---|---:|---:|---:|---:|
| CrossHPI-Net | 0.918 | 0.713 | 0.558 | 0.576 |

## Interpretability analyses

The `analysis/` directory contains the released SN/SP ratio, sequence-length
control, within-pathogen control, and PipB2--MARK2 case-study scripts. Inspect
the command-line interface of each reusable analysis script before execution:

```bash
python analysis/sn_sp_ratio.py --help
python analysis/stage4_validation.py --help
python analysis/validate_recognition_vs_interaction.py --help
python analysis/attention_aligned.py --help
```

Attention and SN/SP signals are model-derived explanatory evidence rather than
direct experimental confirmation of physical binding interfaces.

## Contact

Correspondence: Hua Shi, `shihua@xmut.edu.cn`

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
