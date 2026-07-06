# CrossHPI-Net

Inspired by dual-pathway gated fusion , we propose CrossHPI-Net , an interpretable bacterial–host
protein interaction (HPI) prediction framework. The framework first utilizes the pretrained protein language model
ESM-2 to generate three-granularity (CLS / Segment / EOS) feature embeddings for each input protein sequence,
initiating the feature extraction process. These features are then jointly processed by a Siamese Transformer encoder and
a bidirectional cross-protein attention module. The former leverages self-attention mechanisms to model hierarchical
dependencies within individual proteins, whereas the latter constructs bidirectional Query ↔ Key attention matrices at
the segment level, effectively capturing segment-level interaction patterns between bacterial effector and human host
proteins . Finally, protein-level representations are passed into a dual-pathway gated fusion (DPF) module,
where adaptive SN/SP dual-pathway integration is performed before a lightweight classifier outputs the interaction
probability .

<p align="center">
  <img src="Model architecture diagram.png" width="900">
</p>

## Install

```bash
<strong>git clone https://github.com/your-username/CrossHPI-Net
cd CrossHPI-Net
conda env create --file environment.yml
conda activate crosshpi<strong>
```

## Data Preparation

1. Download protein sequences in FASTA format
2. Extract ESM-2 embeddings (three-granularity: CLS / segment / EOS):

```bash<pre><strong>
python scripts/Extract_esm2_full.py --input proteins.fasta --out_dir esm2_full/<strong><pre>
```
## Training

```bash
<pre><strong>python scripts/Train_APM.py \
    --train_csv data/train_set.csv \
    --test_csv  data/test_set.csv \
    --esm_dir   esm2_full/ \
    --output_dir checkpoints/ \
    --model esm2amp \
    --segment_len 64 --max_segments 16 --enc_layers 2 \
    --batch_size 16 --lr 3e-5 --focal_alpha 0.25 \
    --epochs 30 --patience 8 --val_ratio 0.1 --cv_folds 5<strong><pre>
```
3. Prepare train/test CSV with columns: `pathogen_protein_id,human_protein_id,label`
# PipB2–MARK2. 
Segment importance was overlaid on the protein domain architecture, identifying the KA1 autoinhibitory domain (aa 739–788) as the primary candidate target. The cross-protein attention heatmap further supported the localization of this region, while the convergent evolution model suggested that PipB2 and SARS-CoV-2 Orf9b independently target the regulatory domain of MARK2.


<p align="center">
  <img src="Png\Fig_05.png" width="900">
</p>


## Contact
If you have any questions, please contact Hong Tao at: 2522111011@stu.xmut.edu.cn





