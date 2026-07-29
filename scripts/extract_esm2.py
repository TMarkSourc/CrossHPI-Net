"""Extract CLS, residue, and EOS embeddings with ESM-2 650M."""

import argparse
from pathlib import Path

import esm
import torch
from Bio import SeqIO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract CrossHPI-Net input features from protein FASTA files"
    )
    parser.add_argument("--input", nargs="+", required=True, help="Input FASTA files")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--max_residues",
        type=int,
        default=1000,
        help="Maximum residues retained per protein (default: 1000)",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="PyTorch device; falls back to CPU when CUDA is unavailable",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing feature files",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(
        args.device if torch.cuda.is_available() else "cpu"
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().to(device)
    batch_converter = alphabet.get_batch_converter()
    representation_layer = 33

    records = []
    for fasta_path in args.input:
        records.extend(SeqIO.parse(fasta_path, "fasta"))

    for index, record in enumerate(records, start=1):
        protein_id = record.id
        output_path = output_dir / f"{protein_id}.pt"
        if output_path.exists() and not args.overwrite:
            print(f"[{index}/{len(records)}] skip {protein_id}")
            continue

        full_sequence = str(record.seq).upper().replace("*", "")
        sequence = full_sequence[: args.max_residues]
        _, _, tokens = batch_converter([(protein_id, sequence)])
        tokens = tokens.to(device)

        with torch.inference_mode():
            output = model(
                tokens,
                repr_layers=[representation_layer],
                return_contacts=False,
            )

        representation = output["representations"][representation_layer][0]
        feature = {
            "cls": representation[0].cpu(),
            "residues": representation[1 : len(sequence) + 1].cpu(),
            "eos": representation[len(sequence) + 1].cpu(),
            "protein_id": protein_id,
            "original_length": len(full_sequence),
            "retained_length": len(sequence),
        }
        torch.save(feature, output_path)
        suffix = " (truncated)" if len(sequence) < len(full_sequence) else ""
        print(
            f"[{index}/{len(records)}] saved {protein_id}: "
            f"{len(sequence)} residues{suffix}"
        )


if __name__ == "__main__":
    main()
