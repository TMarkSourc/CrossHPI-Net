"""Dataset utilities for CrossHPI-Net three-granularity ESM-2 features."""

import csv
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset


REQUIRED_COLUMNS = {
    "pathogen_protein_id",
    "human_protein_id",
    "label",
}


def make_segments(
    residues: torch.Tensor,
    segment_len: int = 64,
) -> torch.Tensor:
    """Mean-pool residue embeddings into fixed-width sequence segments."""
    if residues.ndim != 2:
        raise ValueError(
            f"Expected residue embeddings with shape (L, D), got {residues.shape}"
        )
    if residues.size(0) == 0:
        raise ValueError("A protein must contain at least one residue embedding")
    if segment_len <= 0:
        raise ValueError("segment_len must be positive")

    n_segments = math.ceil(residues.size(0) / segment_len)
    return torch.stack(
        [
            residues[start : start + segment_len].mean(dim=0)
            for start in range(0, n_segments * segment_len, segment_len)
        ],
        dim=0,
    )


class CrossHPIDataset(Dataset):
    """Load precomputed ESM-2 CLS, residue, and EOS representations."""

    def __init__(
        self,
        csv_path,
        esm_dir,
        segment_len: int = 64,
        max_residues: int = 1000,
    ):
        self.esm_dir = Path(esm_dir)
        self.segment_len = segment_len
        self.max_residues = max_residues
        self.samples = []

        with Path(csv_path).open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            missing = REQUIRED_COLUMNS.difference(reader.fieldnames or [])
            if missing:
                raise ValueError(
                    f"{csv_path} is missing required columns: {sorted(missing)}"
                )
            for row in reader:
                label = int(row["label"])
                if label not in (0, 1):
                    raise ValueError(f"Labels must be 0 or 1, got {label}")
                self.samples.append(
                    {
                        "pathogen_id": row["pathogen_protein_id"].strip(),
                        "human_id": row["human_protein_id"].strip(),
                        "label": label,
                    }
                )

        self._cache = {}

    def __len__(self):
        return len(self.samples)

    def _load_one(self, protein_id):
        if protein_id in self._cache:
            return self._cache[protein_id]

        path = self.esm_dir / f"{protein_id}.pt"
        if not path.exists():
            raise FileNotFoundError(f"ESM-2 feature not found: {path}")

        feature = torch.load(path, map_location="cpu")
        required = {"cls", "residues", "eos"}
        missing = required.difference(feature)
        if missing:
            raise KeyError(f"{path} is missing feature keys: {sorted(missing)}")

        cls = feature["cls"].float()
        residues = feature["residues"][: self.max_residues].float()
        eos = feature["eos"].float()
        segments = make_segments(residues, self.segment_len)

        self._cache[protein_id] = (cls, segments, eos)
        return self._cache[protein_id]

    def __getitem__(self, index):
        sample = self.samples[index]
        bac_cls, bac_seg, bac_eos = self._load_one(sample["pathogen_id"])
        hum_cls, hum_seg, hum_eos = self._load_one(sample["human_id"])
        return {
            "bac_cls": bac_cls,
            "bac_seg": bac_seg,
            "bac_eos": bac_eos,
            "hum_cls": hum_cls,
            "hum_seg": hum_seg,
            "hum_eos": hum_eos,
            "label": torch.tensor([sample["label"]], dtype=torch.float32),
            "pathogen_id": sample["pathogen_id"],
            "human_id": sample["human_id"],
        }


def collate_crosshpi(batch):
    """Pad segment tensors and return masks compatible with PyTorch attention."""
    batch_size = len(batch)
    embedding_dim = batch[0]["bac_cls"].size(0)
    max_bac_segments = max(item["bac_seg"].size(0) for item in batch)
    max_hum_segments = max(item["hum_seg"].size(0) for item in batch)

    bac_segments = torch.zeros(batch_size, max_bac_segments, embedding_dim)
    hum_segments = torch.zeros(batch_size, max_hum_segments, embedding_dim)
    bac_mask = torch.ones(batch_size, max_bac_segments, dtype=torch.bool)
    hum_mask = torch.ones(batch_size, max_hum_segments, dtype=torch.bool)
    labels = torch.zeros(batch_size, 1)

    for index, item in enumerate(batch):
        n_bac = item["bac_seg"].size(0)
        n_hum = item["hum_seg"].size(0)
        bac_segments[index, :n_bac] = item["bac_seg"]
        hum_segments[index, :n_hum] = item["hum_seg"]
        bac_mask[index, :n_bac] = False
        hum_mask[index, :n_hum] = False
        labels[index] = item["label"]

    return {
        "bac_cls": torch.stack([item["bac_cls"] for item in batch]),
        "bac_seg": bac_segments,
        "bac_seg_mask": bac_mask,
        "bac_eos": torch.stack([item["bac_eos"] for item in batch]),
        "hum_cls": torch.stack([item["hum_cls"] for item in batch]),
        "hum_seg": hum_segments,
        "hum_seg_mask": hum_mask,
        "hum_eos": torch.stack([item["hum_eos"] for item in batch]),
        "label": labels,
        "pathogen_ids": [item["pathogen_id"] for item in batch],
        "human_ids": [item["human_id"] for item in batch],
    }


def get_dataloaders(
    train_csv,
    test_csv,
    esm_dir,
    segment_len=64,
    max_residues=1000,
    batch_size=32,
    num_workers=0,
):
    """Construct training and independent-test data loaders."""
    train_dataset = CrossHPIDataset(
        train_csv, esm_dir, segment_len, max_residues
    )
    test_dataset = CrossHPIDataset(
        test_csv, esm_dir, segment_len, max_residues
    )
    loader_options = {
        "batch_size": batch_size,
        "collate_fn": collate_crosshpi,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    return (
        DataLoader(train_dataset, shuffle=True, drop_last=True, **loader_options),
        DataLoader(test_dataset, shuffle=False, **loader_options),
    )


# Backward-compatible names used by the original training script.
HPInetESM2AMPDataset = CrossHPIDataset
collate_fn_esm2amp = collate_crosshpi
get_esm2amp_dataloaders = get_dataloaders
