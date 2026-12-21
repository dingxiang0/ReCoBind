"""CSV, fixed partitions, and cached residue features for the public model."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

from .utils import sequence_id

AA = "ACDEFGHIKLMNPQRSTVWYX"
AA_TO_ID = {aa: i + 1 for i, aa in enumerate(AA)}
PAD, SEP = 0, len(AA_TO_ID) + 1
ANTIBODY_LINKER = "GGGGSGGGGSGGGGS"

COLUMNS = {
    "antigen_name": "Ag_Name",
    "antigen": "Ag_Seq",
    "heavy": "Ab/Nano H_Chain AA",
    "light": "Ab/Nano L_Chain AA",
    "kd": "Affinity_Kd(M)",
    "label": "Label",
}
CDR_COLUMNS = [
    "Ab/Nano_CDR H1", "Ab/Nano_CDR H2", "Ab/Nano_CDR H3",
    "Ab/Nano_CDR L1", "Ab/Nano_CDR L2", "Ab/Nano_CDR L3",
]
ENTITY_ID_COLUMNS = {"antigen": "Antigen_ID", "antibody": "Antibody_ID"}


def clean_sequence(value: Any) -> str:
    seq = "".join(str(value).upper().split()) if pd.notna(value) else ""
    return "".join(aa if aa in AA_TO_ID else "X" for aa in seq)


def encode_segments(segments: list[str], max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    ids: list[int] = []
    for i, segment in enumerate(segments):
        if i:
            ids.append(SEP)
        ids.extend(AA_TO_ID.get(aa, AA_TO_ID["X"]) for aa in clean_sequence(segment))
    if len(ids) > max_len:
        left = max_len // 2
        ids = ids[:left] + ids[-(max_len - left):]
    mask = [True] * len(ids)
    ids += [PAD] * (max_len - len(ids))
    mask += [False] * (max_len - len(mask))
    return torch.tensor(ids), torch.tensor(mask, dtype=torch.bool)


def encode_segments_with_segment_ids(segments: list[str], max_len: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode concatenated segments and keep each residue's source segment.

    Segment ids are 1-based for real residues and 0 for PAD/SEP:
    1=H1, 2=H2, 3=H3, 4=L1, 5=L2, 6=L3 for the current CDR use case.
    """
    ids: list[int] = []
    segment_ids: list[int] = []
    for i, segment in enumerate(segments):
        if i:
            ids.append(SEP)
            segment_ids.append(0)
        cleaned = clean_sequence(segment)
        ids.extend(AA_TO_ID.get(aa, AA_TO_ID["X"]) for aa in cleaned)
        segment_ids.extend([i + 1] * len(cleaned))
    if len(ids) > max_len:
        left = max_len // 2
        ids = ids[:left] + ids[-(max_len - left):]
        segment_ids = segment_ids[:left] + segment_ids[-(max_len - left):]
    mask = [True] * len(ids)
    ids += [PAD] * (max_len - len(ids))
    segment_ids += [0] * (max_len - len(segment_ids))
    mask += [False] * (max_len - len(mask))
    return torch.tensor(ids), torch.tensor(mask, dtype=torch.bool), torch.tensor(segment_ids, dtype=torch.long)


def load_and_validate_table(path: str | Path, require_targets: bool = True) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required: list[str] = []
    if require_targets:
        required.append(COLUMNS["label"])
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    optional_text = [COLUMNS["antigen_name"], COLUMNS["antigen"], COLUMNS["heavy"], COLUMNS["light"],
                     *CDR_COLUMNS, *ENTITY_ID_COLUMNS.values()]
    for c in optional_text:
        if c not in frame:
            frame[c] = ""
    for c in [COLUMNS["antigen"], COLUMNS["heavy"], COLUMNS["light"], *CDR_COLUMNS]:
        frame[c] = frame[c].map(clean_sequence)
    if COLUMNS["kd"] not in frame:
        frame[COLUMNS["kd"]] = np.nan
    if COLUMNS["label"] not in frame:
        frame[COLUMNS["label"]] = 0
    frame[COLUMNS["label"]] = pd.to_numeric(frame[COLUMNS["label"]], errors="raise").astype(int)
    if not set(frame[COLUMNS["label"]].unique()).issubset({0, 1}):
        raise ValueError("Label must contain only 0/1")
    frame["sample_id"] = [f"row_{i}" for i in range(len(frame))]
    frame["antigen_id"] = [
        str(explicit).strip() if pd.notna(explicit) and str(explicit).strip() else (sequence_id("ag", seq) if seq else "")
        for explicit, seq in zip(frame[ENTITY_ID_COLUMNS["antigen"]], frame[COLUMNS["antigen"]])
    ]
    frame["antibody_id"] = [
        str(explicit).strip() if pd.notna(explicit) and str(explicit).strip() else (sequence_id("ab", h, l) if h or l else "")
        for explicit, h, l in zip(frame[ENTITY_ID_COLUMNS["antibody"]], frame[COLUMNS["heavy"]], frame[COLUMNS["light"]])
    ]
    return frame


def create_group_splits(frame: pd.DataFrame, group_column: str, train_fraction: float,
                        val_fraction: float, seed: int) -> dict[str, np.ndarray]:
    groups = frame[group_column].astype(str)
    first = GroupShuffleSplit(n_splits=1, train_size=train_fraction, random_state=seed)
    train_idx, rest_idx = next(first.split(frame, groups=groups))
    relative_val = val_fraction / (1.0 - train_fraction)
    second = GroupShuffleSplit(n_splits=1, train_size=relative_val, random_state=seed + 1)
    val_rel, test_rel = next(second.split(frame.iloc[rest_idx], groups=groups.iloc[rest_idx]))
    return {"train": train_idx, "val": rest_idx[val_rel], "test": rest_idx[test_rel]}


def save_splits(frame: pd.DataFrame, splits: dict[str, np.ndarray], directory: str | Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, indices in splits.items():
        frame.iloc[indices].to_csv(directory / f"{name}.csv", index=False)


def load_splits(frame: pd.DataFrame, directory: str | Path,
                group_column: str | None = None) -> dict[str, np.ndarray]:
    """Load a canonical split by sample_id and validate coverage and group isolation."""
    directory = Path(directory)
    if frame["sample_id"].duplicated().any():
        raise ValueError("Current data contains duplicate sample_id values")
    id_to_index = pd.Series(np.arange(len(frame)), index=frame["sample_id"].astype(str))
    expected_ids = set(id_to_index.index)
    seen: set[str] = set()
    splits: dict[str, np.ndarray] = {}
    for name in ("train", "val", "test"):
        path = directory / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Fixed split file not found: {path}")
        split_frame = pd.read_csv(path, usecols=lambda column: column == "sample_id")
        if "sample_id" not in split_frame:
            raise ValueError(f"Fixed split file lacks sample_id: {path}")
        ids = split_frame["sample_id"].astype(str).tolist()
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate sample_id values in fixed split: {path}")
        unknown = set(ids) - expected_ids
        if unknown:
            raise ValueError(f"Fixed split {path} contains {len(unknown)} unknown sample_id values")
        overlap = set(ids) & seen
        if overlap:
            raise ValueError(f"Fixed splits overlap on {len(overlap)} sample_id values")
        seen.update(ids)
        splits[name] = id_to_index.loc[ids].to_numpy(dtype=np.int64)
    missing = expected_ids - seen
    if missing:
        raise ValueError(f"Fixed splits omit {len(missing)} current samples")
    if group_column:
        group_sets = {
            name: set(frame.iloc[indices][group_column].astype(str))
            for name, indices in splits.items()
        }
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = group_sets[left] & group_sets[right]
            if overlap:
                raise ValueError(
                    f"Fixed splits leak {len(overlap)} {group_column} groups between {left} and {right}"
                )
    return splits


class EmbeddingStore:
    """Residue-level pretrained embedding store, e.g. frozen ESM-2 features."""

    def __init__(self, manifest_path: str | Path | None, embedding_dim: int):
        self.embedding_dim = int(embedding_dim or 0)
        self.paths: dict[tuple[str, str], Path] = {}
        self.alignment_paths: dict[tuple[str, str], Path] = {}
        self.residue_slices: dict[tuple[str, str], tuple[int, int]] = {}
        self._mmap_arrays: dict[Path, np.ndarray] = {}
        if manifest_path and Path(manifest_path).exists():
            manifest_path = Path(manifest_path)
            manifest = pd.read_csv(manifest_path)
            base = manifest_path.parent
            for row in manifest.itertuples(index=False):
                path = Path(row.path)
                key = (str(row.entity_type), str(row.entity_id))
                self.paths[key] = path if path.is_absolute() else base / path
                start, length = getattr(row, "residue_offset", None), getattr(row, "residue_count", None)
                if path.suffix == ".npy":
                    if pd.isna(start) or pd.isna(length) or int(start) != start or int(length) != length:
                        raise ValueError(f"Packed embedding requires integer offset and count: {key}")
                    if start < 0 or length <= 0:
                        raise ValueError(f"Invalid packed embedding slice: {key}")
                    self.residue_slices[key] = (int(start), int(length))
                alignment = str(getattr(row, "alignment_path", "") or "")
                if alignment and alignment.lower() != "nan":
                    alignment_path = Path(alignment)
                    self.alignment_paths[key] = (alignment_path if alignment_path.is_absolute()
                                                 else base / alignment_path)

    def get(self, entity_type: str, entity_id: str, max_len: int) -> tuple[torch.Tensor, torch.Tensor, bool]:
        shape = (max_len, self.embedding_dim)
        if self.embedding_dim <= 0:
            return torch.zeros(shape), torch.zeros(max_len, dtype=torch.bool), False
        key = (entity_type, entity_id)
        path = self.paths.get(key)
        if path is None:
            return torch.zeros(shape, dtype=torch.float32), torch.zeros(max_len, dtype=torch.bool), False
        if key in self.residue_slices:
            if path not in self._mmap_arrays:
                self._mmap_arrays[path] = np.load(path, mmap_mode="r", allow_pickle=False)
            array = self._mmap_arrays[path]
            start, length = self.residue_slices[key]
            if array.ndim != 2 or array.shape[1] != self.embedding_dim or start + length > len(array):
                raise ValueError(f"Invalid packed embedding array or index for {key}: {path}")
            embedding = array[start:start + length]
        else:
            if not path.exists():
                return torch.zeros(shape, dtype=torch.float32), torch.zeros(max_len, dtype=torch.bool), False
            with np.load(path) as item:
                embedding = np.asarray(item["embedding"], dtype=np.float32)
        if embedding.ndim != 2 or embedding.shape[1] != self.embedding_dim or len(embedding) == 0:
            return torch.zeros(shape, dtype=torch.float32), torch.zeros(max_len, dtype=torch.bool), False
        alignment_path = self.alignment_paths.get(key)
        if alignment_path is not None:
            if not alignment_path.exists():
                raise FileNotFoundError(f"embedding alignment not found: {alignment_path}")
            with np.load(alignment_path, allow_pickle=False) as mapping:
                source = np.asarray(mapping["source_indices"], dtype=np.int64)
                target = np.asarray(mapping["target_indices"], dtype=np.int64)
                target_length = int(mapping["target_length"])
                heavy_length = int(mapping["heavy_length"]) if entity_type == "antibody" else 0
            if (len(source) != len(target) or not len(source) or target_length < 1
                    or (source < 0).any() or (source >= len(embedding)).any()
                    or (target < 0).any() or (target >= target_length).any()
                    or len(np.unique(target)) != len(target)):
                raise ValueError(f"invalid embedding alignment for {key}: {alignment_path}")
            if entity_type == "antibody":
                if not 0 <= heavy_length <= target_length:
                    raise ValueError(f"invalid heavy_length in {alignment_path}")
                target = target + (target >= heavy_length)
                target_length += 1
            keep = np.arange(target_length)
            if target_length > max_len:
                left = max_len // 2
                keep = np.concatenate([keep[:left], keep[-(max_len - left):]])
            locations = np.searchsorted(keep, target)
            valid = (locations < len(keep)) & (keep[np.clip(locations, 0, len(keep)-1)] == target)
            out = np.zeros(shape, np.float32)
            mask = np.zeros(max_len, bool)
            out[locations[valid]] = embedding[source[valid]]
            mask[locations[valid]] = True
            return torch.from_numpy(out), torch.from_numpy(mask), bool(mask.any())
        if len(embedding) > max_len:
            left = max_len // 2
            embedding = np.concatenate([embedding[:left], embedding[-(max_len - left):]], axis=0)
        n = min(len(embedding), max_len)
        out = np.zeros(shape, np.float32)
        mask = np.zeros(max_len, bool)
        out[:n] = embedding[:n]
        mask[:n] = True
        return torch.from_numpy(out), torch.from_numpy(mask), n > 0

    def __getstate__(self):
        # Spawned DataLoader workers open their own memory maps rather than pickling file contents.
        return {**self.__dict__, "_mmap_arrays": {}}


class BindingDataset(Dataset):
    """Sequence pairs only; no label-dependent structure or auxiliary manifests."""

    def __init__(self, frame, cfg, training=False):
        if cfg.get('structure_manifest') or cfg.get('structure_usage', 'entity_independent') != 'entity_independent':
            raise ValueError('The public model accepts sequence inputs only')
        self.frame, self.cfg = frame.reset_index(drop=True), cfg
        self.embeddings = EmbeddingStore(cfg['embedding_manifest'], cfg['pretrained_embedding_dim'])
        self.sequence_cdr_store = None
        self.training = training

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        cfg = self.cfg
        heavy, light = row[COLUMNS['heavy']], row[COLUMNS['light']]
        antigen, antigen_mask = encode_segments([row[COLUMNS['antigen']]], cfg['max_antigen_len'])
        antibody, antibody_mask = encode_segments([heavy, light], cfg['max_antibody_len'])
        cdr_values = (self.sequence_cdr_store.get(row['sample_id'], row['antibody_id'], heavy, light)
                      if self.sequence_cdr_store is not None else [row[c] for c in CDR_COLUMNS])
        cdr, cdr_mask, cdr_segment = encode_segments_with_segment_ids(cdr_values, cfg['max_cdr_len'])
        if not cdr_segment.any():
            cdr_mask.zero_()
        ag_emb, ag_mask, ag_present = self.embeddings.get('antigen', row['antigen_id'], cfg['max_antigen_len'])
        ab_emb, ab_mask, ab_present = self.embeddings.get('antibody', row['antibody_id'], cfg['max_antibody_len'])
        if not (antigen_mask.any() and antibody_mask.any()):
            raise ValueError(f'Missing sequence in {row["sample_id"]}')
        kd = pd.to_numeric(row[COLUMNS['kd']], errors='coerce')
        label = int(row[COLUMNS['label']])
        valid = bool(label == 1 and pd.notna(kd) and math.isfinite(kd)
                     and cfg['kd_min_m'] <= kd <= cfg['kd_max_m'])
        sample_weight = pd.to_numeric(row.get('sample_weight', 1.0), errors='coerce')
        sample_weight = float(sample_weight) if pd.notna(sample_weight) and sample_weight > 0 else 1.0
        source = row.get('negative_source', '')
        if pd.isna(source) or not str(source).strip():
            source = 'observed_positive' if label else 'unknown_negative'
        result = {
            'sample_id': row['sample_id'], 'antigen_id': row['antigen_id'], 'antibody_id': row['antibody_id'],
            'negative_source': str(source), 'anchor_positive_pair': str(row.get('anchor_positive_pair', '')),
            'antigen': antigen, 'antigen_mask': antigen_mask, 'ag_seq_present': antigen_mask.any(),
            'antibody': antibody, 'antibody_mask': antibody_mask, 'ab_seq_present': antibody_mask.any(),
            'ag_embedding': ag_emb, 'ag_embedding_mask': ag_mask, 'ag_embedding_present': torch.tensor(ag_present),
            'ab_embedding': ab_emb, 'ab_embedding_mask': ab_mask, 'ab_embedding_present': torch.tensor(ab_present),
            'cdr': cdr, 'cdr_mask': cdr_mask, 'cdr_segment': cdr_segment, 'cdr_present': cdr_segment.any(),
            'label': torch.tensor(float(label)), 'pkd': torch.tensor(-math.log10(kd) if valid else 0.0),
            'affinity_valid': torch.tensor(valid), 'sample_weight': torch.tensor(sample_weight),
        }
        if self.training:
            # Empty compatibility slots; no structure is loaded from disk.
            for side in ('ag', 'ab'):
                result[f'{side}_node'] = torch.zeros(cfg['max_structure_nodes'], len(AA))
                result[f'{side}_coords'] = torch.zeros(cfg['max_structure_nodes'], 3)
        return result
