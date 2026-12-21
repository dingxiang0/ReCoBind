#!/usr/bin/env python3
"""Sequence preprocessing and feature extraction for ReCoBind inference.

Input CSV columns: Ag_Seq, Ab/Nano H_Chain AA, optionally Ab/Nano L_Chain AA
and input_id. Original CDR annotations, labels, affinity and structure are
never read. ANARCI/HMMER derives CDRs; frozen ESM2 150M embeds each sequence.
"""

from __future__ import annotations

import io
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from recobind.data_core import (AA_TO_ID, ANTIBODY_LINKER,
                                      COLUMNS, clean_sequence, load_and_validate_table)

INPUT_COLUMNS = (COLUMNS["antigen"], COLUMNS["heavy"], COLUMNS["light"])
CDR = {'H': (range(26, 33), range(52, 57), range(95, 103)),
       'L': (range(24, 35), range(50, 57), range(89, 98))}
SPECIES = ['human', 'mouse', 'rat', 'rabbit', 'rhesus', 'pig', 'alpaca']


def truncate_middle(sequence: str, max_len: int) -> str:
    if max_len <= 0 or len(sequence) <= max_len:
        return sequence
    left = max_len // 2
    return sequence[:left] + sequence[-(max_len - left):]


def chain_regions(sequence, numbered, detail, expected):
    if numbered is None or detail is None or len(numbered) != 1 or len(detail) != 1:
        raise ValueError('missing_or_multiple_domains')
    residues, start, end = numbered[0]
    if detail[0]['chain_type'] not in ({'H'} if expected == 'H' else {'L', 'K'}):
        raise ValueError('chain_type_mismatch')
    if not 0 <= start <= end < len(sequence):
        raise ValueError('domain_bounds_invalid')
    if ''.join(aa for _, aa in residues if aa != '-') != sequence[start:end + 1]:
        raise ValueError('numbering_sequence_mismatch')
    bitscore = float(detail[0]['bitscore'])
    if not np.isfinite(bitscore) or bitscore < 80:
        raise ValueError('weak_alignment')
    regions = np.zeros(len(sequence), dtype=np.uint8)
    cursor = start
    for (number, _), aa in residues:
        if aa == '-':
            continue
        for region, positions in enumerate(CDR[expected], start=1):
            if number in positions:
                regions[cursor] = region
                break
        cursor += 1
    if cursor != end + 1 or any(not np.any(regions == i) for i in (1, 2, 3)):
        raise ValueError('incomplete_cdr_numbering')
    return regions


def read_input(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    header = pd.read_csv(path, nrows=0).columns
    if not {COLUMNS["antigen"], COLUMNS["heavy"]}.issubset(header):
        raise ValueError(f"Input requires {COLUMNS['antigen']} and {COLUMNS['heavy']}")
    # usecols ensures external CDR, labels and affinity are never even loaded.
    raw = pd.read_csv(path, usecols=lambda name: name in {*INPUT_COLUMNS, "input_id"},
                      dtype=str, keep_default_na=False)
    if not len(raw):
        raise ValueError("Input CSV is empty")
    for col in INPUT_COLUMNS:
        if col not in raw:
            raw[col] = ""
        raw[col] = raw[col].map(lambda value: "".join(value.upper().split()))
        if any(any(letter not in AA_TO_ID for letter in value) for value in raw[col]):
            raise ValueError(f"Invalid amino acid in {col}; use one-letter amino acids or X")
    if raw[COLUMNS["antigen"]].eq("").any() or raw[COLUMNS["heavy"]].eq("").any():
        raise ValueError("Every row requires nonempty antigen and heavy-chain sequences")
    if "input_id" not in raw:
        raw["input_id"] = [f"input_{i}" for i in range(len(raw))]
    if raw.input_id.eq("").any() or raw.input_id.duplicated().any():
        raise ValueError("input_id must be nonempty and unique")
    if any(raw[col].map(clean_sequence).ne(raw[col]).any() for col in INPUT_COLUMNS):
        raise ValueError("Sequence normalization differs from the training preprocessing")
    # Reuse the exact training normalization without writing an intermediate
    # CSV or admitting any label/CDR fields from the user's input.
    frame = load_and_validate_table(io.StringIO(raw[list(INPUT_COLUMNS)].to_csv(index=False)),
                                    require_targets=False)
    return raw, frame


def cdrs_from_mask(sequence: str, mask: np.ndarray) -> tuple[str, str, str]:
    if len(sequence) != len(mask):
        raise ValueError("Numbering mask and sequence lengths differ")
    result = []
    for region in (1, 2, 3):
        positions = np.flatnonzero(mask == region)
        if not len(positions) or np.any(np.diff(positions) != 1):
            raise ValueError("Missing or noncontiguous Chothia CDR")
        result.append(sequence[int(positions[0]):int(positions[-1]) + 1])
    return tuple(result)


def infer_cdrs(frame: pd.DataFrame, threads: int, failure: str) -> tuple[dict, list[dict]]:
    if threads < 1 or failure not in {"error", "sequence-only"}:
        raise ValueError("threads must be positive and failure mode must be explicit")
    if shutil.which("hmmscan") is None:
        raise FileNotFoundError("ANARCI requires hmmscan on PATH (HMMER)")
    import anarci

    chains = sorted({(kind, sequence) for kind, col in (("H", COLUMNS["heavy"]), ("L", COLUMNS["light"]))
                     for sequence in frame[col].unique() if sequence})
    numbered, details, _ = anarci.anarci(
        [(str(i), sequence) for i, (_, sequence) in enumerate(chains)],
        scheme="chothia", allow={"H", "K", "L"}, allowed_species=SPECIES, ncpu=threads,
    )
    if len(numbered) != len(chains) or len(details) != len(chains):
        raise ValueError("ANARCI returned an unexpected number of chains")
    by_chain = {}
    reasons = {}
    for (kind, sequence), positions, info in zip(chains, numbered, details):
        try:
            by_chain[(kind, sequence)] = cdrs_from_mask(sequence, chain_regions(sequence, positions, info, kind))
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            reasons[(kind, sequence)] = str(exc)
    by_pair = {}
    statuses = []
    for _, row in frame.iterrows():
        heavy, light = row[COLUMNS["heavy"]], row[COLUMNS["light"]]
        h, l = by_chain.get(("H", heavy)), by_chain.get(("L", light)) if light else ("", "", "")
        missing = [kind for kind, ok in (("H", h is not None), ("L", l is not None)) if not ok]
        if missing and failure == "error":
            raise ValueError(f"Unable to number {','.join(missing)} for {row.sample_id}: " +
                             "; ".join(reasons.get((kind, heavy if kind == "H" else light), "unknown")
                                       for kind in missing))
        values = (*(h or ("", "", "")), *(l or ("", "", "")))
        by_pair[(heavy, light)] = values
        statuses.append({"numbering_status": "complete" if not missing else "partial_or_missing",
                         "heavy_numbered": h is not None, "light_numbered": bool(light and l is not None),
                         "missing_numbering": ",".join(missing)})
    return by_pair, statuses


class InMemoryCDRStore:
    def __init__(self, by_pair: dict[tuple[str, str], tuple[str, ...]]):
        self.by_pair = by_pair

    def get(self, sample_id: str, antibody_id: str, heavy: str, light: str) -> list[str]:
        return list(self.by_pair[(heavy, light)])


@torch.inference_mode()
def write_esm2_manifest(frame: pd.DataFrame, destination: Path, weights: Path,
                        device: torch.device) -> Path:
    if not weights.is_file():
        raise FileNotFoundError(f"Local ESM2 150M checkpoint missing: {weights}")
    import esm

    encoder, alphabet = esm.pretrained.load_model_and_alphabet_local(str(weights))
    encoder.eval().to(device)
    converter = alphabet.get_batch_converter()
    rows = []
    entities = []
    for entity_type, id_col, sequence_col in (
        ("antigen", "antigen_id", COLUMNS["antigen"]),
        ("antibody", "antibody_id", COLUMNS["heavy"]),
    ):
        for _, row in frame.drop_duplicates(id_col).iterrows():
            sequence = (row[COLUMNS["heavy"]] + ANTIBODY_LINKER + row[COLUMNS["light"]]
                        if entity_type == "antibody" and row[COLUMNS["light"]]
                        else row[sequence_col])
            entities.append((entity_type, str(row[id_col]), truncate_middle(sequence, 1022)))
    for kind, entity_id, sequence in tqdm(entities, desc="ESM2 150M entities"):
        _, _, tokens = converter([(entity_id, sequence)])
        representation = encoder(tokens.to(device), repr_layers=[30], return_contacts=False)[
            "representations"][30][0, 1:len(sequence) + 1].float().cpu().numpy().astype(np.float16)
        path = destination / kind / (entity_id + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, embedding=representation, entity_id=entity_id,
                            entity_type=kind, model_name="esm2_t30_150M_UR50D")
        rows.append({"entity_type": kind, "entity_id": entity_id, "dim": 640,
                     "embedding_type": "esm2_30_150M", "path": str(path.relative_to(destination))})
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    manifest = destination / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return manifest


