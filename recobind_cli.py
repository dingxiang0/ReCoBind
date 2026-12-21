#!/usr/bin/env python3
"""Batch binding scores and fixed-partner ranking with the ANDD ReCoBind model."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from recobind.data_core import BindingDataset, COLUMNS
from recobind.published_model import MultimodalBindingModel
from sequence_features import (
    InMemoryCDRStore, infer_cdrs, read_input, write_esm2_manifest,
)

ROOT = Path(__file__).resolve().parent
AG, H, L = (COLUMNS[k] for k in ('antigen', 'heavy', 'light'))
MODES = ('predict', 'screen-antibodies', 'screen-antigens')


def probability_threshold(value):
    threshold = float(value)
    if not 0.0 <= threshold <= 1.0:
        raise argparse.ArgumentTypeError('threshold must be between 0 and 1 (inclusive)')
    return threshold


def to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def read_csv(path, required, optional=()):
    header = pd.read_csv(path, nrows=0).columns
    missing = set(required) - set(header)
    if missing:
        raise ValueError(f'{path}: missing columns: {", ".join(sorted(missing))}')
    frame = pd.read_csv(path, usecols=lambda col: col in {*required, *optional},
                        dtype=str, keep_default_na=False)
    if frame.empty:
        raise ValueError(f'{path}: no input records')
    return frame


def build_pairs(mode, input_path, fixed_path):
    if mode == 'screen-antibodies':
        query_cols, candidate_cols = (AG,), (H,)
        optional_query, optional_candidate = (), (L,)
    elif mode == 'screen-antigens':
        query_cols, candidate_cols = (H,), (AG,)
        optional_query, optional_candidate = (L,), ()
    else:
        raise ValueError(f'Not a screening mode: {mode}')
    fixed = read_csv(fixed_path, query_cols, optional_query)
    if len(fixed) != 1:
        raise ValueError(f'{fixed_path}: expected exactly one fixed partner')
    pairs = read_csv(input_path, candidate_cols, (*optional_candidate, 'input_id'))
    for col in fixed:
        pairs[col] = fixed[col].iat[0]
    return pairs


def validate_config(cfg):
    model, data = cfg['model'], cfg['data']
    if (model.get('sequence_encoder_type') != 'pretrained_residue'
            or model.get('pretrained_dim') != 640
            or model.get('cdr_encoder_type') != 'antigen_cross'
            or not model.get('factorized_compatibility')
            or model.get('factorized_prediction_mode') != 'residual'
            or not model.get('cdr_path_enabled', True)):
        raise ValueError('Expected a complete sequence-based residual-compatibility ReCoBind configuration')
    if any(data.get(k) for k in ('structure_manifest', 'prism_origin_dir', 'sequence_derived_cdr_dir')):
        raise ValueError('Expected the main ANDD configuration without external structure or auxiliary manifests')


@torch.inference_mode()
def score(args, frame, cdrs, temp):
    cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    validate_config(cfg)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    embedded = state.get('config')
    if embedded is not None:
        if embedded['model'] != cfg['model'] or any(
            embedded['data'].get(k) != cfg['data'].get(k)
            for k in ('max_antigen_len', 'max_antibody_len', 'max_cdr_len')
        ):
            raise ValueError('Checkpoint and configuration disagree on architecture or input limits')
    model = MultimodalBindingModel(cfg['model'])
    model.load_state_dict(state['model'], strict=True)
    del state
    device = torch.device(args.device)
    manifest = write_esm2_manifest(frame, temp, args.esm2_weights, device)
    data = dict(cfg['data'], embedding_manifest=str(manifest), structure_manifest=None)
    ds = BindingDataset(frame, data, training=False)
    ds.sequence_cdr_store = InMemoryCDRStore(cdrs)
    model.eval().to(device)
    logits = []
    for batch in DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0):
        output = model(to_device(batch, device))
        logits.extend(output['bind_logit'].detach().float().cpu().reshape(-1).tolist())
    if len(logits) != len(frame) or not np.isfinite(logits).all():
        raise ValueError('Expected one finite binding logit per input row')
    return logits


def run(args):
    if min(args.batch_size, args.threads) < 1:
        raise ValueError('Batch size and threads must be positive')
    protected = [args.input, args.config, args.checkpoint, args.esm2_weights]
    if args.fixed is not None:
        protected.append(args.fixed)
    if args.output.resolve() in {path.resolve() for path in protected}:
        raise ValueError('Output must not replace an input, configuration or checkpoint')
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f'Refusing to overwrite {args.output}')
    for path in (args.config, args.checkpoint, args.esm2_weights):
        if not path.is_file():
            raise FileNotFoundError(path)
    torch.set_num_threads(args.threads)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='recobind_', dir=args.work_dir.resolve()) as folder:
        temp = Path(folder)
        input_path = args.input
        if args.mode != 'predict':
            input_path = temp / 'pairs.csv'
            build_pairs(args.mode, args.input, args.fixed).to_csv(input_path, index=False)
        raw, frame = read_input(input_path)
        if len(raw) != len(frame):
            raise ValueError('Input normalization changed the number of pairs')
        previous = tempfile.tempdir
        try:
            # Also keep numbering intermediates out of the system temp directory.
            tempfile.tempdir = str(temp)
            cdrs, statuses = infer_cdrs(frame, args.threads, args.on_numbering_failure)
            logits = score(args, frame, cdrs, temp)
        finally:
            tempfile.tempdir = previous
    result = pd.DataFrame(dict(input_id=raw.input_id, antigen_id=frame.antigen_id,
                               antibody_id=frame.antibody_id, binding_logit=logits,
                               bind_probability=torch.tensor(logits, dtype=torch.float64).sigmoid().numpy()))
    result['predicted_label'] = (result['bind_probability'] >= args.threshold).astype(int)
    result = pd.concat([result, pd.DataFrame(statuses)], axis=1)
    if args.mode != 'predict':
        result = result.sort_values(['binding_logit', 'input_id'], ascending=[False, True], ignore_index=True)
        result.insert(0, 'rank', range(1, len(result) + 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, mode='w' if args.overwrite else 'x')
    print(json.dumps(dict(mode=args.mode, rows=len(result), checkpoint=str(args.checkpoint),
                          output=str(args.output), threshold=args.threshold,
                          numbering=result.numbering_status.value_counts().to_dict())))
    return result


def parse_args(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='mode', required=True)
    for mode in MODES:
        p = sub.add_parser(mode)
        p.add_argument('--input', required=True, type=Path, help='CSV of pairs or of candidates')
        p.add_argument('--output', required=True, type=Path)
        if mode != 'predict':
            p.add_argument('--fixed', type=Path, required=True, help='One-row CSV for the fixed partner')
        else:
            p.set_defaults(fixed=None)
        p.add_argument('--config', type=Path, default=ROOT / 'recobind.yaml')
        p.add_argument('--checkpoint', type=Path, required=True)
        p.add_argument('--esm2-weights', type=Path, required=True)
        p.add_argument('--work-dir', type=Path, default=ROOT / '.run_tmp')
        p.add_argument('--device', default='cpu')
        p.add_argument('--batch-size', type=int, default=8)
        p.add_argument('--threshold', type=probability_threshold, default=0.5,
                       help='Probability cutoff for predicted_label (default: 0.5); does not affect ranking')
        p.add_argument('--threads', type=int, default=2)
        p.add_argument('--on-numbering-failure', choices=('error', 'sequence-only'), default='error')
        p.add_argument('--overwrite', action='store_true')
    return cli.parse_args(argv)


if __name__ == '__main__':
    run(parse_args())
