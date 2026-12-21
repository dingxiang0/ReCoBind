#!/usr/bin/env python3
"""Prepare labeled sequence pairs and train the public ReCoBind model."""

import argparse
import io
import math
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pandas as pd
import torch
import yaml

from recobind.data_core import AA_TO_ID, CDR_COLUMNS, COLUMNS, ENTITY_ID_COLUMNS, load_and_validate_table, load_splits
from sequence_features import infer_cdrs, write_esm2_manifest

ROOT = Path(__file__).resolve().parent
AG, H, L, LABEL = (COLUMNS[k] for k in ('antigen', 'heavy', 'light', 'label'))


def prepare(args):
    raw = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    if raw.empty or not {AG, H, LABEL} <= set(raw):
        raise ValueError(f'A nonempty table with {AG}, {H} and {LABEL} is required')
    labels = pd.to_numeric(raw[LABEL], errors='raise')
    if not labels.isin([0, 1]).all() or labels.nunique() != 2:
        raise ValueError('Training labels must be 0/1 and include both classes')
    raw[LABEL] = labels.astype(int)
    for col in (AG, H, L, *CDR_COLUMNS):
        if col in raw and any(set(''.join(value.upper().split())) - AA_TO_ID.keys() for value in raw[col]):
            raise ValueError(f'Invalid amino acid in {col}; use one-letter amino acids or X')
    raw = raw.drop(columns=list(ENTITY_ID_COLUMNS.values()), errors='ignore')
    frame = load_and_validate_table(io.StringIO(raw.to_csv(index=False)))
    if frame[AG].eq('').any() or frame[H].eq('').any():
        raise ValueError('All training pairs need both antigen and heavy-chain sequence')
    if frame.duplicated(['antigen_id', 'antibody_id']).any():
        raise ValueError('Deduplicate sequence pairs and resolve conflicting labels before preparation')
    missing = frame[CDR_COLUMNS[:3]].eq('').any(axis=1) | (
        frame[L].ne('') & frame[CDR_COLUMNS[3:]].eq('').any(axis=1))
    if missing.any():
        cdrs, _ = infer_cdrs(frame.loc[missing], args.numbering_threads, 'error')
        for idx, row in frame.loc[missing].iterrows():
            for c, value in zip(CDR_COLUMNS, cdrs[row[H], row[L]]):
                if not row[c]:
                    frame.at[idx, c] = value
    args.out.mkdir(parents=True, exist_ok=False)
    frame.to_csv(args.out / 'bindings.csv', index=False)
    manifest = write_esm2_manifest(frame, args.out / 'esm2', args.esm2_weights, torch.device(args.device))
    print(f'Prepared {len(frame)} labeled pairs; feature manifest: {manifest}')


def train(args):
    prepared, out = args.prepared.resolve(), args.out.resolve()
    fixed = args.fixed_splits.resolve() if args.fixed_splits else None
    group = {'antigen': AG, 'antibody': 'antibody_id', 'both': None, 'none': None}[args.split_group]
    if args.split_group == 'both' and not fixed:
        raise ValueError('Both-unseen training requires fixed entity-disjoint splits')
    table, features = prepared / 'bindings.csv', prepared / 'esm2' / 'manifest.csv'
    frame = load_and_validate_table(table)
    feature_table = pd.read_csv(features)
    ids = set(zip(feature_table.entity_type, feature_table.entity_id))
    required = {(side, ident) for side in ('antigen', 'antibody') for ident in frame[f'{side}_id']}
    if required - ids or not feature_table.dim.eq(640).all():
        raise ValueError('Missing entities or invalid dimensions in ESM-2 feature manifest')
    for feature_path in set(feature_table.path):
        if not (features.parent / feature_path).is_file():
            raise FileNotFoundError(features.parent / feature_path)
    if fixed:
        if args.split_group == 'both':
            load_splits(frame, fixed, AG)
            load_splits(frame, fixed, 'antibody_id')
        for split, idx in load_splits(frame, fixed, group).items():
            if frame.iloc[idx][LABEL].nunique() != 2:
                raise ValueError(f'Fixed {split} split must include both label classes')
    if args.matched_pairs and not {'anchor_positive_pair', 'negative_source'} <= set(frame):
        raise ValueError('Matched-pair training needs anchor_positive_pair and negative_source columns')
    if min(args.epochs) < 1 or args.workers < 0:
        raise ValueError('Epochs must be positive; workers must be nonnegative')
    if not math.isfinite(args.affinity_weight) or args.affinity_weight < 0:
        raise ValueError('Affinity weight must be finite and nonnegative')
    scratch = ROOT / '.run_tmp'
    if args.workers and len(os.fsencode(scratch)) > 75:
        raise ValueError('Repository path too long for worker sockets; use --workers 0 or relocate it')
    scratch.mkdir(exist_ok=True)
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(scratch),
               MPLCONFIGDIR=str(scratch / 'mpl'))
    public = yaml.safe_load((ROOT / 'recobind.yaml').read_text())
    stages = ('backbone', 'compatibility', 'joint')
    for index, (stage, epochs, lr) in enumerate(zip(stages, args.epochs, (2e-4, 1e-4, 1e-5))):
        stage_dir = out / stage
        data = dict(public['data'], csv=str(table), embedding_manifest=str(features), output_dir=str(stage_dir),
                    split_dir=str(stage_dir / 'splits'), split_group=group, train_fraction=0.8, val_fraction=0.1,
                    kd_min_m=1e-15, kd_max_m=1.0)
        if fixed or index:
            data['fixed_split_dir'] = str(fixed or out / 'backbone' / 'splits')
        cfg = dict(training_seed=args.seed, split_seed=args.seed, data=data, model=deepcopy(public['model']))
        opt = dict(epochs=epochs, batch_size=4, learning_rate=lr, weight_decay=1e-4,
                   device=args.device, num_workers=args.workers, affinity_weight=args.affinity_weight,
                   evaluate_test_after_training=index == 2 and args.evaluate_test)
        if index == 0:
            for name in ('factorized_compatibility', 'factorized_prediction_mode'):
                del cfg['model'][name]
        if index == 1:
            opt.update(residual_base_checkpoint=str(out / 'backbone' / 'best.pt'),
                       freeze_base_for_residual=True, residual_learning_rate=lr)
        if index == 2:
            opt.update(init_checkpoint=str(out / 'compatibility' / 'best.pt'), joint_learning_rate=lr)
        if index and args.matched_pairs:
            opt.update(matched_pair_batches=True, matched_pair_allow_partial_anchors=True,
                       factorized_interaction_weight=0.2, factorized_counterfactual_weight=0.1,
                       factorized_counterfactual_margin=0.2)
        cfg['training'] = opt
        config = out / f'{stage}.yaml'
        config.write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f'Training stage {index + 1}/{len(stages)}: {stage}', flush=True)
        subprocess.run([sys.executable, '-m', 'recobind.public_train', '--config', str(config)],
                       check=True, cwd=ROOT, env=env)
    # Local checkpoint generated above. Export only the model, not the
    # optimizer, training paths, training settings, or recorded metadata.
    state = torch.load(out / 'joint' / 'best.pt', map_location='cpu', weights_only=True)
    torch.save(dict(model=state['model'], config=public), out / 'recobind.pt')
    print(f'Prediction weights: {out / "recobind.pt"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare', help='Cache ESM-2 features and fill missing CDRs')
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--esm2-weights', type=Path, required=True)
    p.add_argument('--numbering-threads', type=int, default=1)
    t = sub.add_parser('train', help='Train the backbone, compatibility head, and full model')
    t.add_argument('--prepared', type=Path, required=True)
    t.add_argument('--fixed-splits', type=Path)
    t.add_argument('--split-group', choices=('antigen', 'antibody', 'both', 'none'), default='antigen')
    t.add_argument('--epochs', nargs=3, type=int, default=(20, 10, 10), metavar=('BASE', 'HEAD', 'JOINT'))
    t.add_argument('--workers', type=int, default=0)
    t.add_argument('--seed', type=int, default=42)
    t.add_argument('--affinity-weight', type=float, default=0.5)
    t.add_argument('--matched-pairs', action='store_true')
    t.add_argument('--evaluate-test', action='store_true')
    for p in (p, t):
        p.add_argument('--out', type=Path, required=True)
        p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    {'prepare': prepare, 'train': train}[args.command](args)


if __name__ == '__main__':
    main()
