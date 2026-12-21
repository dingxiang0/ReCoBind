"""Train the public sequence backbone and factorized compatibility model."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .anchor_sampler import AnchoredPairBatchSampler
from .data_core import BindingDataset, COLUMNS, create_group_splits, load_and_validate_table, load_splits, save_splits
from .metrics import compute_metrics
from .published_model import MultimodalBindingModel
from .utils import load_config, resolve_device, seed_everything

HEADS = ('factorized_ab_head', 'factorized_ag_head', 'factorized_pair_encoder', 'factorized_pair_head')
NEGATIVES = ('antigen_controlled', 'antibody_controlled', 'random_shuffle')


def to_device(batch, device):
    return {name: value.to(device) if torch.is_tensor(value) else value for name, value in batch.items()}


def binding_losses(output, batch, pos_weight, cfg):
    labels, weights = batch['label'], batch['sample_weight']
    per_sample = F.binary_cross_entropy_with_logits(output['bind_logit'], labels, pos_weight=pos_weight, reduction='none')
    bind = (per_sample * weights).sum() / weights.sum().clamp_min(1.0)
    valid = batch['affinity_valid'].bool()
    zero = bind * 0.0
    affinity = F.smooth_l1_loss(output['pkd'][valid], batch['pkd'][valid]) if valid.any() else zero
    pair, counterfactual = zero, zero
    w_pair = cfg.get('factorized_interaction_weight', 0.0)
    w_cf = cfg.get('factorized_counterfactual_weight', 0.0)
    if w_pair or w_cf:
        scores = output['factorized_pair_logit']
        if w_pair:
            pair = F.binary_cross_entropy_with_logits(scores, labels, pos_weight=pos_weight)
        if w_cf:
            groups = defaultdict(list)
            for idx, (anchor, label, source) in enumerate(zip(batch['anchor_positive_pair'],
                                                                labels.detach().cpu().tolist(), batch['negative_source'])):
                if anchor:
                    groups[anchor].append((idx, label, source))
            margins = []
            for group in groups.values():
                positives = [idx for idx, label, _ in group if label > 0.5]
                if not positives:
                    continue
                positive = scores[positives].mean()
                for source in NEGATIVES:
                    negatives = [idx for idx, label, tag in group if label < 0.5 and tag == source]
                    if negatives:
                        margins.append(F.relu(cfg['factorized_counterfactual_margin'] - positive + scores[negatives].mean()))
            if margins:
                counterfactual = torch.stack(margins).mean()
    total = bind + cfg['affinity_weight'] * affinity + w_pair * pair + w_cf * counterfactual
    return total, (bind, affinity, pair, counterfactual)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    rows = []
    for batch in loader:
        batch = to_device(batch, device)
        result = model(batch)
        rows.extend(zip(batch['sample_id'], batch['label'].cpu().tolist(),
                        result['bind_logit'].sigmoid().cpu().tolist(), batch['pkd'].cpu().tolist(),
                        result['pkd'].cpu().tolist(), batch['affinity_valid'].cpu().tolist()))
    frame = pd.DataFrame(rows, columns=('sample_id', 'label', 'bind_probability', 'pkd_true', 'pkd_pred', 'affinity_valid'))
    metrics = compute_metrics(*(frame[name].tolist() for name in frame.columns[1:]))
    return frame, metrics


def train(config):
    cfg = load_config(config)
    data, opt = cfg['data'], cfg['training']
    seed = cfg['training_seed']
    seed_everything(seed)
    output = Path(data['output_dir'])
    output.mkdir(parents=True, exist_ok=False)
    device = resolve_device(opt['device'])
    frame = load_and_validate_table(data['csv'])
    fixed = data.get('fixed_split_dir')
    if fixed:
        splits = load_splits(frame, fixed, data['split_group'])
    else:
        if data['split_group'] is None:
            raise ValueError('Use antigen/antibody grouping or supply fixed splits')
        splits = create_group_splits(frame, data['split_group'], data['train_fraction'],
                                     data['val_fraction'], cfg['split_seed'])
    for name, indices in splits.items():
        if frame.iloc[indices][COLUMNS['label']].nunique() != 2:
            raise ValueError(f'{name} must contain both label classes')
    save_splits(frame, splits, data['split_dir'])
    loaders = {}
    for name, indices in splits.items():
        ds = BindingDataset(frame.iloc[indices], data, training=name == 'train')
        kwargs = {'num_workers': opt['num_workers'], 'pin_memory': device.type == 'cuda',
                  'persistent_workers': opt['num_workers'] > 0}
        if name == 'train' and opt.get('matched_pair_batches'):
            sampler = AnchoredPairBatchSampler(ds.frame, opt['batch_size'], seed,
                                               allow_partial_anchors=opt.get('matched_pair_allow_partial_anchors', False))
            loaders[name] = DataLoader(ds, batch_sampler=sampler, **kwargs)
        else:
            loaders[name] = DataLoader(ds, batch_size=opt['batch_size'], shuffle=name == 'train', **kwargs)
    model = MultimodalBindingModel(cfg['model']).to(device)
    residual_base, initial = opt.get('residual_base_checkpoint'), opt.get('init_checkpoint')
    heads = [getattr(model, name) for name in HEADS if hasattr(model, name)]
    if residual_base:
        base = torch.load(residual_base, map_location='cpu', weights_only=True)['model']
        expected = {key for key in model.state_dict() if not key.startswith(tuple(f'{name}.' for name in HEADS))}
        if set(base) != expected:
            raise ValueError('Backbone checkpoint does not match the public architecture')
        model.load_state_dict({**model.state_dict(), **base}, strict=True)
    elif initial:
        model.load_state_dict(torch.load(initial, map_location='cpu', weights_only=True)['model'], strict=True)
    frozen = bool(residual_base and opt.get('freeze_base_for_residual', True))
    if frozen:
        model.requires_grad_(False)
        for head in heads:
            head.requires_grad_(True)
    residual_ids = {id(p) for head in heads for p in head.parameters()}
    groups = [{'params': [p for p in model.parameters() if id(p) not in residual_ids],
               'lr': opt.get('joint_learning_rate', opt['learning_rate'])}]
    if heads:
        groups.append({'params': [p for p in model.parameters() if id(p) in residual_ids],
                       'lr': opt.get('residual_learning_rate', opt['learning_rate'])})
    optimizer = torch.optim.AdamW(groups, lr=opt['learning_rate'], weight_decay=opt['weight_decay'])
    train_y = frame.iloc[splits['train']][COLUMNS['label']]
    pos_weight = torch.tensor(float(train_y.eq(0).sum() / train_y.eq(1).sum()), device=device)
    best_ap, best_epoch, history = -float('inf'), None, []
    for epoch in range(1, opt['epochs'] + 1):
        model.train(not frozen)
        if frozen:
            for head in heads:
                head.train()
        loss_total = 0.0
        for batch in tqdm(loaders['train'], desc=f'epoch {epoch}'):
            batch = to_device(batch, device)
            loss, _ = binding_losses(model(batch), batch, pos_weight, opt)
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f'Nonfinite training loss at epoch {epoch}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_total += float(loss.detach())
        predictions, metrics = evaluate(model, loaders['val'], device)
        history.append(dict(epoch=epoch, train_loss=loss_total / len(loaders['train']), **metrics))
        pd.DataFrame(history).to_csv(output / 'epoch_metrics.csv', index=False)
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), config=cfg, epoch=epoch)
        torch.save(state, output / 'last.pt')
        if metrics['auprc'] > best_ap:
            best_ap, best_epoch = metrics['auprc'], epoch
            torch.save(state, output / 'best.pt')
            predictions.to_csv(output / 'validation_predictions.csv', index=False)
        print(f'Epoch {epoch}: validation AP={metrics["auprc"]:.6f}', flush=True)
    summary = {'best_epoch': best_epoch, 'best_validation_ap': best_ap}
    if opt.get('evaluate_test_after_training'):
        model.load_state_dict(torch.load(output / 'best.pt', map_location=device, weights_only=True)['model'])
        predictions, summary['test'] = evaluate(model, loaders['test'], device)
        predictions.to_csv(output / 'test_predictions.csv', index=False)
    (output / 'run_summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    train(parser.parse_args().config)
