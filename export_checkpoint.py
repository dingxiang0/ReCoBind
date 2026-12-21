#!/usr/bin/env python3
"""Export the model tensors and public architecture, without training state."""

import argparse
import hashlib
from pathlib import Path

import torch
import yaml

from recobind.published_model import MultimodalBindingModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Trusted local checkpoint')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    public = yaml.safe_load(Path(__file__).with_name('recobind.yaml').read_text())
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = state.get('config')
    if config is not None and (config['model'] != public['model'] or any(
        config['data'].get(key) != public['data'][key]
        for key in ('max_antigen_len', 'max_antibody_len', 'max_cdr_len')
    )):
        raise ValueError('Checkpoint architecture or input limits differ from recobind.yaml')
    MultimodalBindingModel(public['model']).load_state_dict(state['model'], strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as stream:
        torch.save({'model': state['model'], 'config': public}, stream)
    with args.output.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    print(f'{digest}  {args.output}')


if __name__ == '__main__':
    main()
