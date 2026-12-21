# ReCoBind

ReCoBind is a sequence-based model for antibody–antigen binding prediction.
It combines full-chain sequence context with chain-aware CDR–antigen
interactions and a factorized compatibility head. Use it to score a batch
of pairs or to rank candidates with either partner held fixed.

This release contains the sequence model and its public training workflow,
not the development experiments. Structure inputs are not supported; the
legacy structure slots remain masked and their parameter names are retained
only for compatibility with the published checkpoint.

## Install

Use Python 3.11. Install [ANARCI](https://github.com/oxpig/ANARCI) and HMMER
in the same environment; `hmmscan` must be on `PATH`. For example:

```bash
conda create -n recobind -c conda-forge -c bioconda python=3.11 anarci hmmer pip
conda activate recobind
python -m pip install -r requirements.txt
```

For GPU use, install the PyTorch build suitable for your CUDA version.
The commands work on CPU by default; add `--device cuda` to use a GPU.
Provide local `esm2_t30_150M_UR50D.pt` and its companion
`esm2_t30_150M_UR50D-contact-regression.pt` in the same directory. See the
upstream [ESM project](https://github.com/facebookresearch/esm) for the
original weights. See [ASSETS.md](ASSETS.md) for ReCoBind checkpoint and
dataset availability. The software does not download weights automatically.

## Predict from sequences

`predict` accepts an `Ag_Seq` column and an `Ab/Nano H_Chain AA` column.
`Ab/Nano L_Chain AA` and a unique `input_id` are optional. Use variable
domains for the antibody chains. CDR numbering and ESM-2 feature extraction
are performed automatically. The predictor does not read user-supplied CDR
columns; annotated CDRs are accepted in training only. No label, structure,
or affinity is needed. [`examples/predict_pairs.csv`](examples/predict_pairs.csv)
shows a heavy-only input (blank light-chain field) and a paired heavy/light
input. The examples are for demonstrating the input format, not measured pairs.

```bash
ESM=weights/esm2_t30_150M_UR50D.pt
MODEL=weights/recobind.pt

python recobind_cli.py predict --input examples/predict_pairs.csv \
  --checkpoint "$MODEL" --esm2-weights "$ESM" --output outputs/pairs.csv

python recobind_cli.py screen-antibodies --fixed examples/fixed_antigen.csv \
  --input examples/antibodies.csv --checkpoint "$MODEL" \
  --esm2-weights "$ESM" --output outputs/ranked_antibodies.csv

python recobind_cli.py screen-antigens --fixed examples/fixed_antibody.csv \
  --input examples/antigens.csv --checkpoint "$MODEL" \
  --esm2-weights "$ESM" --output outputs/ranked_antigens.csv
```

A screening query CSV must contain exactly one row. Results are ranked by
the final binding logit (higher is more favorable), with ties broken by
`input_id`. `predict` keeps the input row order. The output is a model score,
not a measured binding rate or affinity. All three commands include a
`predicted_label` column: `1` when `bind_probability` is greater than or equal
to the threshold and `0` otherwise. The default is `0.5`; pass
`--threshold 0.7` (or another value in `[0, 1]`) to override it. This does
not affect screening ranks. The default is a software convention, not a
calibrated biological cutoff. Use only trusted weight files.

## Train

For the downloadable paper training data, see [ANDD quickstart](docs/ANDD.md).

Training uses a pair CSV with the same sequence columns plus binary `Label`.
`Affinity_Kd(M)` is optional. If available, supply the six CDR columns in
the model's schema (`Ab/Nano_CDR H1` through `Ab/Nano_CDR H3` and
`Ab/Nano_CDR L1` through `Ab/Nano_CDR L3`); otherwise missing CDRs are
numbered during preparation. Retain row order if using fixed split files.

The files under `examples/` are for prediction only. To train, supply your
own labeled CSV and, optionally, fixed split files from the same data version.

```bash
python train_recobind.py prepare --input /path/to/labeled_pairs.csv \
  --esm2-weights "$ESM" --out outputs/prepared

python train_recobind.py train --prepared outputs/prepared \
  --out outputs/trained_model
```

Use `outputs/trained_model/recobind.pt` as `--checkpoint` in the prediction commands.

For real training, substitute the labeled dataset and a new output
directory, and choose a training budget with `--epochs BASE HEAD JOINT`.
Training initializes the sequence backbone, learns the compatibility head,
then jointly fine-tunes. To train on ordinary labeled pairs omit
`--matched-pairs`. To enable anchored training, provide the optional
`anchor_positive_pair` and `negative_source` columns. Recognized sources are
`observed_positive`, `antigen_controlled`, `antibody_controlled`, and
`random_shuffle`; these must reflect actual within-anchor relationships. The software
does not generate or infer negative labels. To supply frozen splits, place
`train.csv`, `val.csv`, and `test.csv` with `sample_id` values corresponding
to input positions (`row_0`, `row_1`, …) under `--fixed-splits`. Without
fixed files, the default groups by antigen sequence; `--split-group
antibody` groups by antibody sequence. For a both-unseen protocol, supply
fixed splits with `--split-group both` to check that neither partner is shared.
Checkpoint selection uses validation AP; test is optional (`--evaluate-test`).
Training refuses to overwrite existing output directories.

The default budgets are runnable examples, not a reconstruction of
every manuscript protocol. For a manuscript benchmark use the corresponding
released data version and frozen splits. Inference CDR numbering can differ
from dataset-supplied CDR annotations.

## Availability and citation

See [ASSETS.md](ASSETS.md) for separate asset records and permissions.
The source code uses the MIT license (see [LICENSE](LICENSE)). The MIT
license does not cover separately distributed datasets
or model weights. Third-party software and weights retain their own terms.
