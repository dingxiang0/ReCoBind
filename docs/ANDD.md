# Train ReCoBind with the ANDD training bundle

Use the separate ANDD archive identified in the GitHub repository's `ASSETS.md`. This
training bundle is a local release candidate until the download record and
redistribution terms are confirmed. Neither the source workbook nor ESM-2
feature caches are included. See the repository README for dependencies and
where to obtain the two ESM-2 weight files.

## Select a protocol

| Protocol | Input CSV | `--fixed-splits` subdirectory | `--split-group` |
|---|---|---|---|
| Unseen antigen | `andd_pairs.csv.gz` | `splits/antigen_unseen` | `antigen` |
| Unseen antibody | `andd_pairs.csv.gz` | `splits/antibody_unseen` | `antibody` |
| Both unseen | `andd_pairs_both_unseen.csv.gz` | `splits/both_unseen` | `both` |

The gzip CSV is read directly. Keep row order unchanged: each protocol's
split files use `row_N` IDs in its corresponding CSV. The both-unseen table
already excludes cross-partition pairs and has the corresponding local IDs.
`both_unseen_id_map.csv` maps them to the full table. Sequence and CDR cells
are normalized as in the archived model loader. CDR annotations, labels,
affinity measurements and anchor metadata are retained. Generated negatives
are candidate nonbinders used for training, not experimentally verified
negative results.

## Commands

From the GitHub repository root, extract the download once, then prepare
the unseen-antigen data and start training. Change the ESM-2 path as needed.

```bash
mkdir -p downloads
unzip /path/to/ReCoBind_ANDD_training_v1.zip -d downloads
DATA=downloads/ReCoBind_ANDD_training_v1
ESM=weights/esm2_t30_150M_UR50D.pt

python train_recobind.py prepare --input "$DATA/andd_pairs.csv.gz" \
  --esm2-weights "$ESM" --device cuda --out outputs/andd_prepared

python train_recobind.py train --prepared outputs/andd_prepared \
  --fixed-splits "$DATA/splits/antigen_unseen" --split-group antigen \
  --matched-pairs --device cuda --out outputs/andd_antigen_unseen
```

The unseen-antibody protocol can reuse `outputs/andd_prepared`; change the
split path and group according to the table and choose a new `--out`.
For both unseen, prepare the smaller CSV in a separate output directory.
`prepare` computes and caches ESM-2 embeddings once. For these tables the
required CDRs are already supplied. `train` exports prediction weights to
`recobind.pt` in the selected output directory. `--evaluate-test` optionally
scores the fixed test set after training. The public training defaults are
not guaranteed to reproduce every paper metric or external-baseline cohort.
