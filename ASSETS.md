# Data and model availability

The [MIT license](LICENSE) applies to the ReCoBind source code, not to the
separately distributed data or checkpoints. The original ANDD deposit
([DOI 10.5281/zenodo.18151718](https://doi.org/10.5281/zenodo.18151718)) is
released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

This repository includes only synthetic CSV examples. Do not add benchmark
datasets, feature caches, checkpoints, or per-sample benchmark predictions
to Git history.

| Asset | Download record | Notes |
|---|---|---|
| ReCoBind reference checkpoint (`recobind.pt`) | [Zenodo DOI: 10.5281/zenodo.25475946](https://doi.org/10.5281/zenodo.25475946)  | Model-only file compatible with `recobind.yaml` |
| ANDD training bundle (`ReCoBind_ANDD_training_v1.zip`) | [Zenodo DOI: 10.5281/zenodo.25474681](https://doi.org/10.5281/zenodo.25474681) | [Training quickstart](docs/ANDD.md); processed tables, fixed split IDs, and checksums |
| AVIDa-hIL6 benchmark (`ReCoBind_AVIDa_hIL6_benchmark_v1.zip`) | [Zenodo DOI: 10.5281/zenodo.25475177](https://doi.org/10.5281/zenodo.25475177) ; [original dataset DOI](https://doi.org/10.5281/zenodo.7935861) | Processed IL-6 variant-holdout data and fixed splits; [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Deposit separately under its noncommercial terms. |
| ESM-2 150M | [Upstream ESM](https://github.com/facebookresearch/esm) | Download the model file and companion contact-regression file from the original distributor |

The reference checkpoint candidate is the ANDD antigen-unseen joint model.
Its proposed release file `recobind.pt` has SHA-256
`ed15ad8c18824f763306b722851665c50fd91fa71ed8724fe075d2918a91e59d`.
The file contains model tensors and the public architecture configuration
only. It is not yet hosted. This is a single checkpoint for direct prediction,
not a bundle of the weights for all paper comparisons.

## Proposed ANDD deposit

If redistribution is permitted, deposit the prepared archive described in
the quickstart. It retains row order, labels, CDRs, affinity fields and
anchor metadata. It uses one normalized full table for unseen antigen and
unseen antibody, plus a matching subset for both unseen. It contains the
training protocol splits, not the restricted common cohort used for the
external-baseline comparison. ESM-2 feature caches are generated locally.
Before deposit, add the upstream source citation and the confirmed terms.

Suggested release: archive the matching GitHub release source on Zenodo, with
the reference checkpoint and training/benchmark bundles as separate downloads.
The AVIDa-hIL6 benchmark bundle does not include the benchmark-specific
trainer; the public training quickstart above applies to ANDD. State which
license applies to each asset. Put the record DOI, asset filename, SHA-256 checksum, and applicable
terms here once confirmed. Data and model files may have different terms;
verify redistribution before sharing, including derived records and
checkpoints. If sharing is not permitted, identify the source and the process
needed to obtain the asset. Neither this document nor example labels confer
redistribution rights.
