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



