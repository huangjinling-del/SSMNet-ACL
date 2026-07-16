# SSMNet reproducibility code

This repository provides a PyTorch implementation of **SSMNet**, a sagittal knee-MRI classifier that combines:

- **SSDC**: learned informative-slice scoring, top-`r` selection, global sequence context, and dynamic depthwise convolution along the ordered slice dimension;
- **MSFAA**: four-level AlexNet feature fusion with horizontal and vertical directional attention;
- examination-level feature pooling and weighted binary cross-entropy training.

The architecture and default configuration follow the corresponding manuscript: 32 sagittal slices, 224 × 224 resolution, `r=8`, dynamic kernel size `k=3`, Adam optimization, and five-fold kneeMRI evaluation.

## Important scope statement

This is a reproducibility implementation of the method described in the manuscript. It does **not** contain either dataset, trained checkpoints, patient information, or unpublished follow-up methods. Exact numerical reproduction additionally depends on using the same dataset release, labels, partitions, software environment, and hardware behavior. Before archiving the code, compare every configuration value with the experiment logs used to produce the manuscript tables.

## Repository structure

```text
ssmnet/                 model, data loading, preprocessing, metrics, engine
configs/mrnet.yaml      MRNet training configuration
configs/kneemri.yaml    kneeMRI five-fold configuration
train.py                MRNet-style training and optional test evaluation
evaluate.py             checkpoint evaluation
cross_validate.py       stratified five-fold kneeMRI training
profile_model.py        parameters, latency, memory, optional FLOPs
scripts/smoke_test.py   forward-pass verification
scripts/create_manifest.py generic manifest helper
tests/test_model.py     minimal unit test
```

## Installation

Recommended environment:

```bash
conda env create -f environment.yml
conda activate ssmnet
```

or:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Run the smoke test:

```bash
python scripts/smoke_test.py
```

## Data are not redistributed

The datasets must be obtained from their official sources and used under their respective terms. Do not upload dataset files, patient data, or derived patient-identifiable files to GitHub or Zenodo.

### MRNet layout

The loader expects the standard `.npy` organization, for example:

```text
MRNet-v1.0/
├── train/
│   └── sagittal/
│       ├── 0000.npy
│       └── ...
├── valid/
│   └── sagittal/
├── train-acl.csv
└── valid-acl.csv
```

Edit `configs/mrnet.yaml`, then run:

```bash
python train.py --config configs/mrnet.yaml --output outputs/mrnet
```

The publicly distributed MRNet package may not include labels for an official hidden test set. Only configure `splits.test` when a legitimate labelled evaluation partition is available. The code never fabricates test labels.

### KneeMRI layout

The official KneeMRI release contains `metadata.csv` and `.pck` volumes. The loader reads `volumeFilename` and `aclDiagnosis`; diagnosis `0` is mapped to intact, while `1` and `2` are combined as injured.

```text
KneeMRI/
├── metadata.csv
└── volumetric_data/
    ├── *.pck
    └── ...
```

Edit `configs/kneemri.yaml`, then run:

```bash
python cross_validate.py \
  --config configs/kneemri.yaml \
  --output outputs/kneemri_cv
```

The script saves the exact train/validation/test indices for every fold, the best checkpoint, fold metrics, and out-of-fold predictions.

## Model profiling

```bash
python profile_model.py --config configs/mrnet.yaml --device cuda
```

This reports parameter count, mean examination-level inference time, peak GPU memory, and FLOPs when `fvcore` supports all operations.

## Reproducibility checks before release

- Verify that `top_r`, `kernel_size`, input view, slice count, preprocessing, class weights, epochs, and seeds match the final manuscript.
- Re-run the principal experiments from a clean environment.
- Retain generated fold partition JSON files when they correspond to the reported results.
- Do not claim that this newly prepared repository reproduces previously reported numerical results until the rerun has been completed successfully.

## Archiving and DOI

See `ZENODO_RELEASE_GUIDE.md`. Zenodo can archive a GitHub release and assign a persistent DOI. Future improvements can be published as new versions while the article cites the immutable `v1.0.0` release.

## License

MIT. Dataset licenses remain separate and are not superseded by this software license.
