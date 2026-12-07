# psma-petct-segmentation

[![CI](https://github.com/om-kota09/psma-petct-segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/om-kota09/psma-petct-segmentation/actions/workflows/ci.yml)

A 3D segmentation pipeline for whole-body PSMA PET/CT, built around one question:
does adding CT to PET help a network find lesions? The repository covers the full
path from raw DICOM to per-lesion metrics: series discovery and pairing,
patient-level splits, resampling onto a shared physical grid, patch-based 3D U-Net
training, sliding-window inference, mapping predictions back to the native PET
grid, and voxel- and lesion-level evaluation.

It has been run end to end on a deliberately small three-patient subset (one
patient each for train, validation and test). That run was a smoke test of the
pipeline, and the models it produced are not good. The question above is still
open; answering it needs a real cohort and a real training budget.

Not for clinical use. This is an educational/research project.

## Data

Developed against [PSMA-PET-CT-Lesions, Version 2](https://www.cancerimagingarchive.net/collection/psma-pet-ct-lesions/)
from The Cancer Imaging Archive (CC BY 4.0): whole-body PSMA PET and CT with
DICOM SEG tumor annotations. No imaging data, patient identifiers or images
derived from the data are stored in this repository. You download the series
yourself and point the tools at a local folder; see [docs/DATA.md](docs/DATA.md).

Data citation: Jeblick K, Schachtner B, Mittermeier A, et al. *A whole-body
PSMA-PET/CT dataset with manually annotated tumor lesions* (Version 2) [dataset].
The Cancer Imaging Archive, 2026. https://doi.org/10.7937/R7EP-3X37

## How the pipeline works

```mermaid
flowchart LR
    A[DICOM CT / PT / SEG] --> B[Inspect and pair series]
    B --> C[Patient-level split]
    C --> D[Resample to 4 mm grid<br/>normalize, validity maps]
    D --> E[Patch sampling]
    E --> F[3D U-Net training<br/>masked Dice + BCE]
    F --> G[Sliding-window inference]
    G --> H[Map back to native PET grid]
    H --> I[Voxel and lesion metrics<br/>volumes, error panels]
    D --> J[PET threshold baseline]
    J --> H
```

**Inspection** (`petct.data`). Walks a DICOM tree with pydicom, groups objects
into CT, PT and SEG series, and pairs them by study and frame of reference. It
checks geometry (orientation, spacing, slice positions), checks that every SEG
frame points at a real PET slice, and flags PET series whose units or timing
metadata are not enough to compute SUV. Patient, study, series and file
identifiers are replaced with HMAC tokens keyed by a random local secret before
anything is written to a report, so the outputs can be inspected without
exposing source IDs.

**Splitting** (`petct.data.splits`). Assigns whole patients to train,
validation and test with a seeded hash ordering, so studies from one patient
never cross partitions.

**Preprocessing** (`petct.imaging.preprocess`). Uses SimpleITK to resample PET,
CT and the mask onto a common 4 mm isotropic grid in physical coordinates
(linear for images, nearest-neighbour for masks). PET is clipped at zero and
divided by its 99th percentile; CT is clipped to [-1000, 1000] HU and scaled to
[0, 1]. Alongside each volume it saves a coverage map and an annotation-validity
map, so voxels outside the scan or on unannotated slices are excluded from the
loss instead of being treated as background.

**Training** (`petct.training`). MONAI 3D U-Net with PET, CT or PET+CT input
channels and a single logit output. Patches are sampled with a fixed mix of
lesion-centred and background crops. The loss is a masked Dice + BCE (or Dice
alone) that ignores invalid voxels. The training engine checkpoints optimizer
and RNG state and refuses to resume if the code, data fingerprint or config
has changed. Optional augmentation applies matched spatial and intensity
transforms to image, mask and validity map together.

**Evaluation** (`petct.evaluation`). Sliding-window inference with Gaussian
blending, then the probability map is resampled back to the native PET grid
and thresholded. Metrics are computed there: Dice, precision and recall per
voxel, plus lesion-level detection using 26-connected components and one-to-one
matching. There is also a fixed PET-threshold baseline, per-component volume
measurement in mL, and an error-analysis step that renders PET/CT slices with
false positives and false negatives highlighted.

## Synthetic demo

`scripts/synthetic_demo.py` runs the whole pipeline without the dataset. It
builds simple torso phantoms (body, lungs, spine, liver, a bright bladder and
4 to 8 spherical lesions), puts PET on a 4 mm grid and CT on a 2 mm grid, and
then uses the same preprocessing, patch sampling, training loop, sliding-window
inference and metrics as the real experiment. Four phantoms train, one
validates and one is held out for testing. The default run (20 epochs, seed 7)
takes about two minutes on a laptop CPU:

```powershell
.venv\Scripts\python.exe scripts/synthetic_demo.py
```

<!-- demo-table:start -->
| Method | Dice | Precision | Recall | Lesions detected | FP components |
|---|---:|---:|---:|---:|---:|
| PET threshold (99th percentile) | 0.332 | 0.341 | 0.323 | 4/4 | 1 |
| U-Net, PET | 0.682 | 0.569 | 0.851 | 4/4 | 1 |
| U-Net, CT | 0.000 | n/a | 0.000 | 0/4 | 0 |
| U-Net, PET+CT | 0.674 | 0.539 | 0.898 | 4/4 | 1 |
<!-- demo-table:end -->

![Synthetic test phantom with reference and predicted outlines](docs/figures/synthetic_demo.png)

The phantoms are easy on purpose, so these numbers only show that the pieces
fit together. Some of the behaviour is still worth noting. The CT-only model
finds nothing, because the lesions are only 25 HU denser than the tissue around
them. The fixed 99th-percentile PET threshold finds every lesion but keeps only
their hottest cores, and it also picks up the bladder, which is bright but not
a lesion. In the figure the bladder is the unlabeled blob beside the outlined
lesion.

## Results on real data (smoke run)

On the real dataset the pipeline has only been run on three patients: one
each for training, validation and testing, with 2 epochs of CPU training on 8
patches per study. The test patient has 6 reference lesion components.

<!-- smoke-table:start -->
| Method | Dice | Recall | Lesions detected | FP components |
|---|---:|---:|---:|---:|
| PET threshold (99th percentile) | 0.00149 | 0.74 | 4/6 | 240 |
| U-Net, PET | 0.00006 | 0.46 | 1/6 | 1091 |
| U-Net, CT | 0.00006 | 0.46 | 1/6 | 1332 |
| U-Net, PET+CT | 0.00005 | 0.85 | 1/6 | 0 |
<!-- smoke-table:end -->

All three networks predict far too much foreground. The PET+CT model's zero
false-positive count is misleading: it predicts one huge connected region that
overlaps every lesion. The simple PET threshold beats all of them. Changing the
loss or adding augmentation on the PET+CT model made no meaningful difference:

<!-- ablation-table:start -->
| PET+CT variant | Dice | Precision | Recall |
|---|---:|---:|---:|
| Dice + BCE, no augmentation | 0.00005 | 0.00002 | 0.85 |
| Dice + BCE, augmentation | 0.00005 | 0.00002 | 0.86 |
| Dice only, no augmentation | 0.00006 | 0.00003 | 0.99 |
<!-- ablation-table:end -->

Details are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) and
[docs/ABLATIONS.md](docs/ABLATIONS.md). These tables are written by
`scripts/update_readme_tables.py` from the saved result files.

Known gaps: SUV is not computed (the PET timing metadata needs manual review
first), PET/CT alignment has not been fully reviewed, radiomics extraction was
deferred, and a SwinUNETR model was only checked with synthetic forward passes,
never trained.

## Running it

Python 3.11 to 3.14. CPU is enough.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[model,dev]"
.venv\Scripts\python.exe -m pytest -q
```

The tests use synthetic DICOM fixtures, so they run without the dataset.
`requirements.lock.txt` pins the exact versions the results were produced with
(Windows, Python 3.14.7, PyTorch 2.14 CPU, MONAI 1.6); install it first and then
`pip install --no-deps -e .` for an exact match. Other extras: `swin` for the
SwinUNETR probe, `audit` for the highdicom mask check.

With a local copy of the data:

```powershell
$data = 'C:\path\to\PSMA-PET-CT-Lesions-v2\dicom'
$out  = 'outputs/run1'
.venv\Scripts\python.exe scripts/inspect_dataset.py --dataset-root $data --output-dir $out --max-studies 3 --validate-pixels --qa-studies 3
.venv\Scripts\python.exe -m petct.data.splits --pairing-audit "$out/reports/pairing_audit.csv" --output "$out/splits.json" --seed 42 --ratios 0.34 0.33 0.33 --smoke-test
.venv\Scripts\python.exe -m petct.imaging.preprocess --dataset-root $data --outputs $out --spacing 4 4 4
.venv\Scripts\python.exe -m petct.training.experiment --dataset-root $data --outputs $out --config configs/core_smoke.yaml --technical-smoke
```

The native-mask audit step uses a separate Python 3.12 environment for
highdicom's JPEG-LS support. [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)
has the full command list, including the baseline, ablations, volume
measurement, error analysis and profiling.

## Layout

```text
src/petct/data/          DICOM discovery, pairing, pseudonymization, splits
src/petct/imaging/       resampling and normalization
src/petct/models/        U-Net
src/petct/training/      patch sampling, augmentation, losses, training loop
src/petct/evaluation/    metrics, baseline, volumes, error analysis
src/petct/visualization/ QA figures
configs/                 experiment configs
scripts/                 inspection, profiling, SwinUNETR probe
tests/                   pytest suite with synthetic DICOM fixtures
docs/                    design notes and detailed results per stage
```

## Next steps

Train on a proper cohort with an independent test set, give the model a real
training budget, run multiple seeds, and finish the alignment and SUV reviews
before drawing any conclusion about PET versus PET+CT.
