# psma-petct-segmentation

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

## Results from the smoke run

Everything below comes from a single test patient with 6 reference lesion
components, after 2 epochs of CPU training on 8 patches per study. It shows the
pipeline running end to end, not how well the approach can work.

| Method | Dice | Recall | Lesions detected | False-positive components |
|---|---:|---:|---:|---:|
| PET threshold (99th percentile) | 0.0015 | 0.74 | 4/6 | 240 |
| U-Net, PET | 0.00006 | 0.46 | 1/6 | 1091 |
| U-Net, CT | 0.00006 | 0.46 | 1/6 | 1332 |
| U-Net, PET+CT | 0.00005 | 0.85 | 1/6 | 0 |

All three networks predict far too much foreground. The PET+CT model's zero
false-positive count is misleading: it predicts one huge connected region that
overlaps every lesion. The simple PET threshold beats all of them. Augmentation
and loss ablations on the PET+CT model made no meaningful difference. Details
are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) and
[docs/ABLATIONS.md](docs/ABLATIONS.md).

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
