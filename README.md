# psma-petct-segmentation

[![CI](https://github.com/om-kota09/psma-petct-segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/om-kota09/psma-petct-segmentation/actions/workflows/ci.yml)

A 3D U-Net that finds and outlines prostate cancer lesions on whole-body PSMA
PET/CT, with the full path from raw DICOM to per-lesion metrics and radiomic
features. The project asks one question: does adding CT to PET help the network
find lesions?

## Research origins and timeline

**June–August 2026 · Stanford Medicine fellowship.** I started this work during
a summer research fellowship at Stanford Medicine. With guidance from a graduate
mentor, I learned PET/CT lesion segmentation in PyTorch and MONAI and built a
first segmentation model on a dataset provided for the fellowship. That model,
its data and its preliminary numbers are not in this repository.

**Independent follow-up.** After the fellowship I rebuilt and extended the model
on my own, using only the public
[PSMA-PET-CT-Lesions v2](https://www.cancerimagingarchive.net/collection/psma-pet-ct-lesions/)
dataset from The Cancer Imaging Archive. All code, training, evaluation and the
released checkpoint in this repository come from this phase. It is an
independent project: not an official Stanford project, not endorsed by
Stanford, and it contains no Stanford data.

**Public evaluation.** Every result below comes from one run on that public
cohort (363 usable patients, split 252 / 56 / 55), scored once on the 55
held-out test patients. These are new results on public data, not a
reproduction of the summer's preliminary numbers. See
[docs/RESULTS.md](docs/RESULTS.md), the [model card](docs/MODEL_CARD.md) and the
[tagged release](https://github.com/om-kota09/psma-petct-segmentation/releases/tag/cohort-2026-12)
for the split, scoring protocol and limitations.

**Headline result.** These are from December 2026, on the public TCIA cohort,
for 55 held-out test patients:

| Method | Mean Dice (95% CI) | Lesions detected | FP components / patient |
|---|---:|---:|---:|
| SUV ≥ 4 threshold (baseline) | 0.28 (0.21–0.35) | 71.6% | 93.8 |
| U-Net, PET only | 0.49 (0.42–0.56) | 62.2% | 34.0 |
| U-Net, PET+CT | **0.53 (0.45–0.59)** | **73.0%** | 37.7 |
| U-Net, PET+CT + SUVmax ≥ 3 filter | **0.53 (0.46–0.60)** | 71.4% | **27.4** |

![Test set, 55 patients. A: mean Dice with 95% CI: SUV ≥ 4 threshold 0.28 (0.21–0.35), U-Net PET only 0.49 (0.42–0.56), U-Net PET+CT 0.53 (0.45–0.59), PET+CT with SUVmax ≥ 3 filter 0.53 (0.46–0.60). B: paired Dice differences: PET+CT minus threshold +0.24 (0.16–0.32), PET+CT minus PET only +0.03 (−0.01 to 0.08, includes zero), filter minus no filter +0.008 (0.001–0.018). C: lesions detected against false-positive components per patient: threshold 71.6% at 93.8, PET only 62.2% at 34.0, PET+CT 73.0% at 37.7, filtered 71.4% at 27.4.](docs/figures/results_overview.svg)

Dice here is scored only on the PET planes that contain a lesion, which is how
the dataset's SEG files are encoded. That makes it higher than whole-volume
Dice: on validation, 0.60 against 0.44 for PET+CT.
[Test results](#test-results) explains the scoring.

- The models were trained on 252 of the 363 usable patients on a laptop CPU.
  The checkpoint, thresholds and filter were chosen on 56 validation patients,
  and the test set was scored once.
- The PET+CT model nearly doubles Dice over the best fixed SUV threshold
  (+0.24, 95% CI 0.16–0.32).
- CT gives a small Dice edge over PET alone (+0.03, 95% CI −0.01 to 0.08) that
  a single seed cannot confirm. With CT the model also detects more reference
  lesions (73% vs 62%) and agrees better on lesion volume (ICC 0.54 vs 0.29).
  Neither of those two comparisons has a confidence interval.
- On the lesions it finds, SUVmax matches the reference closely (ICC 0.97),
  because the predicted outline usually contains the lesion's hottest voxel.
  Lesion volume agrees less (ICC 0.54), and whole-body tumour volume is
  overestimated because of false positives. Most of those sit in the abdomen
  and pelvis, where PSMA tracer normally collects.

Details, method and limitations are in
[Results on the full cohort](#results-on-the-full-cohort-december-2026). The
released checkpoint has a [model card](docs/MODEL_CARD.md), and
[`petct-predict`](#run-the-model-on-a-new-study) runs it on a new study.

Not for clinical use. This is an educational/research project.

**Contents:** [Research origins](#research-origins-and-timeline) ·
[Data](#data) ·
[Full-cohort results](#results-on-the-full-cohort-december-2026) ·
[How the pipeline works](#how-the-pipeline-works) ·
[Run the model on a new study](#run-the-model-on-a-new-study) ·
[Synthetic demo](#synthetic-demo) · [Running it](#running-it) ·
[Layout](#layout) · [Next steps](#next-steps)

## Data

Developed against [PSMA-PET-CT-Lesions, Version 2](https://www.cancerimagingarchive.net/collection/psma-pet-ct-lesions/)
from The Cancer Imaging Archive (CC BY 4.0): whole-body PSMA PET and CT with
DICOM SEG tumor annotations. No imaging data, patient identifiers or images
derived from the data are stored in this repository. You download the series
yourself and point the tools at a local folder; see [docs/DATA.md](docs/DATA.md).

Data citation: Jeblick K, Schachtner B, Mittermeier A, et al. *A whole-body
PSMA-PET/CT dataset with manually annotated tumor lesions* (Version 2) [dataset].
The Cancer Imaging Archive, 2026. https://doi.org/10.7937/R7EP-3X37

## Results on the full cohort (December 2026)

### Cohort and setup

The cohort is all 378 patients in PSMA-PET-CT-Lesions v2, one CT/PET/SEG study
per patient: 1,134 series, about 75 GB, fetched with
`scripts/download_tcia_cohort.py`. Patients were split 264 / 57 / 57 into
train, validation and test before anything else. 15 studies (12 train, 1
validation, 2 test) failed the repository's own reference-mask audit: their
SEG references a different study or has inconsistent slice geometry. They were
excluded rather than repaired, which leaves **252 / 56 / 55**.

PET is converted to body-weight SUV from the DICOM dose and timing tags
(`petct.imaging.suv`). PET and CT are resampled to 4 mm and cropped to the
body. The 3D U-Net has channels 16–256 and takes 64³ patches, half of them
centred on lesions. Each model was trained for 40 epochs × 250 steps with
AdamW and masked Dice + BCE on an Intel i7 laptop CPU. The PET+CT model took
about 4 hours of training time. The PET-only model used the same cohort, split,
architecture, schedule and tuning, with only the PET channel. Its data-loader
worker and thread counts were lower to keep the laptop cool; those settings do
not change the training. Each model's checkpoint and threshold were chosen on
the validation set only: model probability 0.4 for both, and SUV 4 for the
baseline from a grid of 3–15. The test set was scored exactly once per model,
on the native PET grid.

The training loss was computed only on the PET planes the reference SEG
encodes. For patients with lesions, those are exactly the planes that contain
a lesion, about a tenth of the scan in the median training patient. So planes
without a lesion were supervised as background only in the 19 lesion-free
training patients, whose SEGs encode every plane. That may contribute to the
false positives described below.

| Validation, mean case Dice (p = 0.5) | Epoch 5 | 10 | 20 | 30 | 40 |
|---|---:|---:|---:|---:|---:|
| U-Net, PET+CT | 0.39 | 0.47 | 0.54 | 0.56 | 0.58 |
| U-Net, PET only | 0.00 | 0.30 | 0.48 | 0.50 | 0.52 |

The PET-only score of 0.00 at epoch 5 is not a failure: its probabilities had
not yet passed 0.5. At the tuned threshold of 0.4, validation Dice is 0.60 for
PET+CT and 0.54 for PET only.

### Test results

These are for 55 patients, 49 of them with lesions.

| Method | Mean Dice (95% CI) | Median Dice | Lesions detected | FP components / patient |
|---|---:|---:|---:|---:|
| SUV ≥ 4 threshold | 0.28 (0.21–0.35) | 0.18 | 71.6% | 93.8 |
| U-Net, PET only | 0.49 (0.42–0.56) | 0.52 | 62.2% | 34.0 |
| U-Net, PET+CT | **0.53 (0.45–0.59)** | **0.60** | **73.0%** | 37.7 |

Against the threshold, the PET+CT model's paired difference is +0.24 Dice
(95% CI 0.16–0.32), and it is better in 37 of 49 patients. Its interquartile
range of Dice is 0.44–0.73, and 7 patients score below 0.2. The CIs come from a
patient-level bootstrap. Dice is averaged over patients with lesions. For
detection, reference lesions and predictions are split into 26-connected
components and matched one-to-one, where any shared voxel counts as overlap. A
lesion counts as detected when it is matched, so one large predicted component
can detect only one lesion.

**What the Dice covers.** Voxel Dice, precision and recall are scored only on
the PET planes that the reference SEG encodes. For patients with lesions,
TCIA's SEG files encode exactly the planes that contain a lesion, so
false-positive voxels on lesion-free planes do not lower Dice. They still count in the false-positive component
column, which, like detection, covers the whole body. The SUV baseline is
scored the same way, so the model-versus-baseline comparison is like for
like. All full-cohort Dice values in this README are on this scale.

On the 53 validation patients with lesions, scoring the whole volume instead
lowers the PET+CT model's mean Dice from 0.60 to 0.44 (95% CI 0.37–0.51), and
the SUV baseline's from 0.20 to 0.10. With the SUVmax filter the model reaches
0.45, because the filter removes false positives that only the whole-volume
score sees. Whole-volume Dice is the usual definition in the literature, so the
numbers here are not directly comparable with published results. The test set
was not rescored this way, because it is scored only once.

### PET only vs PET+CT

Paired over the 49 patients with lesions, PET+CT is higher by 0.03 Dice
(95% CI −0.01 to 0.08). It is better in 33 patients and worse in 12, with 4
ties. The interval includes zero, so CT gives a consistent but small edge that
this single-seed run cannot confirm.

Detection differs more. PET+CT detects 73% of reference lesions, against 62%
for PET only. That figure is pooled over lesions rather than patients, so it
has no confidence interval here. Lesion size also agrees better with CT: volume
ICC is 0.54 against 0.29, and maximum diameter 0.63 against 0.30. Each model is
scored on the lesions it found itself, so these are not paired comparisons.
SUVmax agrees closely for both models: ICC 0.97 for PET+CT and 0.93 for PET
only. Both models leave about 28
false-positive components in each lesion-free patient, so CT does not fix the
false positives.

### Radiomics

IBSI-style features are computed on the native SUV grid for the reference and
the predicted masks (`petct.evaluation.radiomics`). They cover shape,
SUVmax/mean/peak, total lesion uptake, and first-order and 3D GLCM texture.
1,115 test lesions overlap a PET+CT prediction. Each one is compared with the
predicted component that overlaps it most.

![ICC(2,1) between features from predicted and reference lesion outlines on the test set, for PET+CT and PET only. Uptake features such as SUVmax agree well for both models; volume and maximum diameter agree better with CT. The two models are scored on different matched-lesion sets, so this is not a paired comparison.](docs/figures/radiomics_agreement.svg)

Features driven by the hottest voxels agree closely. That is largely because
the predicted component usually contains the lesion's peak: the median
relative difference for SUVmax is 0.00. Features that depend on the outline,
such as volume and diameter, agree only moderately:

| Feature (matched lesions) | ICC(2,1) | Spearman | Median rel. diff. |
|---|---:|---:|---:|
| SUVmax | 0.97 | 0.97 | 0.00 |
| SUVpeak (1 mL) | 0.93 | 0.98 | 0.00 |
| SUVmean | 0.90 | 0.89 | 0.15 |
| GLCM contrast (n = 660) | 0.94 | 0.95 | 0.19 |
| First-order entropy | 0.78 | 0.89 | 0.10 |
| Max diameter | 0.63 | 0.65 | 0.20 |
| Volume | 0.54 | 0.66 | 0.49 |
| Total lesion uptake | 0.49 | 0.83 | 0.32 |

Per-patient tumour burden is where the model is weakest. False-positive
components push the median predicted total tumour volume to 51 mL, against
12 mL in the reference, and the 6 lesion-free test patients still average 28
false-positive components. Across patients, predicted total volume still
correlates with the reference (Spearman 0.73). Its ICC of 0.94 is computed on
raw volumes, where the largest burdens dominate. Lesion count and whole-body
SUVmean correlate less (Spearman 0.60 and 0.23).

### False positives

**A validation-tuned filter.** A simple filter drops predicted components below
a minimum volume or SUVmax. Before tuning, a grid was fixed: volume 0–2 mL ×
SUVmax 0–8, 36 settings. A selection rule was fixed too: stay within 0.01
validation Dice and 2 points of lesion sensitivity of the unfiltered model,
then take the fewest false positives. On validation the rule picked SUVmax ≥ 3
with no volume floor. Any stronger filter lost too many real lesions that are
small or faint; a 1 mL floor, for example, dropped validation sensitivity from
72% to 55%. The test set was then scored once:

| Test set (55 patients) | Mean Dice (95% CI) | Median Dice | Lesions detected | FP components / patient |
|---|---:|---:|---:|---:|
| U-Net, PET+CT | 0.53 (0.45–0.59) | 0.60 | 73.0% | 37.7 |
| U-Net, PET+CT + SUVmax ≥ 3 filter | 0.53 (0.46–0.60) | 0.61 | 71.4% | 27.4 |

Paired over patients, the filter removes 10.3 false-positive components per
patient (95% CI 8.3–12.6). In the 6 lesion-free patients they fall from 28 to
19. Dice changes by +0.008 (95% CI 0.001–0.018), at the cost of 1.6 points of
lesion sensitivity. This trims the false positives but does not solve them,
because most of the rest are hot enough to pass the floor.

**Where the rest sit.** This was measured on the 56 validation patients only;
the test set was not opened. It uses no organ segmentation. The lungs are found
on CT as large enclosed air regions, and their apex and base split each scan
into four bands. Upper abdomen means within 150 mm below the lung base. Each
false-positive component is placed in a band and tagged by CT density, by
distance to the nearest reference lesion, and by size and SUVmax. Here a false
positive is a predicted component that touches no reference lesion.

| Validation, after the SUV ≥ 3 filter | Share of FP components |
|---|---:|
| Lower abdomen and pelvis | 47% |
| Upper abdomen (liver, spleen, kidney level) | 29% |
| Thorax | 18% |
| Head and neck | 5% |
| No lungs found on CT (1 short scan) | 2% |

That is 23 components per patient. About three quarters sit below the lungs,
where PSMA tracer normally collects in the kidneys, ureters, bladder, bowel,
liver and spleen. Only 3% lie within 10 mm of a reference lesion, so they are
not near-misses at lesion edges. 15% are in bone-dense tissue. Half are under
0.5 mL, and the median SUVmax is 5.1. The 3 lesion-free validation patients
show the same pattern.

The headline false-positive count is a little wider. It also includes
predicted components that touch a reference lesion but lost the one-to-one
matching, for example a lesion split into two pieces. On validation after the
filter, these are about 4 of the 27 counted per patient. They are left out of
this analysis.

These bands are coarse. The lung base is placed slightly high, which moves some
lower-chest components into the upper abdomen. Bands cannot say which organ a
component is in, or whether it is normal uptake or disease the reference did
not annotate. That would need an organ segmentation and a reader's review,
which have not been done. The method is in `petct.evaluation.fp_regions`.

### Limitations and artifacts

This is one seed per model and one architecture, on a CPU budget at 4 mm
resolution. Dice is on the lesion-plane scale described under
[Test results](#test-results). Validation Dice was still rising slightly at epoch 40. Aggregate
numbers are in
[results/cohort_2026_12/summary.json](results/cohort_2026_12/summary.json). It
holds no patient identifiers, and no images derived from the data are included.
The trained PET+CT checkpoint is attached to the
[cohort-2026-12 release](https://github.com/om-kota09/psma-petct-segmentation/releases/tag/cohort-2026-12).

### How this relates to autoPET and nnU-Net

This data is well known. The collection's 597 studies from LMU Munich were the
PSMA part of the MICCAI 2024 autoPET III challenge, next to 1,014 FDG PET/CT
studies from Tübingen ([autoPET III report](https://arxiv.org/abs/2605.05775)).
The challenge distributed its own copy with extra anonymization of the head.
Many entries, and the challenge's own baselines, build on
[nnU-Net](https://doi.org/10.1038/s41592-020-01008-z), which configures itself
to a dataset and trains near native resolution on a GPU.

The numbers here are not directly comparable with autoPET results:

- autoPET scores Dice over the whole volume, along with false-positive and
  false-negative volume in mL from 18-connected components. The headline Dice
  here is on lesion-bearing planes, and false positives are counted as
  26-connected components rather than measured in mL. The whole-volume Dice of
  0.44 is the closer match, but it is on validation, which also chose the
  checkpoint and thresholds, so it is not a test score.
- autoPET III's test set is held out behind container submissions and mixes FDG
  and PSMA studies from both centres. The test set here is 55 patients from the
  LMU collection only.
- This run uses one randomly chosen study for each of 363 usable patients (the
  collection has 378 patients and 597 studies), a 4 mm grid and a laptop CPU
  budget.

What this project focuses on is the pipeline around the network: SUV
conversion straight from DICOM that refuses headers it can't trust,
pseudonymous patient-level splits, a test set scored once (rescoring needs
`--force` and keeps the first result), paired patient-bootstrap comparisons,
and per-lesion radiomics agreement.
An nnU-Net trained on the same split is the obvious baseline to add next.

## How the pipeline works

This is the path behind the full-cohort results and the released checkpoint.

```mermaid
flowchart TD
    A[DICOM CT, PET and SEG] --> B[Inspect, pair and pseudonymize]
    B --> C[Patient-level split]
    C --> D[SUV conversion, 4 mm grid, crop to body]
    D --> E[Stream 64³ patches and train a 3D U-Net]
    E --> F[Pick checkpoint and threshold on validation]
    F --> G[Sliding-window inference, back to the native PET grid]
    G --> H[SUVmax filter on predicted components]
    C --> I[SUV threshold baseline on native PET]
    H --> J[Dice, lesion matching, radiomics, FP locations]
    I --> J
```

**Inspection and pairing** (`petct.data`). The code walks a DICOM tree with
pydicom, groups objects into CT, PT and SEG series, and pairs them by study and
frame of reference. It checks geometry (orientation, spacing, slice positions),
checks that every SEG frame points at a real PET slice, and records which PET
series carry the units and timing needed for SUV. Patient, study, series and
file identifiers are replaced with HMAC tokens keyed by a random local secret
before anything is written to disk, so outputs carry no source IDs.

**Splitting** (`petct.cohort`, `petct.data.splits`). Whole patients are
assigned to train, validation and test from the download inventory, using a
seeded hash ordering, before any image is read. So studies from one patient
never cross partitions.

**Preprocessing** (`petct.cohort`, `petct.imaging`). PET is converted to
body-weight SUV from the DICOM dose, weight and timing tags, and headers it
cannot trust are refused rather than guessed. PET, CT and the reference mask
are resampled with SimpleITK onto a 4 mm isotropic grid in physical
coordinates (linear for images, nearest neighbour for masks), cropped to the
body and stored as memory-mapped arrays. A coverage map and an
annotation-validity map keep voxels outside the scan, or on unannotated
planes, out of the loss instead of treating them as background. Validation
and test studies also keep their SUV and reference mask on the native PET
grid for scoring.

**Training** (`petct.training.streaming`). The model is a MONAI 3D U-Net:
channels 16–256, one residual unit per level, instance normalization, one
logit output. Its inputs are SUV/10 clipped at SUV 50, and CT HU clipped to
[-1000, 1000] and scaled to [0, 1]. DataLoader workers cut fresh 64³ patches
on the fly, half centred near a lesion voxel and half anywhere in the cropped
volume. Augmentation multiplies SUV by a random factor in [0.85, 1.15] and
flips left-right with probability 0.5. The loss is masked Dice + BCE,
optimized with AdamW at a learning rate of 1e-3 with polynomial decay. Every 5
epochs the model is run over each whole validation volume, and the checkpoint
with the best mean case Dice is kept.

**Evaluation** (`petct.evaluation`). Sliding-window inference uses Gaussian
blending. The probability map is resampled back onto the native PET grid and
thresholded at the validation-chosen 0.4, and the SUVmax filter is optional.
Scoring happens on the native grid against the original mask. Dice is computed
per patient. For detection, lesions and predictions are split into
26-connected components and matched one-to-one, where any shared voxel counts
as overlap. The baseline is a fixed SUV threshold, also chosen on validation.
Radiomic features are computed for each reference lesion and the predicted
component that overlaps it most.

The synthetic demo and the earlier three-patient smoke run use a smaller
in-memory engine (`petct.training.engine`) instead. It normalizes PET by each
volume's 99th percentile, augments with small shifts and intensity jitter, and
stops early on validation loss. [docs/METHOD.md](docs/METHOD.md) describes both
engines.

## Run the model on a new study

`petct-predict` runs the released PET+CT U-Net on one study that has no
reference segmentation. Give it a folder with one PT and one CT DICOM series
(any SEG is ignored), or a PET already converted to SUV plus a CT, as NIfTI or
MHA. Download the `unet_petct_*` files from the
[cohort-2026-12 release](https://github.com/om-kota09/psma-petct-segmentation/releases/tag/cohort-2026-12)
into one folder; they are checked against their SHA-256 digests before loading.

```bash
petct-predict --dicom path/to/study --model-dir path/to/release --check   # inputs only, no model
petct-predict --dicom path/to/study --model-dir path/to/release
petct-predict --pet-suv pet_suv.nii.gz --ct ct.nii.gz --model-dir path/to/release
```

Preprocessing and inference are the same code as the evaluation: body-weight
SUV, 4 mm grid, body crop, sliding window, and the probability resampled back
onto the native PET grid. The threshold (0.4) and the SUVmax ≥ 3 component
filter are the settings chosen on validation patients; `--threshold`,
`--min-suvmax` and `--no-filter` change them. With several PT or CT series in a
folder, the command lists them and asks for `--pet-series N` / `--ct-series N`.

Each run writes `lesions.nii.gz` (one label per connected component, on the
native PET grid), `suv.nii.gz`, `lesions.csv` (volume, SUVmax, SUVmean, SUVpeak,
total lesion uptake, centroid, rough body region and a bone tag), `report.json`
and a self-contained `report.html` with coronal and sagittal SUV projections.
The outputs carry no patient name, ID, dates or UIDs.

![Coronal and sagittal SUV projections of a synthetic phantom with the model's predicted components outlined and numbered](docs/figures/predict_report_demo.png)

*Synthetic phantom, showing the report layout only, not a result. The model
outlined all the planted lesions and also the phantom's bright bladder
(label 1). Normal tracer uptake like this is where its false positives
concentrate, so every component needs a reader's review.*

Research use only. Not for clinical use.

## Synthetic demo

`scripts/synthetic_demo.py` runs the whole pipeline without the dataset. It
builds simple torso phantoms (body, lungs, spine, liver, a bright bladder and
4 to 8 spherical lesions), puts PET on a 4 mm grid and CT on a 2 mm grid, and
then uses the same preprocessing, patch sampling, training loop, sliding-window
inference and metrics as the real experiment. Four phantoms train, one
validates and one is held out for testing. The default run (20 epochs, seed 7)
takes about two minutes on a laptop CPU:

```bash
python scripts/synthetic_demo.py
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

## Earlier smoke run (3 patients)

Before the full-cohort run, the pipeline was run on three patients: one
each for training, validation and testing, with 2 epochs of CPU training on 8
patches per study. It was a check that the code runs end to end on real DICOM,
not a model result: the tiny networks predicted far too much foreground (Dice
below 0.002) and lost to a simple threshold.

<details>
<summary>Smoke run tables</summary>

The test patient has 6 reference lesion components.

<!-- smoke-table:start -->
| Method | Dice | Recall | Lesions detected | FP components |
|---|---:|---:|---:|---:|
| PET threshold (99th percentile) | 0.001485 | 0.74 | 4/6 | 240 |
| U-Net, PET | 0.000059 | 0.46 | 1/6 | 1091 |
| U-Net, CT | 0.000056 | 0.46 | 1/6 | 1332 |
| U-Net, PET+CT | 0.000049 | 0.85 | 1/6 | 0 |
<!-- smoke-table:end -->

All three networks predict far too much foreground. The PET+CT model's zero
false-positive count is misleading: it predicts one huge connected region that
overlaps every lesion. The simple PET threshold beats all of them. Changing the
loss or adding augmentation on the PET+CT model made no meaningful difference:

<!-- ablation-table:start -->
| PET+CT variant | Dice | Precision | Recall |
|---|---:|---:|---:|
| Dice + BCE, no augmentation | 0.000049 | 0.000025 | 0.85 |
| Dice + BCE, augmentation | 0.000050 | 0.000025 | 0.86 |
| Dice only, no augmentation | 0.000056 | 0.000028 | 0.99 |
<!-- ablation-table:end -->

[docs/RESULTS.md](docs/RESULTS.md) has the full numbers, the error breakdown
and some likely reasons the models failed. These tables are written by
`scripts/update_readme_tables.py` from the saved result files.

Gaps in that smoke run, which the full-cohort run above has since closed: SUV was not
computed, and radiomics was deferred. Still open: PET/CT alignment has not
been fully reviewed, and a SwinUNETR model was only checked with synthetic
forward passes, never trained.

</details>

## Running it

Python 3.11 to 3.14. CPU is enough. Create and activate a virtual environment,
then install and run the tests.

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # Linux only: CPU build, no CUDA download
python -m pip install -e ".[model,dev]"
python -m pytest -q
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[model,dev]"
python -m pytest -q
```

If PowerShell refuses to run `Activate.ps1`, allow it for the current window
with `Set-ExecutionPolicy -Scope Process RemoteSigned`. Every command after
this assumes the environment is active, so the same lines work on all three
systems; Python accepts forward slashes on Windows too.

The tests use synthetic DICOM fixtures, so they run without the dataset.
`requirements.lock.txt` pins the exact versions the results were produced with
(Windows, Python 3.14.7, PyTorch 2.14 CPU, MONAI 1.6); install it first and then
`pip install --no-deps -e .` for an exact match. Other extras: `swin` for the
SwinUNETR probe, `audit` for the highdicom mask check.

To run on the real data, get a subset as described in
[docs/DATA.md](docs/DATA.md) and follow the command list in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md): inspect, split,
preprocess, audit the reference masks, then train and evaluate.

The full-cohort run uses these commands. Each one resumes where it stopped.
`scripts/run_cohort.py --help` explains every step, and `status` shows where
a run stands and prints the next command, without loading PyTorch. A step whose
inputs are missing stops with a one-line hint. The test set is scored once:
`--test` refuses to overwrite an earlier result, and `--force` keeps the old
file as `<name>.<UTC time>.json`.

```bash
python scripts/download_tcia_cohort.py --root path/to/psma --fetch-inventory   # about 75 GB
python scripts/run_cohort.py prepare --root path/to/psma --outputs outputs/cohort
python scripts/run_cohort.py train --run unet_petct --epochs 40 --validate-every 5
python scripts/run_cohort.py evaluate --run unet_petct          # tune on validation
python scripts/run_cohort.py evaluate --run unet_petct --test   # score test once
python scripts/run_cohort.py train --run unet_pet --modality pet --epochs 40 --validate-every 5   # PET-only comparison
python scripts/run_cohort.py evaluate --run unet_pet
python scripts/run_cohort.py evaluate --run unet_pet --test
python scripts/run_cohort.py postprocess --run unet_petct          # tune FP filter on validation
python scripts/run_cohort.py postprocess --run unet_petct --test   # score it on test once
python scripts/run_cohort.py locate-fp --run unet_petct            # where FPs sit (validation only)
python scripts/run_cohort.py dice-scope --run unet_petct           # whole-volume Dice (validation only)
python scripts/run_cohort.py status                                # where things stand
python scripts/paired_stats.py                                     # paired CIs, checked against summary.json
```

`paired_stats.py` compares against the committed December summary, so on a new
split it reports differences; `--summary <your copy> --write` records your own.

CI runs on Ubuntu and installs the CPU build of PyTorch first, as above.

The Docker image runs the test suite. The default build has no PyTorch, so the
model tests are skipped; `EXTRAS=model,dev` adds CPU PyTorch as CI does:

```bash
docker build --build-arg EXTRAS=model,dev -t petct .
docker run --rm petct
```

`scripts/make_figures.py` redraws the results figures from
`results/cohort_2026_12/summary.json`.

## Layout

```text
src/petct/data/          DICOM discovery, pairing, pseudonymization, splits
src/petct/imaging/       resampling, normalization, SUV conversion
src/petct/cohort.py      full-cohort study selection, split and preparation
src/petct/models/        U-Net, safe checkpoint loading with release digests
src/petct/inference.py   petct-predict: one unlabelled study to lesions + report
src/petct/training/      patch sampling, augmentation, losses, training loops
src/petct/evaluation/    metrics, baseline, volumes, radiomics, false-positive
                         filter and location, error analysis
src/petct/visualization/ QA figures, predict report
configs/                 experiment configs
scripts/                 TCIA download, full-cohort run (run_cohort.py),
                         inspection, synthetic demo, results figures, README
                         tables, profiling, SwinUNETR probe
results/                 aggregate full-cohort numbers (no patient data)
tests/                   pytest suite with synthetic DICOM fixtures
docs/                    DATA, METHOD, RESULTS, REPRODUCIBILITY, MODEL_CARD
```

## Next steps

- Retrain with the planes the SEG leaves out treated as background, then report
  whole-volume Dice alongside the current scale. TCIA states that every
  PSMA-avid lesion was annotated, and lesion-free patients' SEGs encode every
  plane as empty, so the omitted planes are very likely background.
- Run more seeds of both the PET-only and PET+CT models, to settle whether the
  small CT gain is real.
- Cut the false positives further, for example with an organ segmentation that
  masks or down-weights the kidneys, bladder and bowel, where most of them sit.
- Train at finer resolution on a GPU, and train nnU-Net on the same split as a
  strong reference, scored with the same whole-volume Dice.
