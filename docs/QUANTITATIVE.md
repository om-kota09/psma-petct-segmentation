# Native-grid predicted-region measurements

Implemented and executed physical component measurements for the three completed
Core-experiment model predictions on the frozen test study. No additional training or
model selection occurred. The recomputed modality comparison CSV matched the
existing results exactly before measurement reports were written.

## Definitions and units

Each nonzero 26-connected binary component is an operational predicted region.
No minimum size, organ filter or clinical instance adjudication is applied.
For an orthonormal native image direction, voxel volume is the product of the
three voxel spacings in millimetres. Component volume is voxel count times voxel
volume; divide cubic millimetres by 1000 to obtain millilitres. Anisotropic and
rotated grids are supported; nonbinary masks, incompatible dimensions and
nonorthonormal directions are rejected. Input masks must already occupy the native
PET grid; this module does not register images or infer spatial alignment.

A patient report row describes one patient/study/model examination, not a sum
across serial studies or competing models. Total segmented volume is the sum of
all predicted foreground voxels. Empty masks produce zero count and volume, a
patient row, and no component rows. Component IDs are local to that prediction.

SUVmax and SUVmean remain blank, with an explicit reason in `suv_status`.
The actual PET series is BQML and its audit reports
`date_time_and_midnight_ambiguity_requires_review`. Neither normalized network
inputs nor recorded activity concentration is treated as SUV. This step adds no
SUV conversion API; validated quantitative inputs and timing/scaling review are
required before extending it. Slicer's [SUV factor calculator documentation](https://www.slicer.org/wiki/Documentation/Nightly/Modules/SUVFactorCalculator)
describes the metadata-dependent conversion. Component connectivity follows
[SimpleITK's fully connected component filter](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1ConnectedComponentImageFilter.html).

## Completed local measurements

The native voxel volume is 33.1758884178 mm3. These are measurements of inaccurate
predictions, not confirmed lesions or estimates of true tumor burden.

| Model | Predicted components | Segmented voxels | Total segmented volume (mL) |
|---|---:|---:|---:|
| PET | 1092 | 2739024 | 90869.554598 |
| CT | 1333 | 2889461 | 95860.435724 |
| PET+CT | 1 | 6202696 | 205779.950386 |

The enormous foreground volumes are consistent with the poor precision already
reported in [EXPERIMENTS.md](EXPERIMENTS.md). The single PET+CT component merges many regions. Reporting
these as clinical lesion counts or tumor burden would be misleading, so the CSVs
include scope and tumor-burden status fields explicitly identifying that limit.

## Reports and reproduction

Local ignored outputs:

- `outputs/reports/lesion_metrics.csv`: 2426 component rows, with IDs, voxel counts,
  mm3/mL volumes, pseudonymized patient/study tokens and prediction hashes.
- `outputs/reports/patient_metrics.csv`: three patient/study/model rows with total
  component counts, foreground volumes, native voxel volume and unavailable-SUV status.

The corresponding core-experiment run IDs, split evidence, native-reference audit and
source hashes remain in the core experiment protocol and run records. Measurement
prediction hashes exactly match `modality_comparison.csv`. Per-component voxel
counts sum exactly to each patient/model total. These reports cover the three core
models; ablation predictions are not pooled into patient totals.

```powershell
.venv\Scripts\python.exe -m petct.training.experiment --dataset-root "C:\datasets\PSMA-PET-CT-Lesions-v2-subset\dicom" --technical-smoke --resume-experiment --quantify
```

Replace the example external dataset path. The command requires the existing core
experiment and comparison CSV. It restores the selected checkpoints, reconstructs
and verifies native PET/reference hashes, repeats inference, and requires an
identical comparison CSV before writing measurements. It refuses ablation mode
and preserves existing differing measurement reports. Raw PET/CT, masks, model
checkpoints and generated reports remain ignored by Git.

## Verification and boundary

All 185 tests passed. New tests cover known anisotropic volumes, diagonal
connectivity, rotation invariance, empty masks and blank SUV fields, invalid masks
and geometry, and preservation of prior reports. Actual report counts, voxel
aggregation and prediction hashes were independently checked after execution.
Lint and formatting passed. SUV measurements remain unavailable.
