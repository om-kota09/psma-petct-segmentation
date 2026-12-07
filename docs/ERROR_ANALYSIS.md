# Technical error analysis

Completed native-grid error analysis for all three core models on the single frozen
test study. Checkpoints were restored without additional training. Predictions
matched the existing core-experiment hashes and comparison CSV exactly. Analysis has
not changed thresholds, model selection, or the test protocol.

## Observed errors

| Model | True-positive voxels | False-positive voxels | False-negative voxels | Reference components with zero overlap |
|---|---:|---:|---:|---:|
| PET | 81 | 2738943 | 97 | 1 |
| CT | 81 | 2889380 | 97 | 1 |
| PET+CT | 152 | 6202544 | 26 | 0 |

All models have extremely poor voxel precision. The reviewed panels show broad
rectangular predicted foreground, including areas outside visible anatomy and
reference masks. This is a descriptive observation, not an established causal
diagnosis of the training failure. There is no validated body or organ filter.

The smallest reference component is one native voxel (0.033176 mL); PET and CT
miss it completely. The largest reference component is 50 voxels (1.658794 mL).
These are relative extrema in this study, not clinical small/large categories.
All six reference components and their per-model voxel recall are recorded.

PET+CT overlaps all six reference components but produces one giant connected
prediction. Zero components with no overlap does not mean six separate lesions
were detected: the existing one-to-one component metric still matches only one
of six. This distinction is essential when interpreting this failure case.

There is only one held-out patient, so best/worst patient rankings, population
failure rates, and cross-patient conclusions are unavailable. On this study PET
has the highest Dice among the three models and PET+CT the lowest, but all are
poor. No model superiority is inferred. PET and CT each miss 97 reference voxels;
PET+CT misses 26 while adding far more false-positive voxels.

## Artifacts and display rules

`outputs/error_analysis/` contains ignored local artifacts:

- `report.json`: complete voxel errors, component sizes/recalls, prediction hashes
  and exact selected axial slice indices.
- `report.md`: short machine-generated nonclinical summary.
- `pet_<study>.png`, `ct_<study>.png`, `pet_ct_<study>.png`: reviewed six-column panels.

Each panel shows PET in recorded units, CT in HU, reference in green, prediction
in cyan, false positives in red, and false negatives in blue. Selected rows show
maximum FP voxels, maximum FN voxels, and the maximum-area plane of the smallest
and largest reference components. Ties select the first index; repeated slices
are retained to make selection reasons explicit. Tiny reference regions can be
only one pixel at native resolution; numeric component records remain authoritative.

PET display clips at its full-volume 99th percentile; this is display-only and
is not SUV. CT is linearly mapped to native PET using DICOM physical coordinates;
missing CT coverage is blank. Full alignment remains unverified and is labeled
on the panels. Views use native axial array order, not a claimed radiological
orientation. Spacing determines display aspect ratio. No mask smoothing is applied.

```powershell
.venv\Scripts\python.exe -m petct.training.experiment --dataset-root "C:\datasets\PSMA-PET-CT-Lesions-v2-subset\dicom" --technical-smoke --resume-experiment --error-analysis
```

Replace the dataset path. This mode requires a completed core comparison and
refuses an existing error-analysis directory to preserve prior artifacts. A
failed run may leave partial artifacts; review/preserve them before retrying.
Ablation mode is not supported. Reports are descriptive analysis of previously
observed test predictions, not a new independent test evaluation.

## Validation

All 192 tests passed. New tests check deterministic error-slice selection,
anisotropic component volumes, component overlap, empty-mask fallback and invalid
mask rejection. Lint, formatting and whitespace checks passed. All three actual
panels were visually reviewed. Raw images, figures and reports remain ignored.

The failed baseline training and CPU-only budget must
be considered before attempting a transformer comparison.
