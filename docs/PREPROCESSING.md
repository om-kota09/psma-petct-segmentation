# Preprocessing contract

The implementation is a conservative research preprocessing stage, not a
training-ready data certification. It accepts the frozen split identities and
rechecks complete pairing against the local DICOM inventory. It refuses to
replace an existing `outputs/preprocessed` directory. Partial directories from
failed runs must be reviewed before retrying; a directory alone is not evidence
that every study completed.

Install the package (`pip install -e ".[dev]"`), then run from the repository root:

```powershell
.venv/Scripts/python.exe -m petct.imaging.preprocess --dataset-root C:/path/to/subset/dicom --spacing 4 4 4
```

Four millimeters isotropic is an explicit smoke-test setting, not an optimized
resolution. The CLI requires spacing rather than silently selecting it. Patient
tokens and selected CT/PT/SEG series must match `outputs/splits.json` using the
existing private inspection key.

## Transforms and outputs

1. Load regular CT and PET stacks ordered by physical plane position. Use DICOM
   orientation, origin, pixel spacing and measured inter-slice spacing. Reject
   missing or invalid linear scaling; apply per-frame slope and intercept once.
2. Place the one supported binary SEG label onto its uniquely matching native
   PET planes. Reject nonbinary labels, multiple segments and duplicate planes.
   Unencoded planes remain unknown: `annotation_valid` distinguishes them from
   explicitly encoded background. Label meaning still requires review.
3. Construct an identity-direction LPS grid spanning the PET voxel-center bounds.
   Ceiling size calculation covers those bounds. The grid may include padded
   margins and is limited to 100 million voxels; this is a guard, not a measured
   peak-memory guarantee. Process studies sequentially.
4. Resample CT and PET linearly in physical space using identity transforms.
   Resample masks with nearest neighbor, preserving binary labels. Same physical
   coordinates do not prove anatomical registration. Padding is zero for PET
   and masks, and -1024 for scaled CT. `image_valid` records sampled joint image
   coverage; reject disjoint images and complete loss of positive mask voxels.
5. Save `pet_recorded_units` without clipping or SUV conversion, and `ct_scaled`
   before normalization. Resampling changes samples; these are not substitutes
   for original DICOM when performing future quantitative measurements.
6. Save separate model-input candidates: CT clipped to [-1000, 1000] and mapped
   to [0, 1]; PET nonnegative values divided by that volume's 99th percentile
   within joint coverage, without upper clipping. Reject a nonpositive scale.
   No statistics are fitted across patients or splits. Invalid image regions
   become zero only in these normalized copies. CT values are not independently
   certified HU; the current loader only establishes explicit linear scaling.

Future losses must use the intersection of `annotation_valid` and `image_valid`.
Mask values outside that intersection must not be treated as supervised labels.
Nearest-neighbor downsampling can change lesion size or remove small lesions;
the current total-positive check cannot detect loss of individual lesions.
No lesion count, SUV, diagnostic negative classification or model metric is
inferred by this stage.

Each study folder contains NIfTI volumes and provenance: partition, split hash,
target grid, PET scale, overlap fraction, source/target positive voxel counts,
SimpleITK version and explicit `training_ready: false`. Data-derived files are
Git-ignored. Visual review and resolution of PET/annotation limitations are
required before downstream training.

## Validation so far

The full suite passed 90 tests. New tests cover a known physical-space marker,
flipped orientation, identity preservation of PET values, binary mask checks,
unknown annotation support, disjoint images and invalid/excessive target grids.
The real subset run completed for all three frozen studies at 4 mm isotropic
spacing. One maximum-mask-area axial overlay per study was generated locally
and reviewed. The contours appear spatially consistent with the corresponding
PET signal and CT location on those selected planes; this does not establish
whole-volume registration, label correctness or clinical validity.

| Partition | Grid (x, y, z) | Joint image coverage | Native / target positive voxels |
| --- | --- | --- | --- |
| Train | 176, 176, 245 | 50.24% | 600 / 225 |
| Validation | 204, 204, 191 | 37.55% | 11219 / 5708 |
| Test | 204, 204, 221 | 37.21% | 178 / 89 |

Voxel counts are not lesion counts or comparable physical volumes without voxel
spacing. Coverage refers to the PET bounding grid, including outside-body and
padded locations; it is not a percentage of anatomy validated. No SUV was
computed. Three study folders contain seven NIfTI volumes each plus provenance.
The dependency used was SimpleITK 2.5.6. Source DICOM remained unchanged outside
the repository.

Implementation reference: [SimpleITK resampling documentation](https://simpleitk.org/doxygen/v2_5/html/classitk_1_1simple_1_1ResampleImageFilter.html).
The transform maps output physical points to input physical points; linear
interpolation serves intensity images and nearest neighbor serves labels.
