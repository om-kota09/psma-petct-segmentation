# Data and inspection

## Source

[PSMA-PET-CT-Lesions, Version 2](https://www.cancerimagingarchive.net/collection/psma-pet-ct-lesions/)
on The Cancer Imaging Archive (DOI [10.7937/R7EP-3X37](https://doi.org/10.7937/R7EP-3X37)),
released under CC BY 4.0. The full collection has 378 patients, 597 studies and
1,791 series (about 117 GB) of whole-body PSMA PET, CT and DICOM SEG tumor
annotations. Version 2 corrected the segmentations in five studies.

Nothing from the dataset is stored in this repository. You download it
yourself and point the tools at a folder outside the repo.

## Getting a small subset

The pipeline was developed on three complete studies from three different
patients, which is about 600 MB. To get a similar subset, use the
collection's Version 2 search on TCIA, add whole CT, PT and SEG series (every
instance, not a few slices) for three studies to the cart, export the cart as
a `.tcia` manifest and download it with the NBIA Data Retriever. Keep the
manifest; it is the exact definition of your subset.

The subset used here:

| | Count |
|---|---:|
| Patients / studies | 3 / 3 |
| Series (CT, PT, SEG) | 9 (3 each) |
| DICOM objects | 2,061 |
| Raw size | 606,702,898 bytes |

## Running the inspector

```bash
python scripts/inspect_dataset.py --dataset-root path/to/psma-subset --max-studies 3 --validate-pixels --qa-studies 3
```

Run it with the project's virtual environment active (see the README's
[Running it](../README.md#running-it)); the command is the same on Windows,
macOS and Linux.

`--metadata-only` reads headers only and is the default. `--validate-pixels`
decodes every frame. `--qa-studies N` renders review figures for up to N
studies. The dataset root can also come from the `PETCT_DATASET_ROOT`
environment variable or from `data.root` in a YAML config (CLI wins, then the
environment variable, then the YAML). Put machine-specific settings in
`configs/local.yaml`, which Git ignores. The output folder must not sit inside
the raw data folder.

`--max-studies` limits the detailed audit, not the header scan. Every header
is read first so a series is never cut in half when files from different
studies are interleaved on disk.

## What the inspector checks

**Discovery.** Reads DICOM headers recursively, including files without an
extension. Objects are grouped by PatientID, StudyInstanceUID, SeriesInstanceUID
and modality, never by file name. Unreadable files, non-DICOM files, duplicate
SOP UIDs and inconsistent series ownership are reported rather than silently
dropped. Source files are never modified.

**Pairing.** Each SEG is linked to its PET through the SEG's own series and
instance references first, then by study, then by frame of reference and
geometry when a reference is ambiguous. A study is `complete` only when one
CT, one PET and one SEG pair up unambiguously. That means the metadata lines
up. It does not mean the images are registered.

**Geometry.** Checks orientation, origin, pixel spacing, measured slice
spacing (not the SliceThickness tag), coverage, missing or repeated slices and
in-plane drift, with tolerances of 0.1 mm for position, 0.01 mm for spacing and
1e-4 for direction cosines. Each PET/CT/SEG pair gets a status such as
`same_grid`, `compatible_frame_different_grid` or `requires_resampling`.

**PET quantitation.** Reads Units, SUVType, rescale, decay correction, patient
weight, injected dose, half-life and the relevant times, then classifies each
PET series as `suvbw_computable`, `already_suv`, `requires_manual_review`,
`metadata_incomplete` or `units_unknown`. The rules are conservative: anything
ambiguous, such as a time that could wrap past midnight, goes to manual review.
The inspector only classifies; it does not compute SUV. The full-cohort
pipeline converts PET to SUV with `petct.imaging.suv`, whose rules differ: it
uses `SeriesDate`/`SeriesTime` as the decay reference instead of requiring
`AcquisitionDateTime`, and it does not check `CorrectedImage`. That is why the
inspector sends series to manual review that the pipeline converts. See
[METHOD.md](METHOD.md#full-cohort-pipeline).

**SEG.** Records segment labels and codes, segmentation type and the
frame-to-PET-plane mapping. A segment count is not a lesion count, because one
segment can hold many lesions, and an empty or missing SEG is not treated as a
negative scan.

**QA figures.** For each studied pair, the inspector picks the SEG frame with
the largest mask area and renders CT, PET, mask and overlays. CT overlays are
skipped when CT is on a different grid, since overlaying would need
resampling.

## Privacy

Patient, study, series and SOP identifiers, file paths and free-text fields
(series descriptions, scanner names, segment labels) are replaced with
HMAC-SHA256 tokens before anything is written. The key is random, created on
first run at `<outputs>/.privacy_key`, and never leaves the machine. Study
dates are reported only as present or missing. Pseudonymization is not
anonymization: the images themselves can still identify someone, so none of
the generated reports or figures are committed.

## Reports

Everything lands in `outputs/reports/` (ignored by Git): `dataset_summary.json`,
`dataset_manifest.csv`, `pairing_audit.csv`, `geometry_audit.csv`,
`pet_metadata_audit.csv`, `annotation_audit.csv`, `quality_audit.csv`,
`qa_audit.csv` and `hardware_summary.json`. QA figures go to
`outputs/figures/qa/<run-id>/`.

## Findings on the three-study subset

- All 2,061 objects decoded. No unreadable files, header failures or duplicate
  SOP UIDs.
- Three complete CT/PT/SEG groups. In every study CT and PET share a frame of
  reference but sit on different grids, so resampling is required.
- Each SEG is a single binary segment labelled `Tumor lesions` (SCT 108369006,
  Neoplasm). The three SEGs encode 194, 30 and 34 frames, each matched to a PET
  plane. SEG objects store only the planes that contain a lesion; see the
  annotation policy in [METHOD.md](METHOD.md).
- All three PET series are in BQML and were classified `requires_manual_review`
  because the timing metadata cannot be resolved unambiguously under the
  inspector's strict rules, so the smoke run computed no SUV. The later
  full-cohort pipeline converts these series with `petct.imaging.suv`. One
  radionuclide code uses an SRT value under an SCT scheme label. It is
  reported as found, not corrected.
- The first real SEG exposed a bug: a reference to the retired Detached Study
  Management SOP class was being counted as a missing image. It is now recorded
  as a study reference
  ([DICOM CP-1245](https://dicom.nema.org/medical/dicom/Final/cp1245_ft.pdf)),
  with regression tests for matching and mismatching studies.
