# Three-study Version 2 validation

Status: real-data smoke inspection completed on the selected three-study subset. This is not full-collection validation and does not establish clinical accuracy or complete anatomical registration.

## Download and integrity evidence
Downloaded the exact nine series in the prepared Version 2 manifest using the official NBIA getImage API. The raw data remain outside the repository. Retained the original ZIP archives, their SHA-256 hashes, and the TCIA license files. ZIP CRCs, all object identities and counts, and byte totals were verified against the saved remote inventory.

- 3 patients, 3 studies, 9 series: 3 CT, 3 PT, 3 SEG.
- 2,061 DICOM objects; 606,702,898 raw bytes.
- 231,078,255 bytes of retained ZIP archives, separate from the raw data.
- Selection: smallest complete study for each of the three patients named in the Version 2 correction notice. This is a technical validation sample, not a representative experimental cohort.

## Executed inspection
Ran the inspection CLI with the ignored local configuration, max-studies 3, full pixel validation and QA for 3 studies. The run ID is 20260911T023852306381Z. Its reports record source commit aa36936 with source_dirty=true because the tested reference fix had not yet been committed. That provenance is retained accurately rather than relabeled after the fact.

Results: 2,061 pixels_valid object records; zero unreadable/non-DICOM files, zero header failures and zero duplicate SOP UIDs. Three complete metadata candidate groups, zero incomplete groups. The nine modality-pair comparisons have compatible physical frames and different overall grids/coverage.

All three SEG objects are BINARY with one segment each. Their 194, 30 and 34 frames (258 total) match referenced PET planes. These are frame counts, not lesion counts. A single segment does not establish whether distinct lesions were merged, nor distinguish primary from metastatic disease. No clinical negative examples were established in this small selection.

Generated and visually reviewed three native-grid QA figures. PET/SEG overlays and corresponding diagnostic CT planes rendered. CT mask overlays were withheld in all three because CT uses a different grid. No resampling or source-data repair was performed. The different PET-versus-SEG volume extents arise from sparse SEG frame coverage; they do not invalidate the individually verified source planes. One slice per study is not a full registration review.

## PET quantitation limitations
All three PT series report BQML. All are classified requires_manual_review because the conservative readiness check cannot establish complete unambiguous datetime metadata. The radionuclide mapper reports other_or_unknown; at least one inspected record uses an SRT-style radionuclide value with an SCT scheme label. Do not silently reinterpret the code or assume a tracer, SUV normalization or injection/acquisition time relationship. No SUV values or quantitative biomarkers were calculated.

## Inspector correction and tests
A ReferencedStudySequence item using the retired Detached Study Management SOP Class was incorrectly counted as a missing image SOP. The extractor now records it as a study reference; cross-study mismatches still fail. Two synthetic regression cases cover matching and mismatching studies. The DICOM clarification is https://dicom.nema.org/medical/dicom/Final/cp1245_ft.pdf . Raw data were not altered to satisfy the inspector.

The full suite passes 67 tests. Lint and formatting checks pass. This extends the earlier synthetic-only validation; it does not validate arbitrary DICOM encodings, the entire collection, training infrastructure or clinical use.

## Local artifacts and rerun
The raw root is in the user's datasets/PSMA-PET-CT-Lesions-v2-subset/dicom folder, outside Git. Ignored configs/local.yaml points to it. Runtime reports are in outputs/reports and reviewed figures in outputs/figures/qa/20260911T023852306381Z. Identifiers/paths in exported audit reports are pseudonymized. No medical images, per-patient records, keys or generated figures are committed.

From the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/inspect_dataset.py --config configs/local.yaml --max-studies 3 --validate-pixels --qa-studies 3
```

Next decisions: establish the intended experimental cohort before splitting; three hand-selected patients are a smoke subset, not a defensible model benchmark. Review PET timing/scaling and annotation semantics against the dataset documentation before quantitative preprocessing.
