# Dataset inspection

**Status: the prepared three-study subset is now downloaded; bounded real-data smoke validation is complete.** The download contains 2,061 DICOM objects in nine CT/PT/SEG series, totaling 606,702,898 bytes. All archive CRCs, object counts, series/study/patient identities and raw byte totals were checked against the selected remote inventory. Synthetic test results remain separate from real-data findings. See REAL_DATA_VALIDATION.md for the final bounded inspection evidence.

## Source and local statistics are separate
Target: [TCIA PSMA-PET-CT-Lesions, Version 2](https://www.cancerimagingarchive.net/collection/psma-pet-ct-lesions/), DOI [10.7937/R7EP-3X37](https://doi.org/10.7937/R7EP-3X37). TCIA publishes 378 patients, 597 studies, 1,791 series and 117.08 GB; Version 2 is dated 2026-02-26. These are **published source totals**, never local discovery counts. TCIA lists CT/PT/SEG DICOM, an acquisition-details TSV, a CC BY 4.0 license and required attribution. Version 2 corrects segmentations in five studies across three patients. Obtain the current Version 2 data rather than mixing versions.

The actual local summary lives in outputs/reports/dataset_summary.json. A missing root yields `dataset_not_configured` with zero inspected files; it does not establish that the source dataset is empty. A provided nonexistent directory fails with exit code 2. No automatic download exists.

## Smallest useful initial download
Use the collection's **Version 2 Search** access point and the [TCIA selected-cart download workflow](https://wiki.cancerimagingarchive.net/display/NBIA/Downloading%2BTCIA%2BImages). Select **three complete studies from three different patients**, keeping **every instance of each selected PT, CT and SEG series**; do not select only a few slices. Keep the entire SEG object, including all segments and frames. Review the cart to ensure each selected study contains all three modalities, then export that selected cart as a `.tcia` manifest and open it with the TCIA/NBIA Data Retriever. Inspect its reported size before starting. Do not choose Download Query for the entire collection.

Also obtain the small image-acquisition TSV linked on the collection page, preserve the selected manifest and dataset citation/license outside Git, and record that these came from Version 2. If portal metadata allows, include both 18F and 68Ga and differing scanners. This is a diagnostic selection recommendation, not a claim about any particular undownloaded case. Start with the available complete studies if tracer labels cannot be confirmed. Later expand to at most five initial studies to cover a known negative case and an additional geometry/scanner case; do not infer negativity from absent SEG. No patient/series IDs or subset download size have been invented. The selected manifest becomes the exact reproducible subset specification.

Suggested local location: `D:\datasets\PSMA-PET-CT-Lesions-v2` if D: exists, or another external-to-repository folder. Only C: was observed on this machine; choose a real drive. Do not store raw medical data in the repository even though common data paths are ignored.

## Installation and commands
From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-inspection.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

For a fresh environment, first run `python -m venv .venv`. The tested environment is Windows/Python 3.14.7; requirements.lock.txt records exact installed versions. To reproduce it, install that snapshot followed by `pip install --no-deps -e .`. Other OS/Python combinations and compressed-pixel plugins need their own verification. PyTorch is not required for inspection.

With no dataset, generate the honest empty-state and actual hardware reports:

```powershell
.\.venv\Scripts\python.exe scripts/inspect_dataset.py --config configs/default.yaml --metadata-only
```

After downloading, replace the example root with the actual folder:

```powershell
.\.venv\Scripts\python.exe scripts/inspect_dataset.py --dataset-root "C:\datasets\PSMA-PET-CT-Lesions-v2" --max-studies 3 --validate-pixels --qa-studies 3
```

Full metadata audit of the local download (not of undownloaded TCIA data):

```powershell
.\.venv\Scripts\python.exe scripts/inspect_dataset.py --dataset-root "C:\datasets\PSMA-PET-CT-Lesions-v2" --metadata-only
```

To decode and validate every local pixel frame, replace `--metadata-only` with `--validate-pixels`; add `--qa-studies 5` for up to five eligible figures. `--metadata-only` cannot be combined with pixel validation or QA. Default operation is metadata-only. `petct-inspect` is the equivalent installed command.

Root precedence is CLI `--dataset-root`, then environment `PETCT_DATASET_ROOT`, then YAML `data.root`. CLI/environment paths are relative to the working directory; YAML paths are relative to the YAML file. Put machine-specific YAML in ignored `configs/local.yaml`. `--output-dir` overrides YAML outputs_dir. Raw root and output directory must be separate; the tool rejects outputs inside the raw root.

**Limit semantics:** `--max-studies` limits detailed audits/pixel decoding/QA after a complete header inventory. It does not stop the recursive header scan. This avoids truncating a series when files from studies are interleaved. The subset is deterministic for the persisted pseudonym key. Counts explicitly distinguish all discovered objects/studies from the audited subset. For a fast first run, point the tool at the small download itself.

## DICOM discovery and relationships
A patient can have several studies (visits); a study contains imaging series; a series contains SOP instances (files), which may themselves have multiple frames. These are different counting units.

Discovery recursively reads DICOM headers, including extensionless files. Modality and PatientID/StudyInstanceUID/SeriesInstanceUID/SOPInstanceUID organize objects; filenames do not determine modality. A guarded no-preamble fallback requires DICOM identity. Non-DICOM/unrecognized files are reported separately from header failures. Counts include unreadable files and source bytes. Duplicate SOP UIDs and inconsistent study/series ownership are flagged, not silently deduplicated. Files and symlinks are never modified; symbolic links are skipped.

Metadata includes dimensions, physical orientation/origin/spacing, slice thickness/spacing, frame of reference, series descriptions, study dates, manufacturer/model, PET nuclear metadata and SEG segments/references. Enhanced shared/per-frame groups override top-level geometry. Header reading stops before PixelData, so metadata-only audit is not a pixel-integrity guarantee. Optional decoding streams frames and reports missing decoders, shape/frame-count errors and invalid binary masks. Missing decoder support is not reported as proven corruption.

Pairing uses direct SEG series and SOP references first, then same-study candidates, and unique frame-of-reference/geometry evidence for otherwise ambiguous candidates. Cross-patient/study references, unavailable targets, references to a SOP outside the declared series, invalid frame numbers, and inconsistent metadata prevent a clean complete status. Remaining multiplicity is explicitly ambiguous. `complete` means an unambiguous metadata candidate group, not clinical alignment or readiness for training. Every issue is retained even when the summary chooses one primary status.

## Geometry meaning and limits
DICOM coordinates map voxel indices to patient-space millimetres. Matching dimensions alone cannot establish matching locations. PixelSpacing is [row spacing, column spacing], so report x spacing uses the second value and y uses the first.

Audit orientation, origins, actual projected slice positions, voxel-center coverage, dimensions, physical frame identity, irregular/missing-slice evidence, repeated positions and in-plane drift. Position tolerance is 0.1 mm, spacing tolerance 0.01 mm, and direction tolerance 1e-4. These are explicit audit tolerances, not registration tolerances selected from this dataset. SliceThickness is not substituted for measured slice spacing. A single slice cannot establish interslice spacing. Missing end slices or uniformly missing every other slice may be undetectable without an expected inventory.

Statuses include `same_grid`, `compatible_frame_different_grid`, `requires_resampling`, `mismatched`, and `ambiguous`. Sparse SEG coverage uses actual frame positions, not inferred full-volume depth. Different orientations in one physical frame are flagged for later resampling/review; their anatomical overlap is not established. Same-grid metadata can still contain motion or registration errors. SEG may legally use different geometry from its referenced images; `source_frame_geometry_differs` means native-grid overlay is unsafe, not necessarily invalid DICOM.

## PET metadata and SUV readiness
Inspect Units, SUVType, RescaleSlope/Intercept, DecayCorrection, CorrectedImage, PatientWeight, radiopharmaceutical name/dose/half-life/start times, radionuclide codes, acquisition/series/study times, frame duration, decay factor and dose calibration factor. Preserve raw values only transiently in the extractor. Reports expose numeric values and presence/consistency indicators while suppressing identifying dates/times and free text.

Readiness statuses are `units_unknown`, `metadata_incomplete`, `requires_manual_review`, `already_suv`, or `suvbw_computable`. GML alone does not identify the normalization; explicit BW is required for the already-SUVbw path. BQML candidate readiness requires positive weight/dose/half-life/scale, intercept, full supported datetimes with plausible ordering, START decay correction and ATTN/DECY indicators. Vendor conventions, acquisition reference times and scaling still need real-data review. Midnight ambiguity, private scaling and enhanced PET quantitative encoding default to review. **No SUV values, SUVmax or SUVmean are computed.** See the [DICOM PET information module](https://dicom.nema.org/medical/dicom/2016d/output/chtml/part03/sect_C.8.9.html). Radionuclide normalization uses verified SRT/SCT codes for 18F and 68Ga, never filenames or assumed tracer labels.

## SEG audit and visual QA
Segment counts describe DICOM segments, not necessarily lesion instances. Record segment numbers/label tokens, segmentation type, source series and SOP/frame mapping, verified native-grid frame counts and optional nonzero-pixel observations. One segment may merge many lesions. Neither primary-versus-metastatic meaning nor a clinical negative is inferred from label counts, all-zero masks, or absent SEG. Multiple semantic classes versus separate lesion instances requires the annotation protocol and actual reviewed codes/labels.

QA supports binary SEG with a uniquely verified PET plane and an eligible CT series. Choose the SEG frame with greatest nonzero area (first frame on ties), apply only explicitly recorded DICOM linear display scaling, and render CT, PET, mask and two overlay panels. Intensity display uses 1st/99th percentiles; this is a display choice, not preprocessing. Only equal native grids permit overlays. Different CT resolution yields a nearest parallel diagnostic plane and a clearly withheld CT overlay. Nonparallel CT, ambiguous references and unsupported SEG types are recorded as skipped/failed rather than resampled. Original spacing and arrays remain untouched. These five panels are a quick review aid, not a complete registration or annotation audit. A diagnostic CT plane may not cover the lesion; inspect full coverage in an approved local viewer.

## Outputs and privacy contract
Generated output is ignored by Git. Under outputs/reports:

- hardware_summary.json: runtime OS/CPU/RAM/GPU/CUDA/disk evidence; unavailable values are null.
- dataset_manifest.csv: one row per metadata series group, with lists for instance paths and reference relationships. Multiple SEG objects retain per-object segment counts.
- pairing_audit.csv: selected candidate series, status, all issues and evidence.
- pet_metadata_audit.csv: readiness and reason, numeric/presence metadata and per-instance scaling.
- geometry_audit.csv: within-series grids plus pair comparisons and reasons.
- annotation_audit.csv: segment structure, source-frame mappings and optional pixel observations.
- quality_audit.csv: pseudonymous file keys and issue/status codes, including decoding failures.
- qa_audit.csv: created/skipped/failed figure records.
- dataset_summary.json and dataset_summary.csv: local counts, scope, options, source revision/dirty state, dependency versions and inventory fingerprint.

Figures: outputs/figures/qa/<run-id>/. Root reports describe the latest run; figure directories retain separate run IDs. Preserve a report directory with its matching figures for longitudinal comparisons. The inventory fingerprint identifies pseudonymized UIDs/paths, **not a content checksum or guarantee of identical pixel data**.

Patient/study/series/SOP identifiers, source paths and free text are HMAC-tokenized with a random key in ignored outputs/.privacy_key. StudyDate is only reported as present/redacted or missing. The `path` field is a token, not a filesystem locator. Segment labels, scanner names, descriptions and tracer free text are tokenized because arbitrary DICOM text can contain identifiers. Actual labels remain accessible only through the in-memory metadata extraction API during local review. Missing raw PatientID is explicitly flagged and never silently replaced with a filename-based patient identity. Do not publish the key, raw objects or generated artifacts. Pseudonymization is not a guarantee of anonymity; images may contain burned-in text and must be reviewed before any export. No raw identifiers or exception payloads are written to CLI logs.

## Remaining real-data acceptance gate
The three-study subset has now been downloaded and inspected; see REAL_DATA_VALIDATION.md. For a larger cohort, repeat the same checks. Reconcile inventory against the selected manifest; review PET scaling/timing and all SEG semantics/source mappings; visually review geometry and QA including exceptions; verify compressed decoding if relevant. Tooling tests alone are not enough.


Study-management references are audited as study relationships, not image SOP references. This corrects a false missing-image flag exposed by the first real SEG object. See the DICOM clarification: https://dicom.nema.org/medical/dicom/Final/cp1245_ft.pdf . Raw images were not altered.
