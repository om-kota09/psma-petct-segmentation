# Radiomics feasibility assessment

Assessment completed; extraction is deferred. No PyRadiomics feature values were
computed and no radiomics dependency was installed. The condition was to add extraction only if scientifically reasonable.

## Decision and evidence

The available core predictions are explicitly unvalidated technical smoke masks.
The volume measurements found roughly 91, 96 and 206 litres of predicted foreground for PET,
CT and PET+CT respectively. Their voxel precision is extremely poor, and the
PET+CT output is one large merged component. These are unsuitable tumor ROIs for
biological interpretation. The existing volume measurements remain available as
failure diagnostics; they are not relabeled radiomic features.

Shape features do not require SUV, but still require meaningful ROIs to support
tumor interpretations. Intensity and texture features additionally require a
justified intensity/discretization protocol. PET timing and quantitative scaling
remain unvalidated; CT tumor alignment and ROI review are also incomplete. Lack
of SUV alone does not prohibit every possible radiomics analysis. The decision
here rests on the combined ROI and protocol limitations of this experiment.

PyRadiomics documents [shape features as independent of gray-level intensity](https://pyradiomics.readthedocs.io/en/stable/features.html)
and [minimum ROI dimensions, geometry checks and extraction settings](https://github.com/AIM-Harvard/pyradiomics/blob/master/docs/customization.rst).
No arbitrary feature count, texture bins or extraction settings were selected.

## Reproducible outputs

```powershell
.venv\Scripts\python.exe -m petct.evaluation.radiomics_readiness
```

The command cross-checks measured patient/model prediction hashes against core-experiment
comparisons and requires complete, unique coverage. It accepts only the current
unvalidated smoke scope; a future reviewed cohort requires a new assessment.
Existing differing reports are preserved.

- `outputs/reports/radiomic_features.csv`: three status rows, one per core
  study/model prediction, each explicitly marked `deferred_no_features_extracted`.
  This is a feasibility manifest, not a feature matrix. Feature count is zero and
  feature names are an empty list. It must not be used as an ML feature table.
- `outputs/reports/radiomics_readiness.json`: source report SHA-256 hashes,
  `pyradiomics_executed: false`, zero extracted values, no extraction settings,
  and prerequisites for a future extraction implementation.

Both files remain ignored. No synthetic or reference-mask feature extraction is
substituted for the requested predicted-mask analysis.

## Required before extraction

1. Obtain and review scientifically meaningful tumor ROIs with adequate dimensions.
2. Specify image units and modality-specific discretization; resolve PET scaling
   before any SUV-based features, and verify CT/PET alignment where applicable.
3. Freeze geometry/resampling, feature names/classes and compatible software versions.
4. Validate extraction with known synthetic or phantom inputs, then define an
   appropriately sized study and reproducibility analysis.

Four focused tests passed: explicit zero-feature deferral, stale-hash rejection,
duplicate/incomplete evidence rejection, and changed-scope rejection. The actual
three-model assessment ran successfully; repeat execution preserves identical
reports. Lint and formatting passed. The prior 185-test suite was not rerun for
this isolated assessment module. Feature extraction remains deferred.
