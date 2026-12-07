# Testing audit

The complete local suite passed **201 tests in 24.90 seconds**, with zero failures,
errors or skips. JUnit evidence is saved locally at
`outputs/reports/tests.xml` (its suite interval is 24.109 seconds; pytest's
reported overall duration includes additional overhead). No raw dataset is needed
for this suite. Lint, formatting, whitespace and dependency checks also passed.

## Requirement coverage

| Required area | Test files and meaningful checks |
|---|---|
| Patient split leakage | `test_splits.py`, `test_experiment.py`: cross-patient/study/series leakage, duplicate study, frozen splits, train/validation overlap |
| Tensor shapes | `test_unet.py`, `test_experiment.py`: modality channels, output shape, invalid spatial dimensions and channel ordering |
| Binary masks | `test_preprocess.py`, `test_patches.py`, `test_losses.py`, `test_baseline.py`: nonbinary targets and validity rejected |
| PET/CT/mask geometry | `test_inspection.py`, `test_preprocess.py`, `test_patches.py`: references/frame geometry, physical grid mismatches, orientation and coverage |
| Resampling | `test_preprocess.py`: physical landmark preservation, flipped orientation, linear intensity versus nearest-neighbor labels |
| Transforms | `test_augmentation.py`: synchronized channels/labels, no wrap, edge foreground preservation, deterministic seeds, evaluation augmentation rejection |
| Patch sampling | `test_patches.py`, `test_experiment.py`: exact ratio, impossible requests, padding/unknown supervision, deterministic sampling |
| Model forward pass | `test_unet.py`, `test_losses.py`: all modalities, probabilities, gradients, optimizer updates |
| Loss calculations | `test_losses.py`: hand-computed values, masked gradients, padding invariance, empty/invalid supervision, extreme logits |
| Metrics | `test_baseline.py`: hand-calculated confusion scores, unknown voxels, undefined denominators |
| Connected components | `test_lesions.py`: 26-connectivity, merges/splits, false positives, missed targets and maximum matching reassignment |
| Biomarker calculations | `test_quantitative.py`: analytic anisotropic volumes, rotated grid, empty masks, aggregation and unavailable SUV fields; PET readiness in `test_inspection.py` |
| Config loading | `test_config.py`: invalid fields, paths, duplicate YAML keys, unsafe tags and round trips |

Additional tests cover checkpoint resume equivalence, early stopping, stale data
and config rejection, error-slice selection, conservative annotation semantics,
privacy tokens, radiomics deferral and preservation of existing reports.

## Gaps closed by the audit

Nine additional test cases extend the geometry/resampling coverage:

- A CT phantom stored with reversed in-plane axes contains a linear function of
  physical coordinates. Resampled CT and normalized values must equal the
  independently calculated values on the PET grid, with complete coverage.
- Six cases independently perturb origin, spacing or direction for the mask or
  annotation-support image. Equal array dimensions must not bypass grid checks.
- A partially overlapping CT must zero both normalized network inputs outside
  common coverage while leaving recorded-unit PET unchanged.
- A quarter-voxel shift of an analytic step image must produce fractional linear
  intensity while nearest-neighbor segmentation remains binary.

These tests exercise known numerical/physical outcomes; they do not replace
visual alignment review or assert clinical correctness. No production behavior
was changed by this audit and no existing assertions were weakened.

## Run locally

```powershell
.venv\Scripts\python.exe -m pytest -q --junitxml=outputs/reports/tests.xml
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .
.venv\Scripts\python.exe -m pip check
```

The validated environment is the existing local Python 3.14 / CPU PyTorch-MONAI
model environment. Optional-import tests can skip in smaller installations;
inspect skip counts rather than interpreting a partial suite as full validation.
Use the repository's dependency manifests when setting up the intended test stack.

## Limits

This is a requirements-to-tests audit, not a measured line/branch coverage claim.
CUDA/AMP execution is not validated on this CPU host; rejecting CPU AMP is tested.
The separate Python 3.12 highdicom audit was not rerun. Real-data
preprocessing, inference and checkpoint equivalence were exercised during profiling,
not repeated here. Independent real-data geometry review, adequate model training,
SUV conversion and radiomics extraction remain unresolved scientific work.
The transformer probe is a forward feasibility check, not tested training.
