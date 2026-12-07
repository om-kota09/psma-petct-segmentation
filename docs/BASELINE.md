# Completed native-PET subset baseline

For the three-patient technical subset, the annotation policy
was investigated, native masks independently reconstructed, a fixed baseline
executed, and all six requested metrics calculated on the frozen test study.
This is not a generalizable research benchmark.

## Resolved annotation policy

[TCIA's collection protocol](https://www.cancerimagingarchive.net/collection/psma-pet-ct-lesions/)
states that the PSMA-avid tumor lesions were manually annotated throughout the
studies. Local review of all three Version 2 SEG objects found one manual binary
segment labeled `Tumor lesions`, with SCT code 108369006 (`Neoplasm`).
[Highdicom's SEG documentation](https://highdicom.readthedocs.io/en/latest/seg.html)
explains that empty planes can be omitted in sparse SEG encoding.

For this explicitly selected TCIA protocol, omitted planes are reconstructed as
zero tumor label. This is a dataset-specific inference from the annotation
protocol, not a general rule for unknown SEG files and not proof that no occult
disease exists. The CLI requires an explicit protocol switch and rejects other
segment semantics. It verifies frozen patient/study/series identities and complete
pairing before reconstruction. The independent reader confirms conversion
agreement; the collection protocol provides the completeness assumption.

All masks matched highdicom 0.28.1's source-instance reconstruction exactly:

| Partition | Native PET planes | Encoded SEG planes | Native foreground voxels |
| --- | ---: | ---: | ---: |
| Train | 299 | 30 | 600 |
| Validation | 381 | 194 | 11219 |
| Test | 440 | 34 | 178 |

Train and validation undergo mask-conversion audits only. Scores are computed
only for the frozen test case. Earlier preprocessing outputs retain their
conservative validity maps; they were not silently rewritten or promoted to
training-ready status. CT anatomical registration is not needed for this native
PET-only comparison. Full PET/CT alignment remains a separate future training gate.

## Native-grid protocol and lesion matching

The prediction is PET intensity at least the full native volume's 99th percentile.
That percentile is computed from image values only, without label access or test
threshold search. No smoothing, lesion-size filter, CT crop or physiological-organ
exclusion is applied. All native PET voxels are scored against the reconstructed
reference. This differs from the earlier partial-region, resampled test below;
the scores are not an improvement comparison between two tuned thresholds.

Lesions are operationally defined as 26-connected binary components, with no
minimum-size exclusion. Maximum-cardinality one-to-one matching requires at least
one overlapping voxel. A merged prediction can match only one reference; split
predictions create unmatched false-positive components. Detection sensitivity is
matched references / reference components; false positives per scan is the number
of unmatched predicted components. These are reproducible component metrics,
not independently adjudicated clinical lesion identities. Any-overlap matching
is lenient, and tiny components are counted. Empty-reference sensitivity is null.

## Native test results

| Metric | Observed value |
| --- | ---: |
| Dice | 0.00148528 |
| IoU | 0.00074319 |
| Precision | 0.00074339 |
| Recall | 0.73595506 |
| Component-based lesion sensitivity | 4 / 6 = 0.666667 |
| False-positive components per scan | 240 |

The prediction contains 244 components; 4 match reference components and 2
reference components are missed. Voxel counts are TP 131, FP 176089, FN 47,
TN 17423733, over 17600000 voxels. PET grid: 200×200×440, spacing
4.07283×4.07283×2 mm. Poor precision and the high false-positive count demonstrate
the limitations of global uptake thresholding. No SUV is calculated.

Later ML comparisons must use this same frozen case, native reference grid and
component protocol, mapping model outputs back to that grid before scoring.
A credible study still requires a larger, independently held-out cohort. The
current test case has been used during tooling development and is not pristine.

## Reproduce the full audit

Use Python 3.12 on Windows for available JPEG-LS wheels. The local audit environment
is `outputs/audit_env`; all its files are ignored. The main Python 3.14 environment
does not need the optional independent reader. Both environments pass `pip check`.

```powershell
python -m pip install -r requirements-audit.lock.txt
python -m pip install -e .
python -m petct.evaluation.native_baseline --dataset-root C:/path/to/subset/dicom --tcia-v2-complete-tumor-protocol --audit-highdicom
```

For a less strictly pinned installation use `pip install -e ".[audit]"`. The
independent audit uses `assert_missing_frames_are_empty=True` only under the
explicit collection policy; source ordering is by physical PET plane position.
The report `outputs/reports/baseline_native.json` stores source/reference/prediction
hashes, matching rules and counts. It cannot be replaced by different results.
Whole-volume coronal and sagittal projection QA is generated under
`outputs/figures/baseline_native/`. Projection QA is a technical overview, not
a clinical re-annotation or a full PET/CT registration assessment.

New tests verify exact/empty/missed objects, 26-connectivity, split/merge handling,
maximum matching that reassigns an earlier match, and rejection of non-reviewed
SEG semantics. All 138 tests passed in the Python 3.12 audit environment (19.71 s);
Ruff lint/format and both environments' dependency checks passed. The full native
audit reproduced the previously saved report exactly in that environment.
Reviewed the coronal and sagittal projection figure: the prediction includes
extensive uptake outside the reference, consistent with the measured false
positives. This is a technical visual check, not clinical adjudication.
Historical validation and the initial partial evaluation follow.

## Historical partial evaluation (superseded as the primary baseline)

The remainder records the earlier conservative partial-label experiment. Its
unavailable lesion metrics are retained as historical evidence, not the current
baseline result. Use the native results above for future comparisons.

## Scientific feasibility decision

PSMA uptake also occurs in normal tissues. An intensity threshold alone cannot
reliably distinguish all lesions from physiological uptake. The
[joint EANM/SNMMI procedure guideline](https://pmc.ncbi.nlm.nih.gov/articles/10027805/)
describes physiological distributions and interpretation pitfalls. A
[threshold segmentation study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8773894/)
examines thresholds relative to uptake maxima within already identified lesions;
that is not evidence that a global threshold detects lesions across a scan.

For this repository, the inference is that a global threshold is useful as a
deliberately weak technical comparator, but is not yet a scientifically validated
lesion detector. The subset's PET is recorded in BQML with unresolved SUV metadata;
an absolute SUV threshold is therefore inappropriate here.

## Fixed protocol

Prediction is `pet_normalized >= 1.0` within image-valid support. Preprocessing defines
that image as nonnegative PET divided by each volume's 99th percentile in joint
image coverage. This is a dimensionless, per-volume rule, not SUV. The threshold
was fixed before the first test score was computed. It is not tuned, optimized
or selected from test-label results. No annotation mask enters prediction.
There is no physiological organ exclusion, lesion-size filtering or CT feature
model. Changes to this protocol must be developed on training/validation data,
not by searching thresholds on this test case.

Run from the repository root in the preprocessing environment:

```powershell
.venv/Scripts/python.exe -m petct.evaluation.baseline --smoke-test
```

The CLI resolves only the frozen test identities, checks the split hash and
preprocessing partition/study, and requires explicit smoke mode. This uses the
same saved test assignment intended for later ML comparisons; it does not create
a new test split. Predictions are computed in memory, and their hashes, source
array hashes, provenance hash and scores are saved in the Git-ignored report
`outputs/reports/baseline_smoke.json`. An identical rerun reuses the report;
different results cannot replace it.

## Observed result and scoring scope

One test study was scored at the preprocessed 4 mm resolution. The score includes
only the intersection of `annotation_valid` and `image_valid`. Unknown voxels
are excluded; treating them as negative would inflate false-positive counts.

| Observed quantity | Value |
| --- | ---: |
| Scored voxels | 265625 |
| True-positive voxels | 2 |
| False-positive voxels | 503 |
| False-negative voxels | 87 |
| True-negative voxels | 265033 |
| Dice | 0.006734 |
| IoU | 0.003378 |
| Precision | 0.003960 |
| Recall | 0.022472 |
| Lesion sensitivity | unavailable |
| False-positive lesions per scan | unavailable |

These are poor partial-region overlap scores, not whole-volume clinical metrics
or a generalizable benchmark. The values are reported without threshold tuning.
False-positive **voxels** are not false-positive lesions. Sparse annotated planes
can split one connected object into many components; counting those as lesions
would be misleading. Whole-scan detection metrics require validated complete
ground truth and a specified component/matching protocol. Their report fields
remain null. Undefined voxel-score denominators also remain null, rather than
being assigned an artificial perfect score.

The test case has now been inspected and scored for pipeline development. A future
credible research evaluation needs a larger, independently fixed held-out cohort;
this three-patient subset remains explicitly a technical smoke cohort.

## Validation

The full suite passed 127 tests before the final CLI regression was added.
The complete baseline test module then passed all 10 tests, including that new
regression. Ruff lint and formatting checks passed. Checks cover hand-calculated
confusion counts, unknown-voxel exclusion, undefined denominators, threshold
boundaries, invalid inputs, test-only access, provenance rejection, explicit
smoke gating and report reproducibility. The real-data rerun reproduced the
saved scores unchanged.

The annotation-policy and matching gaps above were subsequently addressed for
the native-PET technical subset. Do not promote the historical partial scores,
or the current single-case smoke metrics, into generalizable performance claims.
