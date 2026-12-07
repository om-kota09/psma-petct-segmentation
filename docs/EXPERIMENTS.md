# Completed three-modality technical smoke comparison

PET-only, CT-only and PET+CT models were trained and scored on the existing
three-patient subset. All runs completed and the requested comparison CSV was
generated. This verifies the experiment pipeline; it does **not** answer whether
multimodal learning improves generalizable lesion segmentation. There is one
patient each in train, validation and test, and only two training epochs.

## Fixed protocol

`configs/core_smoke.yaml` records the shared configuration: 32-cube training
patches, features [4, 8, 16], strides [2, 2], batch size 1, AdamW at 0.001, masked
Dice+BCE, seed 42 and two epochs. Augmentation is off. Each training and validation
study contributes eight fixed patches, with four foreground-centered and four
background patches. These same sampled arrays, targets and loss-validity maps
are reused across modalities. Sampling uses the configured seed. Patch sampling
is with replacement and does not establish eight independent observations.

The only input change is PET, CT, or PET followed by CT. The combined model's
first layer necessarily has additional parameters. The same seed is used for
initialization; it does not imply identical differently shaped weight tensors.
Each model selects its checkpoint by validation loss, not test scores. All three
selected epoch 2. Validation patches use their own partition but are lesion-biased
by design, so validation loss is not an unbiased whole-scan measurement.

The adapter checks frozen split/preprocessing provenance, nonempty disjoint patient
sets and the independent native-mask audit. Source array hashes accompany training
reports. It preserves conservative annotation validity from preprocessing rather
than relabeling unknown pixels. `--technical-smoke` explicitly allows this limited
run while full anatomical review remains outstanding. This does not mark the
preprocessed data `training_ready` or authorize clinical use.

## Native-grid inference and metrics

Only after all training runs finish, the frozen test study is inferred using
MONAI sliding windows: 64-cube windows, batch size 1, 25% overlap and Gaussian
blending of logits. Window size differs from training patch size and is fixed
across modes. Sigmoid probabilities outside joint PET/CT image support are zeroed
for every mode, ensuring identical available image coverage. Linear resampling
maps probabilities onto the native PET grid, followed by threshold 0.5.

Native PET and reference hashes are checked against the native baseline. The full acquired
native grid is scored, including regions outside model image support; predictions
there are zero. The lesion protocol matches the baseline: 26-connected components,
maximum one-to-one matching with any voxel overlap. No size filtering, organ
exclusion, threshold tuning or postprocessing was performed. Hausdorff distance
is explicitly unavailable because the surface-metric implementation is deferred.

## Observed single-test-study results

| Mode | Dice | IoU | Precision | Recall | Component sensitivity | FP components/scan |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PET | 0.00005914 | 0.00002957 | 0.00002957 | 0.455056 | 0.166667 | 1091 |
| CT | 0.00005606 | 0.00002803 | 0.00002803 | 0.455056 | 0.166667 | 1332 |
| PET+CT | 0.00004901 | 0.00002451 | 0.00002451 | 0.853933 | 0.166667 | 0 |

These models are poor lesion segmenters. The PET+CT zero false-positive-component
count is particularly easy to misread: it corresponds to a single merged predicted
component matched to one of six reference components. It does not mean that
foreground voxels are accurate; precision is extremely low. Component-based
detection metrics must be interpreted alongside overlap and voxel precision.
None of these numbers establishes superiority, clinical performance or meaningful
generalization. The threshold baseline also remains a weak smoke comparator.

## Reproduce and inspect

Use the model environment (requirements.lock.txt) and the externally stored DICOM subset:

```powershell
.venv/Scripts/python.exe -m petct.training.experiment --dataset-root C:/path/to/subset/dicom --technical-smoke
```

Outputs:

- `outputs/reports/modality_comparison.csv`: actual native-test scores and hashes.
- `outputs/training/core_smoke/{pet,ct,pet_ct}/`: run records and best/last checkpoints.
- `outputs/training/core_smoke/protocol.json`: configuration, input evidence and results.

A new run refuses an existing experiment directory. `--resume-experiment` resumes
existing model checkpoints, completes missing model runs where no directory has
yet been created, and repeats scoring. Checkpoint configuration/source/data guards
still apply. An identical comparison CSV is reused; differing results cannot
replace it. A partially created directory without a checkpoint requires manual
review before retrying. Do not delete prior runs to hide failed experiments.

The completed experiment was resumed without additional epochs, and native scoring
reproduced the CSV exactly. Reports record the actual parent commit `0b9d45b` with
dirty source and source hashes; the later commit is not retroactively assigned
to the run. All medical data, reports, checkpoints and local environments remain
excluded from Git. Runtime values in model reports cover epoch computation only,
not DICOM reconstruction or inference.

## Validation and remaining research work

The final full suite passed 179 tests in 30.59 seconds. All adapter/engine checks,
including the sampler-seed regression, passed. Lint, formatting and dependency checks passed.
Tests check patient overlap rejection, stale preprocessing rejection, matched
modality channel order, identical targets/validity and deterministic sampling.
The actual completed run exercised whole-volume inference and native-grid scoring.

The smoke comparison is complete; the central research experiment is not yet
adequately powered or trained. Before claiming a research result: define a larger
cohort, complete PET/CT alignment review, establish an adequate training budget,
add streaming/epoch-dependent sampling and research tracking, and preserve an
independent test set. Technical ablations are recorded in [ABLATIONS.md](ABLATIONS.md).

The technical registry now includes threshold-vs-U-Net, augmentation off/on and
Dice-vs-Dice+BCE. Tversky and repeated seeds remain optional future work. Future comparisons must
freeze split, preprocessing, selection and evaluation rules before test scoring.
