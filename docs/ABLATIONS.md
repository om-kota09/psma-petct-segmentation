# Controlled technical ablations

These are completed smoke comparisons on the same three-patient subset (one
training, one validation, one test study), with seed 42. They do not establish
which modality, loss or augmentation policy is better for a research cohort.

## Frozen protocol

Reuse the native threshold baseline ([BASELINE.md](BASELINE.md)) and PET/CT/PET+CT controls from
the core experiment ([EXPERIMENTS.md](EXPERIMENTS.md)). Both additional arms use PET+CT, channels [4,8,16], 32-cube patches,
eight fixed patches per train/validation study (half positive), batch size one,
AdamW at 0.001 and two CPU epochs. The unaugmented Dice+BCE PET+CT run is the
shared control. No test-based parameter or threshold tuning was performed.
The historical conservative annotation-validity maps remain unchanged.

Augmentation-on applies one deterministic transform per training patch, with seeds
42 through 49, reused in each epoch. Translation is at most two voxels per axis;
PET and CT have independent intensity scale ±5%, shift ±0.02 and noise SD 0.01.
All eight transforms ran without translation fallback. This is a fixed augmented
patch experiment, not epoch-varying online augmentation. Validation is never
augmented. The second arm changes only Dice+BCE to Dice loss.

Each arm selects its minimum validation-loss checkpoint (both selected epoch 2).
Loss values across different objectives are not directly comparable. Whole-volume
inference and native mapping use the core-experiment protocol: 64-cube Gaussian windows,
25% overlap, zero probability outside common image coverage, linear probability
resampling to native PET, then threshold 0.5. Native PET and reference hashes must
match the independently audited baseline. Components use 26-connectivity and
maximum one-to-one overlap matching, without organ or size filters.

## Actual native test results

| Run | Dice | Precision | Recall | Lesion sensitivity | FP components |
|---|---:|---:|---:|---:|---:|
| Native PET p99 threshold | 0.00148528 | 0.000743389 | 0.735955 | 4/6 | 240 |
| PET U-Net, Dice+BCE | 0.0000591413 | 0.0000295726 | 0.455056 | 1/6 | 1091 |
| CT U-Net, Dice+BCE | 0.0000560624 | 0.0000280329 | 0.455056 | 1/6 | 1332 |
| PET+CT U-Net, Dice+BCE, augmentation off | 0.0000490095 | 0.0000245055 | 0.853933 | 1/6 | 0 |
| PET+CT U-Net, Dice+BCE, augmentation on | 0.0000497797 | 0.0000248906 | 0.859551 | 1/6 | 0 |
| PET+CT U-Net, Dice, augmentation off | 0.0000557938 | 0.0000278977 | 0.994382 | 1/6 | 0 |

Zero FP components here accompanies a huge merged foreground component and very
poor voxel precision; it is not evidence of accurate segmentation. The threshold
baseline has higher Dice on this one study, but neither method performs well.
The baseline operates on native PET while the U-Nets use resampled common-FOV
inputs, so this is an end-to-end pipeline comparison, not an isolated architecture
ablation. Do not infer augmentation or loss superiority from these tiny changes.
One test patient and one seed provide no meaningful across-patient or across-seed
standard deviation; none is reported. Tversky and repeated seeds were not run.
Hausdorff distance remains deferred until its implementation is validated.

## Reproduction and evidence

```powershell
.venv\Scripts\python.exe -m petct.training.experiment --dataset-root "C:\datasets\PSMA-PET-CT-Lesions-v2-subset\dicom" --technical-smoke --ablation
```

Use the actual external dataset path. Add `--resume-experiment` to resume existing
checkpoints. Existing differing CSV results cannot be overwritten. The adapter
rejects a configuration or train/validation input change relative to the core-experiment
control before training. All source hashes for engine/model/loss and validation
tensor hashes matched the control in the completed runs. Dice-only also matched
the control training tensor hash; augmentation changed that hash as expected.

Local ignored evidence:

- `outputs/reports/baseline_native.json`: native threshold results and independent audit.
- `outputs/reports/modality_comparison.csv`: three existing modality controls.
- `outputs/reports/ablation_comparison.csv`: two new arms, metrics and prediction hashes.
- `outputs/training/ablation_smoke/protocol.json`: frozen protocol and augmentation records.
- `outputs/training/ablation_smoke/{pet_ct_augmented,pet_ct_dice}/`: checkpoints and run records.

Run IDs: augmented `a20c0e4b-cefe-424b-8e82-297578ea6b87`; Dice-only
`51620a25-f7c5-4fa6-83cd-0ff6859d03ab`. Both record actual parent commit `986f6c3`
with dirty source. Reports are not retroactively assigned the subsequent commit.
The full suite passed 180 tests, including control mismatch rejection; lint and
formatting passed. Raw imaging, generated arrays, checkpoints, environments and
secrets stay outside Git.
