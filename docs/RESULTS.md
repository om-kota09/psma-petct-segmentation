# Results

Two runs on TCIA PSMA-PET-CT-Lesions v2 are recorded here. The full-cohort run
in December 2026 is the result; the three-patient smoke run before it only
checked that the pipeline worked on real DICOM. The synthetic demo is in the
[README](../README.md#synthetic-demo).

## Full-cohort run (December 2026)

363 usable patients split 252 / 56 / 55 by patient. Thresholds, checkpoint and
filter were chosen on validation, and the 55 test patients were scored once.
Dice is the mean over the 49 test patients with lesions, with a patient-level
bootstrap 95% CI.

| Method | Dice (95% CI) | Lesions detected | FP components / patient |
|---|---:|---:|---:|
| SUV ≥ 4 threshold | 0.28 (0.21–0.35) | 71.6% | 93.8 |
| U-Net, PET only | 0.49 (0.42–0.56) | 62.2% | 34.0 |
| U-Net, PET+CT | 0.53 (0.45–0.59) | 73.0% | 37.7 |
| U-Net, PET+CT + SUVmax ≥ 3 filter | 0.53 (0.46–0.60) | 71.4% | 27.4 |

Paired comparisons on the same patients, recomputed by
`scripts/paired_stats.py` from the stored per-patient results:

| Comparison | Difference (95% CI) | Per patient |
|---|---:|---|
| PET+CT minus threshold, Dice | +0.24 (0.16 to 0.32) | better in 37 of 49 |
| PET+CT minus PET only, Dice | +0.03 (−0.01 to 0.08) | better in 33, worse in 12, 4 ties |
| Filter minus no filter, Dice | +0.008 (0.001 to 0.018) | up in 21, down in 8 |
| Filter minus no filter, FP components | −10.3 (−12.6 to −8.3) | fewer in 51 of 55, unchanged in 4 |

The model clearly beats the threshold. The CT gain is not established, since
its interval includes zero. The filter removes about 10 false-positive
components per patient without lowering Dice; in the 6 lesion-free test
patients they fall from 28 to 19. On validation, about three quarters of the
false positives left after the filter sit below the lungs, in the abdomen and
pelvis, where PSMA tracer normally collects. That is a landmark-based
description, not organ-level attribution.

**Scale of the Dice.** The reference masks only cover lesion-bearing PET
slices, so this Dice ignores false positives on other slices. On validation,
whole-volume Dice for the PET+CT model is 0.44 against 0.60 on the lesion
slices. See [What the Dice covers](../README.md#test-results) and the
[model card](MODEL_CARD.md). Radiomics agreement is in the
[README](../README.md#results-on-the-full-cohort-december-2026), and every
number on this page is in
[results/cohort_2026_12/summary.json](../results/cohort_2026_12/summary.json).

![Validation mean case Dice by epoch for PET+CT and PET only](figures/learning_curves.svg)

*Validation mean case Dice at probability 0.5, scored every 5 epochs, averaged
over the 53 validation patients with lesions. PET+CT reaches 0.58 and PET only
0.52 at epoch 40. Both curves were still rising when training stopped.*

![Validation operating points for model and SUV thresholds](figures/operating_points.svg)

*Validation only: lesions detected against false-positive components per
patient, for model probabilities 0.3–0.7 and fixed SUV thresholds 3–15. The
ringed points are the settings chosen on validation (probability 0.4, SUV 4).
Detection is pooled over lesions and has no confidence interval.*

## Earlier: three-patient smoke run

Before the cohort run, the pipeline was tested on three patients, one each for
training, validation and testing, with tiny U-Nets trained for two CPU epochs.
It showed the code ran end to end on real DICOM and caught a NIfTI origin
rounding bug. As expected at that scale, the networks predicted far too much
foreground (Dice below 0.002) and did worse than a simple threshold. The full
record is kept below for completeness.

<details>
<summary>Smoke run details: setup, tables, error breakdown and timing</summary>

Everything here is a single test patient,
one seed and two epochs of training. It is a check that the pipeline works on
real DICOM, not an estimate of model quality, and it cannot answer whether CT
helps PET.

### Setup

From `configs/core_smoke.yaml`: 32³ patches, 8 per study (4 lesion-centred and
4 background), U-Net channels [4, 8, 16] with strides [2, 2], batch size 1,
AdamW with learning rate 1e-3, masked Dice + BCE, seed 42, 2 epochs on CPU, no
augmentation. The PET, CT and PET+CT models train on the same sampled patches.
Each keeps the checkpoint with the lowest validation loss, and all three picked
epoch 2. Inference and scoring follow [METHOD.md](METHOD.md#9-inference-and-scoring).

The test patient's reconstructed reference mask has 178 voxels on a
200 × 200 × 440 PET grid (4.07 × 4.07 × 2 mm), split into 6 connected
components.

### Modality comparison

| Method | Dice | IoU | Precision | Recall | Lesions detected | FP components |
|---|---:|---:|---:|---:|---:|---:|
| PET threshold (99th pct.) | 0.00149 | 0.00074 | 0.00074 | 0.736 | 4/6 | 240 |
| U-Net, PET | 0.000059 | 0.000030 | 0.000030 | 0.455 | 1/6 | 1091 |
| U-Net, CT | 0.000056 | 0.000028 | 0.000028 | 0.455 | 1/6 | 1332 |
| U-Net, PET+CT | 0.000049 | 0.000025 | 0.000025 | 0.854 | 1/6 | 0 |

The models are poor. Each U-Net labels millions of voxels as lesion when the
reference has 178. The PET+CT model's 0 false-positive components looks good
but is not: its whole prediction is one connected blob, which overlaps all six
lesions but can be matched to only one of them. The threshold baseline does
better than every network here, and it is itself a weak method.

The baseline also has an advantage built into the setup: it runs on native
PET, while the networks see 4 mm resampled inputs. So this is a comparison of
the whole pipeline, not of the architectures alone.

### Ablations (PET+CT)

| Variant | Dice | Precision | Recall |
|---|---:|---:|---:|
| Dice + BCE, no augmentation (control) | 0.000049 | 0.000025 | 0.854 |
| Dice + BCE, augmentation | 0.000050 | 0.000025 | 0.860 |
| Dice only, no augmentation | 0.000056 | 0.000028 | 0.994 |

Every variant still detects 1/6 lesions with 0 false-positive components. The
augmented run applied one fixed transform per training patch, reused every
epoch. The differences are too small to mean anything with one test patient
and one seed. Tversky loss and repeated seeds were not run.

### Where the errors are

| Model | TP voxels | FP voxels | FN voxels | Lesions with no overlap |
|---|---:|---:|---:|---:|
| PET | 81 | 2,738,943 | 97 | 1 |
| CT | 81 | 2,889,380 | 97 | 1 |
| PET+CT | 152 | 6,202,544 | 26 | 0 |

In the error panels, all three models predict large rectangular regions, some
of them outside the body. The smallest reference lesion is a single native
voxel (0.033 mL), and the PET and CT models miss it completely. The largest is
50 voxels (1.66 mL).

Reading these as volumes makes the failure obvious. The predicted foreground
is about 90,870 mL for PET, 95,860 mL for CT and 205,780 mL for PET+CT, against
a true lesion volume of about 6 mL. These measure prediction errors, not tumor
burden, and that is why radiomics extraction was not attempted.

Likely contributors, none of them tested separately yet: two epochs of
training, 8 patches per study, a training patient with only 600 lesion voxels,
lesion-biased validation patches that don't reflect whole-scan behaviour, and a
network with fewer than 10k parameters. These are hypotheses, not findings.

### Timing

One measurement per model on an Intel Core i7-1355U, using 2 PyTorch threads
and no GPU.

| Model | Parameters | Epoch (train + val) | Inference | Mapping to native grid |
|---|---:|---:|---:|---:|
| PET | 8,867 | 0.40–0.42 s | 4.94 s | 0.29 s |
| CT | 8,867 | 0.44 s | 4.73 s | 0.35 s |
| PET+CT | 9,083 | 0.41–0.48 s | 5.25 s | 0.32 s |

Preprocessing the test study took 12.2 s: 9.0 s to load the DICOM and rebuild
the SEG mask, 1.2 s to resample and 2.1 s to write the NIfTI files. Inference
covers 80 windows of 64³ voxels per model.

Profiling also caught a real bug. Writing a grid to NIfTI rounds its origin
slightly, so predictions mapped onto the in-memory grid did not match
predictions mapped onto the reloaded one. The adapter now always reloads the
written grid, and every recorded prediction hash was re-checked afterwards.

### What the models are and are not

Three MONAI 3D U-Nets (PET, CT, PET+CT), trained for two CPU epochs on one
patient. They exist to show that the training, inference and scoring code runs
end to end on real DICOM. They should not be used for anything clinical, for
tumor-burden estimates or for radiomics. The checkpoints are not published.

### What it would take to answer the research question

A proper cohort with an independent test set that has not been looked at, a
real training budget (more patches, more epochs and a larger network, probably
on a GPU), repeated seeds, a review of PET/CT alignment on whole volumes, and
validated SUV conversion. The current test patient has been inspected
repeatedly during development and should not be reused to tune a future
benchmark.

</details>
