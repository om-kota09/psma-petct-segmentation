# Model card: U-Net PET+CT, cohort-2026-12

A 3D U-Net that outlines PSMA-avid lesions on whole-body PSMA PET/CT. The
weights are attached to the
[cohort-2026-12 release](https://github.com/om-kota09/psma-petct-segmentation/releases/tag/cohort-2026-12)
as `unet_petct_epoch40.pt`.

**Research use only. Not for clinical use.** This is a personal research
project. It has not been validated for diagnosis, staging or treatment
decisions.

## At a glance

| | |
|---|---|
| Task | Binary voxel segmentation of PSMA-avid tumour lesions |
| Input | Body-weight SUV PET and CT of the same study |
| Output | One logit per voxel; lesions are its 26-connected components |
| Architecture | MONAI 3D U-Net, channels 16–256, strides 2, one residual unit per level, instance norm |
| Training data | TCIA PSMA-PET-CT-Lesions v2 (CC BY 4.0), 252 training patients |
| Selection | Checkpoint, threshold and filter chosen on 56 validation patients |
| Evaluation | 55 test patients, scored once |
| Operating point | Probability ≥ 0.4, then drop components with SUVmax < 3 |
| Checkpoint | Epoch 40, SHA-256 `26c5d9d5…6e2e52` (full digest in `petct.models.checkpoint`) |

## Input contract

The released code applies all of this; it is listed so the model can be
reproduced or ported.

1. PET converted to body-weight SUV from the DICOM dose, weight and timing
   tags (`petct.imaging.suv`). Headers that do not allow a trustworthy
   conversion are refused, not guessed.
2. PET and CT resampled onto a 4 mm isotropic grid in physical space (linear
   interpolation), then cropped to the body (CT > −500 HU, plus 4 voxels).
3. Network inputs: SUV / 10 clipped at SUV 50, and CT HU clipped to
   [−1000, 1000] and mapped to [0, 1]. Channel order is PET, then CT.
4. Sliding-window inference over 64³ windows with 25% overlap and Gaussian
   blending. The probability map is resampled linearly back onto the native
   PET grid and thresholded there.

## Results on the held-out test set

55 patients, 49 with lesions. Dice is the mean over patients with lesions,
with a patient-level bootstrap 95% CI. It is scored only on the PET planes the
reference SEG encodes, which for patients with lesions are the lesion-bearing
planes; see [What the Dice covers](../README.md#test-results).

| Method | Dice (95% CI) | Lesions detected | FP components / patient |
|---|---:|---:|---:|
| SUV ≥ 4 threshold | 0.28 (0.21–0.35) | 71.6% | 93.8 |
| U-Net, PET only | 0.49 (0.42–0.56) | 62.2% | 34.0 |
| U-Net, PET+CT | 0.53 (0.45–0.59) | 73.0% | 37.7 |
| U-Net, PET+CT + SUVmax ≥ 3 filter | 0.53 (0.46–0.60) | 71.4% | 27.4 |

On the 53 validation patients with lesions, whole-volume Dice is 0.44 for the
PET+CT model (0.60 on the lesion planes), and 0.45 with the filter. Whole-volume
Dice is the usual definition in published work, so compare with that scale.

## Known failure modes

- **False positives in normal PSMA uptake.** The model leaves about 27
  false-positive components per test patient even with the filter. On
  validation, about three quarters of them sit below the lungs, where PSMA
  tracer collects normally in the kidneys, ureters, bladder, bowel, liver and
  spleen. Every predicted component needs review against normal biodistribution.
- **Whole-body burden is overestimated.** Median predicted total tumour volume
  on test is 51 mL against 12 mL in the reference.
- **Small lesions.** Resampling to 4 mm can shrink or remove lesions of a few
  voxels.
- **Training supervision.** The loss saw only the PET planes the reference SEG
  encodes. In patients with lesions, planes without a lesion were never used as
  background, which may explain part of the false positives.

## Limitations

- One training seed and one architecture, trained on a laptop CPU for 40
  epochs; validation Dice was still rising slightly.
- One public collection. Scanners, tracers and protocols outside it are
  untested.
- The CT gain over PET alone (+0.03 Dice, 95% CI −0.01 to 0.08) is not
  established.
- The split depends on a random local HMAC key, so the exact patients in each
  partition cannot be reproduced from the repository alone.

## Provenance

- Training, selection and scoring code: `scripts/run_cohort.py`,
  `petct.training.streaming`, `petct.evaluation.cohort_eval`.
- Aggregate results: [results/cohort_2026_12/summary.json](../results/cohort_2026_12/summary.json).
- Full method: [METHOD.md](METHOD.md). Reproduction notes:
  [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
- Data: Jeblick K, Schachtner B, Mittermeier A, et al. *A whole-body
  PSMA-PET/CT dataset with manually annotated tumor lesions* (Version 2)
  [dataset]. The Cancer Imaging Archive, 2026.
  https://doi.org/10.7937/R7EP-3X37 (CC BY 4.0).
