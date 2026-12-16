# Model card: PET+CT U-Net (cohort-2026-12)

This is the 3D U-Net I trained to outline PSMA-avid lesions on whole-body
PSMA PET/CT. The weights are `unet_petct_epoch40.pt` on the
[cohort-2026-12 release](https://github.com/om-kota09/psma-petct-segmentation/releases/tag/cohort-2026-12).

On 55 held-out test patients it reaches a Dice of 0.53, against 0.28 for the
usual SUV ≥ 4 threshold, and leaves less than a third as many false-positive
regions per patient (27 vs 94). It still over-calls normal tracer uptake, so
read the failure modes below before relying on it.

> **Research use only.** This is a personal research project. It has not been
> validated for diagnosis, staging or treatment decisions.

## Summary

| Item | Details |
|---|---|
| Task | Voxel-wise segmentation of PSMA-avid tumour lesions (lesion vs. background) |
| Inputs | Body-weight SUV PET and CT from the same study |
| Output | One logit per voxel. Each 26-connected component of the thresholded mask is one lesion. |
| Architecture | MONAI 3D U-Net: channels 16–256, stride 2, one residual unit per level, instance norm |
| Training data | TCIA PSMA-PET-CT-Lesions v2 (CC BY 4.0), 252 training patients |
| Model selection | Checkpoint, threshold and filter chosen on 56 validation patients |
| Evaluation | 55 test patients, scored once |
| Operating point | Probability ≥ 0.4, then drop components with SUVmax < 3 |
| Checkpoint | Epoch 40, SHA-256 `26c5d9d5…6e2e52` (full digest in `petct.models.checkpoint`) |

## What the model expects

The code in this repo does all of this for you. I've written it out so the
model can be reproduced or ported to another pipeline.

1. **SUV conversion.** PET is converted to body-weight SUV from the DICOM dose,
   weight and timing tags (`petct.imaging.suv`). If the headers don't support
   a trustworthy conversion, the study is refused rather than guessed.
2. **Resampling.** PET and CT are resampled onto a 4 mm isotropic grid in
   physical space (linear interpolation), then cropped to the body
   (CT > −500 HU, plus a 4-voxel margin).
3. **Normalisation.** PET is SUV / 10, clipped at SUV 50. CT is clipped to
   [−1000, 1000] HU and mapped to [0, 1]. Channel order is PET, then CT.
4. **Inference.** Sliding 64³ windows with 25% overlap and Gaussian blending.
   The probability map is resampled back onto the native PET grid and
   thresholded there.

## Results on the held-out test set

The test set has 55 patients, 49 of whom have lesions. Dice is the mean over
the patients with lesions, with a patient-level bootstrap 95% CI.

| Method | Dice (95% CI) | Lesions detected | False positives / patient |
|---|---:|---:|---:|
| SUV ≥ 4 threshold | 0.28 (0.21–0.35) | 71.6% | 93.8 |
| U-Net, PET only | 0.49 (0.42–0.56) | 62.2% | 34.0 |
| U-Net, PET+CT | 0.53 (0.45–0.59) | 73.0% | 37.7 |
| **U-Net, PET+CT + SUVmax ≥ 3 filter** | **0.53 (0.46–0.60)** | **71.4%** | **27.4** |

The bold row is the released operating point.

**How to read the Dice.** The reference masks in this dataset only cover the
PET slices that contain a lesion, so the Dice above is scored on those slices
(see [What the Dice covers](../README.md#test-results)). Most published work
scores the whole volume, which also counts false positives everywhere else. I
measured both on validation:

| PET+CT model, 53 validation patients with lesions | Lesion slices | Whole volume |
|---|---:|---:|
| Without filter | 0.60 | 0.44 |
| With SUVmax ≥ 3 filter | 0.59 | 0.45 |

If you're comparing against a paper, use the whole-volume column.

## Known failure modes

- **Normal PSMA uptake gets flagged.** Even with the filter, the model leaves
  about 27 false-positive components per test patient. On validation, roughly
  three quarters of them are below the lungs, where PSMA tracer collects
  normally (kidneys, ureters, bladder, bowel, liver, spleen). Every predicted
  lesion should be checked against normal biodistribution.
- **Total tumour burden is overestimated.** Median predicted total tumour
  volume on test is 51 mL, against 12 mL in the reference.
- **Very small lesions can be lost.** Resampling to 4 mm can shrink or erase
  lesions that are only a few voxels across.
- **Background was undersampled in training.** The loss only saw the slices
  the reference masks cover. For patients with lesions, slices without a lesion
  were never used as background, which probably explains part of the false
  positives. Retraining with those slices included is the obvious next step.

## Limitations

- One architecture and one training seed, trained for 40 epochs on a laptop
  CPU. Validation Dice was still creeping up at the end, so this isn't a
  converged model.
- Trained and tested on a single public collection. Other scanners, tracers
  and protocols are untested.
- Adding CT gives +0.03 Dice over PET alone, but the 95% CI (−0.01 to 0.08)
  crosses zero, so I can't claim CT helps yet.
- The train/validation/test split is keyed on a random local HMAC key, so the
  exact patients in each split can't be rebuilt from the repository alone.

## Provenance

- **Code:** training, selection and scoring live in `scripts/run_cohort.py`,
  `petct.training.streaming` and `petct.evaluation.cohort_eval`.
- **Numbers:** every figure on this page comes from
  [results/cohort_2026_12/summary.json](../results/cohort_2026_12/summary.json).
- **More detail:** [METHOD.md](METHOD.md) for the full method and
  [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for how to rerun it.
- **Data:** Jeblick K, Schachtner B, Mittermeier A, et al. *A whole-body
  PSMA-PET/CT dataset with manually annotated tumor lesions* (Version 2)
  [dataset]. The Cancer Imaging Archive, 2026.
  https://doi.org/10.7937/R7EP-3X37 (CC BY 4.0).
