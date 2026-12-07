# Conservative training patch augmentation

The patch generator now supports an explicit augmentation-on/off comparison.
This is tooling validation only: no model was trained and no improvement in
segmentation performance is claimed. Preprocessing remains not training-ready
pending annotation semantics and full anatomical alignment review.

Run from the repository root using the preprocessing environment:

```powershell
.venv/Scripts/python.exe -m petct.training.patches --smoke-test --no-augmentation
.venv/Scripts/python.exe -m petct.training.patches --smoke-test --augmentation
```

The first command preserves the unaugmented patch-sampling behavior and writes/reuses
`outputs/reports/patch_sampling.json`; the second uses
`outputs/reports/patch_sampling_augmented.json`. Both use the same training-only
centers, count, patch sizes and sampling seed. No validation or test augmentation
is allowed. Disabled augmentation returns exact independent copies in the API;
the CLI bypasses it entirely. All data-derived outputs stay ignored by Git.

## Configurable transforms

`AugmentationConfig` validates settings strictly; the CLI exposes:

| Setting | Default | Meaning |
| --- | --- | --- |
| `--augmentation` / `--no-augmentation` | off | Enable/disable augmentation |
| `--translation-voxels` | 2 | Maximum integer shift on each z/y/x axis |
| `--intensity-scale` | 0.05 | Uniform multiplicative change within 1 ± setting |
| `--intensity-shift` | 0.02 | Uniform additive change within ± setting |
| `--noise-std` | 0.01 | Gaussian noise standard deviation in normalized units |

These are standalone sampler CLI settings, not a reader of the future training
YAML configuration. Defaults are smoke-test choices, not tuned hyperparameters.
At the current 4 mm spacing, translation of two voxels means at most 8 mm per
axis. Different grid spacings require reconsidering that physical extent.

Spatial translation applies the exact same integer offset to PET, CT, mask,
image validity, annotation validity and loss validity. It pads with zeros and
never wraps image content. No interpolation is needed, so binary masks remain
binary. A shift that removes any encoded foreground or all supervision falls
back to zero translation. The fallback is recorded; it can bias augmentation
near patch edges and is not claimed to preserve the complete background context.

Modality-specific intensity draws modify normalized PET/CT copies only, within
image-valid voxels. CT is clipped to [0, 1], PET to nonnegative values with no
upper clipping. Noise is not asserted to model scanner physics. Unknown
annotation voxels may still provide image context, but retain zero loss weight.
Padding remains zero. Original DICOM and recorded-unit PET volumes are untouched.

The initial set excludes flips, large rotations, arbitrary anatomy deformation
and quantitative SUV perturbations. These need a justified data-specific policy
before introduction. Small translations and intensity perturbations satisfy
the current configurable augmentation stage without implying those additional
transforms are scientifically appropriate for this cohort.

## Reproducibility and validation

Each patch uses its study-derived seed plus patch index with NumPy PCG64.
The report records augmentation settings, seed, actual offset, fallback flag,
per-modality scale/shift/noise settings, resulting patch hash and updated
supervision counts. Repeated runs reproduced both saved reports; changed results
cannot overwrite a frozen report. Reproducibility assumes the recorded software
environment and inputs, rather than guaranteed equivalence across NumPy versions.

The real training-study smoke comparison generated 16 patches in each arm:
eight positive and eight background, all 96×96×96. Centers and source identities
matched across arms. This is an augmentation ablation setup, not a completed
model-performance ablation. Lesion counts remain unknown.

The full suite passed 118 tests. New checks cover synchronized channels, exact
disabled behavior, deterministic draws, no source mutation, binary labels,
invalid-region fill, edge-label protection, no wrapping, partition restrictions,
strict settings and consistent supervision. Lint and format checks passed.
