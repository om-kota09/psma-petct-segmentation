# Masked loss functions

Implemented Dice, Dice+BCE and Tversky losses, with a controlled synthetic
comparison and U-Net gradient integration tests. No training experiment or
empirical winner is claimed.

## Contract and formulas

Inputs are logits, binary target and binary validity tensors of identical shape
B/1/Z/Y/X on one device. Supply the sampler's `loss_valid`, which represents joint
image and annotation support. Unknown/padded voxels contribute neither loss nor
gradient. Targets use binary placeholders even where validity is zero; sentinel
labels such as -1 or 255 are rejected.

For each sample, probabilities are sigmoid(logits). Soft TP, FP and FN are summed
only over valid voxels. With smoothing s:

- Dice = 1 - (2 TP + s) / (2 TP + FP + FN + s).
- Dice+BCE = dice_weight × Dice + bce_weight × mean valid-voxel BCE-with-logits.
- Tversky = 1 - (TP + s) / (TP + alpha FP + beta FN + s).

The final reduction is an equal mean over samples that contain supervision.
Samples with zero valid voxels are excluded; a completely unsupervised batch
raises an error. Valid all-background samples remain included. Smoothing keeps
overlap denominators defined, while BCE uses the stable logits formulation.
Accumulation uses float32, including when logits have lower precision; actual
CUDA/mixed-precision training remains untested. Values outside float32 range,
nonfinite logits, nonbinary labels and mismatched shapes/devices are rejected.

## Configuration and class imbalance

`LossConfig` records name, smoothing, Dice/BCE weights and Tversky alpha/beta.
Defaults: s=1e-5; Dice/BCE weights 1 and 1; alpha=0.3, beta=0.7. Alpha weights
false positives and beta weights false negatives, so this Tversky setting weights
missed foreground more strongly. Alpha and beta must be positive and sum to one;
combined loss cannot have both weights zero.

Sparse lesions make unweighted voxel BCE vulnerable to background dominance.
Dice introduces an overlap term, and Tversky exposes the FP/FN tradeoff explicitly.
Pure overlap losses can have very weak gradients for empty-target patches,
particularly with saturated predictions; combining BCE retains a voxel penalty.
The sampler's positive/background balance is complementary to loss design.
No loss can fix invalid supervision or guarantee clinically useful detection.

Connect the model configuration explicitly:

```python
criterion = SegmentationLoss(LossConfig(name=model_config.loss))
loss = criterion(model(inputs), target, loss_valid)
```

The model smoke CLI still uses BCE solely to check model wiring.
The loss integration tests exercise all three configured losses through the
U-Net. The future training loop must record the complete `LossConfig`, not merely
its name, and account for samples excluded due to missing supervision.

## Executed controlled comparison

```powershell
.venv/Scripts/python.exe -m petct.training.losses
```

The report `outputs/reports/loss_comparison.json` contains all configurations,
loss values and gradient checks. Repeated execution reproduced the saved report;
changed results cannot overwrite it. The same target and validity are used for
each loss: 64 foreground voxels among 3584 supervised voxels (1.79% foreground).
Near-correct logits are +5 for foreground and -5 for background; missed-foreground
is -5 everywhere, all-foreground is +5 everywhere, and uncertain is zero everywhere.

| Controlled input | Dice | Dice+BCE | Tversky |
| --- | ---: | ---: | ---: |
| Near-correct | 0.158718 | 0.165434 | 0.103856 |
| Missed foreground | 0.990263 | 1.086264 | 0.991762 |
| All foreground | 0.964916 | 5.882345 | 0.942873 |
| Uncertain | 0.965517 | 1.658664 | 0.945055 |

Raw numbers across different objectives are not a model ranking. Even the
near-correct soft predictions accumulate background probability over many voxels,
so soft overlap loss is appreciable despite correct hard classifications. The
combined loss strongly penalizes the all-foreground case through BCE. The intended
FP/FN weighting of Tversky follows its formula, not a clinical sensitivity claim.

All 170 tests passed in 19.69 seconds; Ruff lint and formatting passed.
All invalid-region gradients were exactly zero. Tests cover hand-calculated
values, padding invariance, unknown-region invariance, empty supervision, valid
background cases, extreme logits, invalid settings and finite model gradients
for each loss. This uses the existing model environment and adds no new
dependency. A fair trained comparison remains future experimental work using
the same splits, initialization policy, training budget and evaluation protocol.
