# MONAI 3D U-Net

Implemented `LesionUNet` using the installed MONAI 1.6.0 `UNet`, with three
spatial dimensions, one residual unit per block and instance normalization.
The implementation supports PET-only, CT-only and combined inputs. It is an
architecture and optimizer wiring stage, not a research training run.

## Tensor contract

`stack_modalities` accepts floating-point tensors shaped B/Z/Y/X and returns
B/C/Z/Y/X. For combined input, channel 0 is PET and channel 1 is CT. Single-mode
models require only their selected modality. Inputs must already be on a shared
physical grid; equal tensor shape alone does not prove spatial alignment.

`forward` returns one **logit** channel, B/1/Z/Y/X. `probabilities` applies sigmoid
and returns the single-channel [0, 1] probability map. Keep logits for numerically
stable future losses; do not apply sigmoid twice. For inference, callers should
use `model.eval()` and `torch.inference_mode()`. These untrained probabilities are
not calibrated diagnostic probabilities.

A U-Net reduces spatial resolution while learning image features, then upsamples
to the original voxel grid. Skip connections carry higher-resolution features
into the decoder, helping it retain local boundaries. Changing PET/CT input
channels changes the first layer; the rest of this architecture stays the same.

## Configuration and reproduction

The standalone strict JSON configuration is `configs/unet_smoke.json`.
`UNetConfig` validates modality, feature channels, strides, patch dimensions,
batch size, epochs, learning rate, optimizer, seed and future loss selection.
It is separate from the earlier project YAML configuration; there is no implicit
configuration merge. Supported optimizers are Adam, AdamW and SGD with their
PyTorch defaults except the explicitly configured learning rate. In particular,
AdamW retains its default weight decay of 0.01. Feature/stride counts must agree,
and patch dimensions must divide by the total downsampling factor while leaving
at least two voxels per axis at the deepest level.

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-model.txt
.venv/Scripts/python.exe -m petct.models.unet --config configs/unet_smoke.json
.venv/Scripts/python.exe -m pytest -q
```

For the exact tested environment, install `requirements.lock.txt` then
`pip install -e .` using Python 3.14.7 on Windows. The independent native-mask audit
environment remains separate. The model tests are optional-dependency tests and
skip when PyTorch/MONAI are absent; none were skipped in this validation.

The smoke CLI deliberately checks **all three modes**, using the same synthetic
PET/CT tensors, batch size and patch dimensions. The configuration's modality
selects a model when constructing `LesionUNet` directly. The CLI executes one
synthetic optimizer step per mode, not the configured number of epochs. Its BCE
gradient check is explicitly separate from the configured `dice`, `dice_bce` or
`tversky` research loss, whose implementation/comparison is covered in [LOSSES.md](LOSSES.md).

Model initialization uses the configured seed without consuming the caller's
CPU RNG state. The smoke run uses deterministic algorithms and two CPU threads.
It saves a versioned-environment report to `outputs/reports/unet_smoke.json` and
refuses to overwrite a different result. No weights or medical images are saved.

## Executed validation

Environment: PyTorch 2.14.0+cpu, MONAI 1.6.0, Python 3.14.7. CUDA availability
returned false. An upstream `torch.jit.interface` deprecation warning appeared
during MONAI import; it did not prevent execution. Dependency checks passed.

| Mode | Input shape | Output shape | Parameters |
| --- | --- | --- | ---: |
| PET | 1×1×32×32×32 | 1×1×32×32×32 | 150118 |
| CT | 1×1×32×32×32 | 1×1×32×32×32 | 150118 |
| PET+CT | 1×2×32×32×32 | 1×1×32×32×32 | 150550 |

All modes produced finite gradients and an actual optimizer parameter update.
Repeated execution reproduced the saved report. These checks use 32-cube patches
to keep CPU validation small; 96-cube training memory and throughput were not
measured. The configured features are [8, 16, 32, 64], strides [2, 2, 2], batch
size 1 and learning rate 0.0001. These are development settings, not tuned results.

The full suite passed **153 tests in 21.33 seconds**. New tests cover channel
order, output dimensions, probability range, finite gradients in all modes,
repeatable initialization without RNG pollution, all three optimizers, invalid
configuration, shape rejection and single-modality input selection. Ruff lint,
format and dependency checks passed.

Full PET/CT alignment review is still outstanding. The
three-patient smoke cohort cannot establish model performance or generalization.
