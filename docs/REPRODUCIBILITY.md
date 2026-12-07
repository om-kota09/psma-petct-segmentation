# Reproducing and testing

## Environments

The main environment needs Python 3.11–3.14:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[model,dev]"
```

The results were produced on Windows with Python 3.14.7, PyTorch 2.14.0 (CPU)
and MONAI 1.6.0. `requirements.lock.txt` pins those exact versions. These are
version pins, not hashes, and the lock has only been checked on that platform.
For the closest match:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.venv\Scripts\python.exe -m pip install --no-deps -e .
```

The independent SEG check uses highdicom, and on Windows highdicom's JPEG-LS
dependency only had wheels for Python 3.12. It therefore runs in its own
environment, pinned in `requirements-audit.lock.txt` (or installed loosely
with `pip install -e ".[audit]"`):

```powershell
py -3.12 -m venv outputs/audit_env
outputs\audit_env\Scripts\python.exe -m pip install -r requirements-audit.lock.txt
outputs\audit_env\Scripts\python.exe -m pip install --no-deps -e .
```

## Without the dataset

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe scripts/synthetic_demo.py
.venv\Scripts\python.exe -m ruff check .
```

The test suite builds its own small DICOM files and NumPy volumes, so it needs
no downloaded data. CI runs the tests, the linter and a short demo run on
Python 3.11 and 3.13 for every push. The demo is deterministic on a given
platform. To confirm the README's demo table still matches the code, run
`scripts/update_readme_tables.py --check` after a full demo run.

## With the dataset

Get a subset as described in [DATA.md](DATA.md), then:

```powershell
$data = Read-Host 'Path to the DICOM subset'
$out = 'outputs/run1'
.venv\Scripts\python.exe scripts/inspect_dataset.py --dataset-root $data --output-dir $out --max-studies 3 --validate-pixels --qa-studies 3
.venv\Scripts\python.exe -m petct.data.splits --pairing-audit "$out/reports/pairing_audit.csv" --output "$out/splits.json" --seed 42 --ratios 0.34 0.33 0.33 --smoke-test
.venv\Scripts\python.exe -m petct.imaging.preprocess --dataset-root $data --outputs $out --spacing 4 4 4
outputs\audit_env\Scripts\python.exe -m petct.evaluation.native_baseline --dataset-root $data --outputs $out --tcia-v2-complete-tumor-protocol --audit-highdicom
.venv\Scripts\python.exe -m petct.training.experiment --dataset-root $data --outputs $out --config configs/core_smoke.yaml --technical-smoke
.venv\Scripts\python.exe -m petct.training.experiment --dataset-root $data --outputs $out --config configs/core_smoke.yaml --technical-smoke --ablation
```

Look at the inspection report and QA figures before going past the first
step. The protocol flag on the baseline step applies only to this collection
(see [METHOD.md](METHOD.md#10-reference-masks-and-the-threshold-baseline-petctevaluationnative_baseline)),
and the training step refuses to start until that check has passed.
`--technical-smoke` is required because three patients are not a real cohort.

Follow-up analyses on a finished run:

```powershell
.venv\Scripts\python.exe -m petct.training.experiment --dataset-root $data --outputs $out --technical-smoke --resume-experiment --quantify
.venv\Scripts\python.exe -m petct.evaluation.radiomics_readiness --outputs $out
.venv\Scripts\python.exe -m petct.training.experiment --dataset-root $data --outputs $out --technical-smoke --resume-experiment --error-analysis
.venv\Scripts\python.exe scripts/profile_pipeline.py --dataset-root $data --outputs $out
.venv\Scripts\python.exe scripts/update_readme_tables.py --outputs $out
```

Main outputs: `reports/modality_comparison.csv`, `reports/ablation_comparison.csv`,
`reports/baseline_native.json`, `reports/lesion_metrics.csv`,
`reports/patient_metrics.csv`, `training/core_smoke/{pet,ct,pet_ct}/` (with
`best.pt`, `last.pt` and `run.json`), `error_analysis/` and
`profiling/profile.json`.

Most steps refuse to overwrite an existing result that differs from the new
one, so an earlier run cannot be lost by accident. Use a new `--outputs`
folder for a new run.

## Why a fresh clone won't reproduce the exact numbers

The split ranks patients by HMAC tokens, and the HMAC key is random and
created on first run. A new key gives new tokens, which can change which
patient lands in which partition, even with seed 42. Exact repetition needs the
original key, frozen split, data manifest and code revision, and none of those
are published. Checkpoints also store source-file hashes, so an old checkpoint
will only resume under the code that created it.

## Test coverage

203 tests, all of which run without the dataset.

| Area | Where | What is checked |
|---|---|---|
| Split leakage | `test_splits.py`, `test_experiment.py` | patient, study and series overlap is rejected; frozen splits stay fixed |
| DICOM inspection | `test_inspection.py` | pairing and references, geometry statuses, PET readiness, privacy tokens, missing SEG not treated as negative |
| Resampling | `test_preprocess.py` | physical landmarks preserved, flipped orientation, linear vs nearest-neighbour, partial overlap, grid mismatch detection |
| Patches and augmentation | `test_patches.py`, `test_augmentation.py` | exact ratios, padding, unknown voxels unsupervised, synchronized channels, no wrap-around, determinism |
| Model and losses | `test_unet.py`, `test_losses.py` | channel order, shapes, gradients, hand-computed loss values, zero gradient in invalid regions |
| Training engine | `test_engine.py` | resumed run identical to uninterrupted run, early stopping, rejection of changed data or config |
| Metrics | `test_baseline.py`, `test_lesions.py` | hand-computed confusion counts, null for undefined ratios, 26-connectivity, merges and splits, matching reassignment |
| Measurements | `test_quantitative.py`, `test_error_analysis.py` | analytic volumes on anisotropic and rotated grids, empty masks, slice selection |
| Config | `test_config.py` | unknown fields, duplicate YAML keys and unsafe tags are rejected |
| Demo | `test_synthetic_demo.py` | phantom geometry and an end-to-end mini run |

The suite has not been run with CUDA or mixed precision; it only checks that
mixed precision is refused on CPU. It also has no line-coverage measurement.
