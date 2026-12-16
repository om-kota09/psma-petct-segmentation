# Reproducing and testing

## Environments

The main environment needs Python 3.11–3.14. Create it and activate it as in
the README's [Running it](../README.md#running-it) (`source .venv/bin/activate`
on macOS or Linux, `.venv\Scripts\Activate.ps1` in PowerShell). Every command
on this page assumes it is active, so the same lines work on all three systems.

```bash
python -m pip install -e ".[model,dev]"
```

The results were produced on Windows with Python 3.14.7, PyTorch 2.14.0 (CPU)
and MONAI 1.6.0. `requirements.lock.txt` pins those exact versions. These are
version pins, not hashes, and the lock has only been checked on that platform.
For the closest match:

```bash
python -m pip install -r requirements.lock.txt
python -m pip install --no-deps -e .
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

On macOS or Linux, use `python3.12 -m venv outputs/audit_env` and
`outputs/audit_env/bin/python` instead. The lock was only checked on Windows.

## Without the dataset

```bash
python -m pytest -q
python scripts/synthetic_demo.py
python -m ruff check .
```

The test suite builds its own small DICOM files and NumPy volumes, so it needs
no downloaded data. CI runs the tests, the linter and a short demo run on
Python 3.11 and 3.13 for every push. The demo is deterministic on a given
platform. To confirm the README's demo table still matches the code, run
`scripts/update_readme_tables.py --check` after a full demo run.

## With the dataset

Get a subset as described in [DATA.md](DATA.md), then:

Set three variables first. In bash or zsh:
`data=path/to/subset; out=outputs/run1; audit=outputs/audit_env/bin/python`.
In PowerShell:
`$data = 'path/to/subset'; $out = 'outputs/run1'; $audit = 'outputs\audit_env\Scripts\python.exe'`.
The lines below then run unchanged in either shell, except that PowerShell
needs `& "$audit"` in place of `"$audit"` on the audit line.

```bash
python scripts/inspect_dataset.py --dataset-root "$data" --output-dir "$out" --max-studies 3 --validate-pixels --qa-studies 3
python -m petct.data.splits --pairing-audit "$out/reports/pairing_audit.csv" --output "$out/splits.json" --seed 42 --ratios 0.34 0.33 0.33 --smoke-test
python -m petct.imaging.preprocess --dataset-root "$data" --outputs "$out" --spacing 4 4 4
"$audit" -m petct.evaluation.native_baseline --dataset-root "$data" --outputs "$out" --tcia-v2-complete-tumor-protocol --audit-highdicom
python -m petct.training.experiment --dataset-root "$data" --outputs "$out" --config configs/core_smoke.yaml --technical-smoke
python -m petct.training.experiment --dataset-root "$data" --outputs "$out" --config configs/core_smoke.yaml --technical-smoke --ablation
```

Look at the inspection report and QA figures before going past the first
step. The protocol flag on the baseline step applies only to this collection
(see [METHOD.md](METHOD.md#10-reference-masks-and-the-threshold-baseline-petctevaluationnative_baseline)),
and the training step refuses to start until that check has passed.
`--technical-smoke` is required because three patients are not a real cohort.

Follow-up analyses on a finished run:

```bash
python -m petct.training.experiment --dataset-root "$data" --outputs "$out" --technical-smoke --resume-experiment --quantify
python -m petct.evaluation.radiomics_readiness --outputs "$out"
python -m petct.training.experiment --dataset-root "$data" --outputs "$out" --technical-smoke --resume-experiment --error-analysis
python scripts/profile_pipeline.py --dataset-root "$data" --outputs "$out"
python scripts/update_readme_tables.py --outputs "$out"
```

Main outputs: `reports/modality_comparison.csv`, `reports/ablation_comparison.csv`,
`reports/baseline_native.json`, `reports/lesion_metrics.csv`,
`reports/patient_metrics.csv`, `training/core_smoke/{pet,ct,pet_ct}/` (with
`best.pt`, `last.pt` and `run.json`), `error_analysis/` and
`profiling/profile.json`.

Most steps refuse to overwrite an existing result that differs from the new
one, so an earlier run cannot be lost by accident. Use a new `--outputs`
folder for a new run.

## Full-cohort run (December 2026)

These commands produced the README's full-cohort numbers. Each one can be
stopped and rerun, and it continues where it left off.

```bash
python scripts/download_tcia_cohort.py --root path/to/psma --fetch-inventory   # about 75 GB
python scripts/run_cohort.py prepare --root path/to/psma --outputs outputs/cohort
python scripts/run_cohort.py train --run unet_petct --epochs 40 --steps 250 --validate-every 5
python scripts/run_cohort.py evaluate --run unet_petct          # thresholds from validation
python scripts/run_cohort.py evaluate --run unet_petct --test   # refuses a second run without --force
python scripts/run_cohort.py train --run unet_pet --modality pet --epochs 40 --steps 250 --validate-every 5
python scripts/run_cohort.py evaluate --run unet_pet
python scripts/run_cohort.py evaluate --run unet_pet --test
python scripts/run_cohort.py postprocess --run unet_petct --threads 4
python scripts/run_cohort.py postprocess --run unet_petct --test --threads 4
python scripts/run_cohort.py locate-fp --run unet_petct --threads 4
python scripts/run_cohort.py dice-scope --run unet_petct --threads 4
```

`prepare` writes `splits.json` (patient-level, seed 42) and records every
excluded study in `prepare_failures.json`. Training on an Intel i7 laptop CPU
took about 4 hours, and the test scoring took about 15 minutes.

The paired comparisons in `summary.json` (PET+CT against the threshold, PET+CT
against PET only, and the filter against no filter) were first computed with
one-off code that was never committed. `scripts/paired_stats.py` now
recomputes them from the per-patient rows that `evaluate --test` and
`postprocess --test` wrote. It resamples patients with replacement (2000
resamples, seed 0), keeping both methods' scores for a patient together.
Nothing is rescored. By default it checks the stored values and exits 1 on any
difference; `--write` updates them. On the December run all 23 fields match.
It checks against the committed December summary, so on a new split it will
report differences; pass `--summary <your copy> --write` to record your own.

### Using the released checkpoint

The [cohort-2026-12 release](https://github.com/om-kota09/psma-petct-segmentation/releases/tag/cohort-2026-12)
has the trained weights (`unet_petct_epoch40.pt`, SHA-256 in
`SHA256SUMS.txt`), the run config, the training history and the validation
tuning. To run it on a single new study, download the `unet_petct_*` files
into one folder and use `petct-predict --model-dir <folder>` (see the README).
Files with release names are checked against pinned SHA-256 digests
(`petct.models.checkpoint`), and every checkpoint in the project loads with
`torch.load(..., weights_only=True)`, so a tampered file cannot run code.

To score it inside the cohort pipeline instead, put the files where `evaluate`
expects them:

```text
outputs/cohort/runs/unet_petct/best.pt                  <- unet_petct_epoch40.pt
outputs/cohort/runs/unet_petct/config.json              <- unet_petct_config.json
outputs/cohort/runs/unet_petct/validation_tuning.json   <- unet_petct_validation_tuning.json
```

With `validation_tuning.json` in place, `evaluate --test` uses the published
thresholds (model 0.4, SUV 4) rather than tuning new ones.

You can't use this to re-score the same 55 test patients independently. The
split comes from HMAC tokens under a private local key (see below), so a new
clone gets a different split, and some of the released model's training
patients will land in your test set. Scores from that setup are optimistic.
For an independent number, retrain from scratch on your own split with the
commands above. The released weights are for running the model, inspecting
it, or fine-tuning.

## Why a fresh clone won't reproduce the exact numbers

The split ranks patients by HMAC tokens, and the HMAC key is random and
created on first run. A new key gives new tokens, which can change which
patient lands in which partition, even with seed 42. Exact repetition needs the
original key, frozen split, data manifest and code revision, and none of those
are published. The full-cohort patch sampler also mixes the wall-clock time
into its seed, and RNG state is not checkpointed, so even the same key, split
and code would not draw the same training patches. Checkpoints from the
small-run engine (`petct.training.engine`) also
store source-file hashes, so they only resume under the code that created
them. Full-cohort runs (`scripts/run_cohort.py train`) resume from `last.pt`
when the training settings match. Only `--workers` and `--threads` may change
between a run and its resume.

## Test coverage

277 tests, all of which run without the dataset.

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
| Full cohort | `test_cohort.py`, `test_cohort_helpers.py`, `test_postprocess.py`, `test_fp_regions.py` | SUV decay and refusal of untrustworthy headers, single-modality (PET-only, CT-only) inputs, resume settings, radiomics on an analytic sphere, ICC and Spearman agreement, missed patients counted as Dice 0, one complete study per patient, patient-level pseudonymous split, body crop, false-positive component filter and its selection rule, lung landmarks and false-positive bands on a CT phantom |
| Paired statistics | `test_paired_stats.py` | bootstrap matches a hand-rolled patient resample, pairing by patient not row order, refusal of mismatched patient sets, `paired_stats.py` write/check round trip on a synthetic run |

The suite has not been run with CUDA or mixed precision; it only checks that
mixed precision is refused on CPU. It also has no line-coverage measurement.
