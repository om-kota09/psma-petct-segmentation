# Reproducibility guide

Run commands from the repository root. Examples use PowerShell and user-supplied
paths; no developer-specific home directory is required. This guide reproduces
the implemented technical workflow, not a validated clinical experiment.

## Environment setup

The tested model environment is Windows, Python 3.14.7, CPU PyTorch 2.14.0 and
MONAI 1.6.0. `requirements.lock.txt` records 37 installed distribution
versions, including optional einops. It contains no local paths. These are version
pins, not wheel hashes or a universal cross-platform lock. The runtime torch
version reports `2.14.0+cpu`; distribution metadata reports `2.14.0`.

For a new clone with Python 3.14 installed:

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.venv\Scripts\python.exe -m pip install --no-deps -e .
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m pytest -q
```

Use Python 3.14.7 for the closest environment match. Do not treat a skipped test
module as validated. The current complete suite has 201 passing tests and no skips.
Fresh-environment installation from the package index was not retested; the snapshot was verified against the installed environment.
For looser portable constraints use `pip install -e ".[model,dev]"`; revalidate versions
and numerical equivalence if they differ.

The independent DICOM SEG reader uses a separate Python 3.12 environment because
its JPEG-LS dependencies required that environment on this Windows host:

```powershell
py -3.12 -m venv outputs/audit_env
outputs\audit_env\Scripts\python.exe -m pip install -r requirements-audit.lock.txt
outputs\audit_env\Scripts\python.exe -m pip install --no-deps -e .
outputs\audit_env\Scripts\python.exe -m pip check
```

That historical audit environment was validated with Python 3.12.14. Keep it
separate from the model environment. Do not overwrite an existing environment
merely to follow these fresh-setup instructions.

## Data and exact-repeat limits

Acquire complete CT/PT/SEG series from PSMA-PET-CT-Lesions Version 2 following
[DATA.md](DATA.md), preserving the selected manifest and source provenance outside
Git. The historical run used three particular studies, not an arbitrary three.
The selected private/local manifest, imaging and model artifacts are not shipped
in this repository. Exact historical scores cannot be promised from a fresh clone
alone. Do not download the entire collection for this smoke workflow.

Inspection creates a random local privacy key at `<outputs>/.privacy_key`. A new
key changes patient/study tokens and can change seeded split membership. Seed 42
alone therefore does not reproduce the historical patient assignment. For an
exact authorized repeat, retain the original key privately alongside the frozen
split, data manifest, preprocessed outputs and provenance. Never commit the key.
A fresh workflow below creates a new experiment and may give different results.

Checkpoints also record engine/model/loss source hashes, data fingerprints, runtime
versions and configuration. Resume requires their agreement. Use the original
compatible code revision to resume historical checkpoints; do not remove guards
to force a mismatched resume. A new scientific study requires a separately frozen
cohort and independent test set; the current case has already been inspected.

## Fresh three-study workflow

Set the dataset path interactively and use an unused output directory. Keep the
medical data outside the repository. The examples set a variable once so no local
path is embedded in code.

```powershell
$datasetRoot = Read-Host 'Path to the complete three-study Version 2 DICOM subset'
$runOutputs = 'outputs/reproduction'
.venv\Scripts\python.exe scripts/inspect_dataset.py --dataset-root "$datasetRoot" --output-dir "$runOutputs" --max-studies 3 --validate-pixels --qa-studies 3
.venv\Scripts\python.exe -m petct.data.splits --pairing-audit "$runOutputs/reports/pairing_audit.csv" --output "$runOutputs/splits.json" --seed 42 --ratios 0.34 0.33 0.33 --smoke-test
.venv\Scripts\python.exe -m petct.imaging.preprocess --dataset-root "$datasetRoot" --outputs "$runOutputs" --spacing 4 4 4
outputs\audit_env\Scripts\python.exe -m petct.evaluation.native_baseline --dataset-root "$datasetRoot" --outputs "$runOutputs" --tcia-v2-complete-tumor-protocol --audit-highdicom
```

Review inspection findings and QA before continuing. The annotation-policy flag
is specific to the reviewed Version 2 tumor protocol; do not apply it to an
unknown collection or unreviewed SEG semantics. Native baseline independent audit
must succeed before the training adapter accepts its reference. The 0.34/0.33/0.33
ratios yield one patient per partition for three eligible patients. The ordinary
0.7/0.15/0.15 defaults intentionally reject this tiny cohort's empty partitions.

Preprocessing retains unknown-annotation validity and records alignment as needing
review. `--technical-smoke` explicitly acknowledges limited technical evaluation;
it does not establish research readiness. The main experiment samples its own
fixed patches and trains/evaluates all three modalities with the same protocol.
There are no standalone `scripts/train.py` or `scripts/evaluate.py` entry points.

```powershell
.venv\Scripts\python.exe -m petct.training.experiment --dataset-root "$datasetRoot" --outputs "$runOutputs" --config configs/core_smoke.yaml --technical-smoke
.venv\Scripts\python.exe -m petct.training.experiment --dataset-root "$datasetRoot" --outputs "$runOutputs" --config configs/core_smoke.yaml --technical-smoke --ablation
```

The core command writes `reports/modality_comparison.csv` and
`training/core_smoke/{pet,ct,pet_ct}/{best.pt,last.pt,run.json}`. The ablation command
writes `reports/ablation_comparison.csv` and `training/ablation_smoke/`.
`best.pt` is selected by validation loss. Append `--resume-experiment` to resume
compatible checkpoints and repeat evaluation; this is not a new training protocol.
Different existing comparison results cannot be overwritten.

## Measurements, error analysis and profiling

These commands operate on completed core runs, preserving prediction hashes:

```powershell
.venv\Scripts\python.exe -m petct.training.experiment --dataset-root "$datasetRoot" --outputs "$runOutputs" --technical-smoke --resume-experiment --quantify
.venv\Scripts\python.exe -m petct.evaluation.radiomics_readiness --outputs "$runOutputs"
.venv\Scripts\python.exe -m petct.training.experiment --dataset-root "$datasetRoot" --outputs "$runOutputs" --technical-smoke --resume-experiment --error-analysis
.venv\Scripts\python.exe scripts/profile_pipeline.py --dataset-root "$datasetRoot" --outputs "$runOutputs"
```

Expected artifacts: `reports/lesion_metrics.csv`, `reports/patient_metrics.csv`,
`reports/radiomic_features.csv` (deferral status only; zero extracted features),
`error_analysis/{report.json,report.md,*.png}` and `profiling/profile.json`.
SUV fields remain unavailable. Error analysis and profiling refuse existing output
directories. Preserve failed/previous attempts rather than deleting evidence.
Read [PERFORMANCE.md](PERFORMANCE.md) for timing boundaries and NIfTI geometry
round-trip requirements. The optional synthetic transformer probe is
separate; see [SECOND_MODEL.md](SECOND_MODEL.md). No transformer was trained.

## Local validation and limitations

The CLI help was checked for split generation, preprocessing, native
baseline, core experiments and profiling. An offline pip dry-run confirms all
37 snapshot pins match the existing installed environment. Lint, formatting and
whitespace checks pass. No medical data was redownloaded, no original experiment
was overwritten, and no full new-environment/data rerun is claimed here.
The last complete suite ran 201 tests. Research reproducibility
still requires cohort access, annotation/geometry review, adequate training and
independent scientific validation.
