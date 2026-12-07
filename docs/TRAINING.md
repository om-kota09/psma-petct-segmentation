# Training infrastructure

The engine now also accepts `real_subset_smoke` with explicit
provenance and disjoint patient partitions through the experiment adapter. The
standalone engine CLI remains synthetic-only. See [EXPERIMENTS.md](EXPERIMENTS.md)
for the completed limited real-data runs; the notes below describe the synthetic engine checks.

Implemented an epoch-based engine with masked losses, validation, early stopping,
best/last checkpoints and deterministic resume. The CLI runs synthetic batches
only. No PET/CT research training or new model-performance claim is introduced.

## Run and resume

Use the model environment:

```powershell
.venv/Scripts/python.exe -m petct.training.engine --config configs/training_smoke.yaml --run-dir outputs/training/my_smoke_run
.venv/Scripts/python.exe -m petct.training.engine --config configs/training_smoke.yaml --run-dir outputs/training/my_smoke_run --resume
```

A new run requires a new directory; existing runs cannot be silently replaced.
Resume reads `last.pt` with PyTorch's restricted `weights_only=True` loader.
Increasing `model.epochs` is allowed; other configuration, input hashes, source
file hashes, PyTorch and MONAI versions must match. A request for fewer epochs
than already completed is rejected. Resuming an early-stopped run does not restart
it. Exact source-byte hashes intentionally reject even source-format changes.

`configs/training_smoke.yaml` uses the strict YAML loader and combines model and
loss settings. Their loss names must agree. Defaults here are two epochs, two
training batches and one separate validation batch, batch size 1, 16-cube patches,
features [4, 8, 16], AdamW at 0.001 and masked Dice+BCE. The synthetic target is
constructed from a random input channel for wiring checks, not a disease model.

## Loop and saved state

Training switches the model to train mode and shuffles the fixed batches with
the seeded PyTorch RNG. Validation uses eval mode and inference mode, without
optimizer updates. Inputs are CPU float32 B/C/Z/Y/X tensors matching the recorded
configuration; the engine moves them to its selected device. Target and validity
use B/1/Z/Y/X. Losses are weighted by the number of supervised samples when
aggregating batches, rather than giving a small final batch excessive weight.
Wholly unsupervised batches fail explicitly through the loss contract.

Validation reports masked loss, micro-Dice and TP/FP/FN voxel counts at logit
threshold zero (probability 0.5). Empty overlap denominators produce null, not a
perfect score. These are patch-level validation metrics, not whole-scan or lesion
metrics. No test-set access is performed by the synthetic CLI.

Early stopping uses validation loss, patience and a minimum improvement delta.
`best.pt` is updated on improvement exceeding that delta; `last.pt` is updated
each completed epoch. Each checkpoint is written to a temporary file then replaced
atomically. State includes model, optimizer, AMP scaler, CPU/CUDA RNG, completed
epoch, best loss, patience counter, stop state and full history. Resume is at epoch
boundaries; a partially completed epoch is rerun from the previous checkpoint.

The atomic `run.json` report records UUID, label, UTC start time, Git commit/dirty
state, source hashes, package versions, complete configuration, data hashes,
training/validation losses, validation metrics, learning rate and elapsed compute
time. `runtime_seconds` sums epoch training/validation time, excluding setup and
checkpoint/report I/O. GPU memory is peak allocated bytes during the current
invocation when CUDA is used, otherwise null. Logs are local JSON; MLflow integration
is not present yet. All run artifacts and environments are ignored by Git.

## Device policy and limits

CPU is the tested default with two threads and deterministic algorithms enabled.
CUDA can be selected explicitly and fails if unavailable. CUDA-only mixed precision
uses autocast and GradScaler; overflowed gradient updates are skipped by the scaler
and counted. Neither CUDA nor AMP execution was validated on this CPU-only host.
Nonfinite losses always fail; nonfinite full-precision gradients fail. A fixed
learning rate is intentional for this small infrastructure check; no evidence yet
justifies an added scheduler.

The current engine consumes pre-built fixed batches in memory. Streaming real
volumes, epoch-dependent patch resampling, augmentation integration, split/identity
checks in a real-data adapter and research tracking are still required before core
experiments. The public `fit` scope is currently restricted to `synthetic`; callers
are responsible for the truth of that designation. The CLI never loads medical data.
Earlier preprocessing review gates remain unchanged.

## Executed validation

The verified local CLI run completed two synthetic epochs and resumed successfully
without adding epochs or changing history. The report records its actual parent
commit `d2847a1` with dirty source and exact source hashes, rather than attributing
the run retroactively to a later commit.

An independent test compared three uninterrupted epochs with one epoch followed
by a resume to three. Every model parameter and the complete metric history were
identical. Other tests verify early stopping survives resume, `best.pt` selection,
changed-data/config rejection, overwrite rejection, CPU AMP rejection and the
real-data scope gate. The full suite passed 175 tests; after the final batch-shape
and AMP overflow handling changes, all five focused engine tests passed again.
Ruff lint and format checks passed.

## UI/UX scope

The project scope covers a research pipeline, figures, reports and
experiment tracking, not a dedicated application UI. A local PET/CT viewer and
run-comparison dashboard could be a separate follow-on deliverable after pipeline
validation. It has not been implemented or silently added to the current scope.
