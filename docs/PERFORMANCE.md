# Measured technical performance

This profile measures the existing three-modality CPU smoke pipeline on the frozen
held-out study. It is one repetition per model/study, not a benchmark distribution,
research-scale throughput estimate, or architecture comparison. No optimizations
were applied and no before/after speedup is claimed. Original data, checkpoints
and comparison reports remain unchanged.

## Timing boundaries

- Discovery: header discovery and pairing of the entire local three-study subset;
  reported separately, not attributed to one study.
- Preprocessing per test study: loading/scaling native PET and CT, reconstructing
  sparse SEG, resampling/normalizing to 4 mm, and writing seven compressed NIfTIs.
  Does not include discovery, QA plotting, provenance writing or equality checks.
- Epoch: the engine's actual train-plus-validation interval, including shuffled
  forward/backward updates, loss/metric computation and validation. Excludes data
  loading, initialization, checkpoint serialization and run-report writing.
- Inference network: sliding-window execution, Gaussian blending and sigmoid.
  Excludes checkpoint loading, image loading/input stacking and scoring.
- Native mapping: common-coverage masking, probability-image construction, native
  NIfTI-grid reload, linear resampling and thresholding. The inference total is network plus mapping.

Training is repeated in isolated directories for one epoch then resumed for the
second, exposing individual epoch durations without changing the original engine.
Best checkpoint tensors must equal the original control exactly. Seven newly
preprocessed image arrays must equal their frozen counterparts. Native prediction
hashes must also match the original modality comparison.

PyTorch uses two CPU threads; SimpleITK's effective thread setting is recorded
separately. The machine has an Intel Core i7-1355U and about 15.72 GiB physical RAM.
Software versions are recorded in the report. The installed build has no CUDA:
peak GPU memory is null with an explicit CPU-only status, not reported as zero.
CPU peak memory is not measured. OS cache state is uncontrolled; the first model
may incur cold-library costs and later models may benefit from warm caches.
There is no statistical spread or confidence interval from one repetition.

## Reproduction

```powershell
.venv\Scripts\python.exe scripts/profile_pipeline.py --dataset-root "C:\datasets\PSMA-PET-CT-Lesions-v2-subset\dicom"
```

Replace the dataset path. The profiler requires the completed core experiment and
frozen split. It refuses an existing `outputs/profiling` directory; preserve prior
or partial runs before retrying. It profiles the current single held-out study,
not all three studies. Local outputs include `profile.json`, copied preprocessing
products and isolated repeated-training checkpoints. All are ignored by Git.

Window counts are measured using a model forward hook. Window voxel counts include
overlap and padding and exclude the channel dimension; they are not unique input
voxel counts. Training and validation patches each have 32 cubed spatial voxels.
Batch size is one, eight patches per train/validation epoch. No sampler, model,
loss, inference threshold or clinical interpretation was changed by profiling.

## Completed measurements

| Model | Parameters | Epoch 1 train+val (s) | Epoch 2 train+val (s) | Network inference (s) | Native mapping (s) | Total inference (s) |
|---|---:|---:|---:|---:|---:|---:|
| PET | 8867 | 0.4239 | 0.4047 | 4.9353 | 0.2867 | 5.2220 |
| CT | 8867 | 0.4383 | 0.4354 | 4.7299 | 0.3485 | 5.0784 |
| PET+CT | 9083 | 0.4145 | 0.4765 | 5.2495 | 0.3234 | 5.5728 |

The test-study preprocessing total was **12.2359 seconds**: 8.9522 seconds native
loading/SEG reconstruction, 1.2193 seconds resampling/normalization and 2.0644
seconds writing seven NIfTIs. Discovery/pairing of the full local subset took
17.3431 seconds separately. SimpleITK used 12 threads; PyTorch used two.

Each model processed 80 inference windows of 64 cubed voxels: 20971520 spatial
voxel visits including overlap, for a 9197136-voxel preprocessed grid. Every
training epoch processed eight 32-cube training patches plus eight validation
patches (262144 spatial voxel visits in each group). These are small technical
workloads and should not be extrapolated to a full research training schedule.
Peak GPU memory is unavailable because all runs used CPU.

## Verification and profiling correction

All seven preprocessing arrays matched their originals exactly. Repeated best
checkpoint tensors matched all three original models exactly, and all native
prediction hashes matched the core experiment. Output timing values, count identities and
explicit GPU-null statuses were checked. Lint, formatting and whitespace checks
passed. The previous 192-test suite was not rerun for this standalone profiler;
actual pipeline execution supplied the profiling and equivalence checks.

The first profiling attempt used in-memory image geometry and failed its native
prediction hash guard. NIfTI serialization rounds the grid origin slightly;
production inference reloads that serialized geometry. The adapter was corrected
to reload its written NIfTI grid, then the complete profile was repeated. The
failed attempt remains in ignored
`outputs/profiling_attempt1_geometry_mismatch`; its partial results are excluded
from the table. The corrected full report is `outputs/profiling/profile.json`.
No production prediction or historical score was altered by this correction.

Profiling covers this bounded technical workload only; no second architecture was trained or profiled here.
