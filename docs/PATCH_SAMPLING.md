# Validity-aware patch sampling

Implemented a NumPy patch generator and a train-split-only smoke CLI. No model,
optimizer, GPU training or performance evaluation is introduced at this stage.
Install the package (`pip install -e ".[dev]"`) and run from the repository root:

```powershell
.venv/Scripts/python.exe -m petct.training.patches --smoke-test --size 96 96 96 --count-per-study 16 --positive-fraction 0.5 --seed 42
```

The real subset run generated 16 patches in memory from the one training study:
8 positive and 8 background. Validation and test studies were not sampled.
The report is `outputs/reports/patch_sampling.json`; source volumes, crops and
data-derived reports are excluded from Git. Crops are streamed and discarded
after their descriptors, hashes and observed counts are collected. They are
not saved as a second imaging dataset.

## Sampling contract

- Array coordinates and CLI patch sizes use **z, y, x**. This differs from the
  x, y, z grid size in preprocessing provenance. Image arrays must share shape,
  physical origin, spacing and direction. Nonfinite images and nonbinary mask
  or validity arrays are rejected.
- Supervised voxels are the intersection of image and annotation validity.
  Positive centers are sampled uniformly from supervised foreground voxels,
  with replacement. This weights larger labeled regions more heavily; it is
  not uniform sampling of distinct lesions. Lesion identities are unavailable.
- Background centers are sampled from supervised zero-mask voxels. A proposed
  background patch is accepted only if it contains no encoded positive voxels
  anywhere, including outside valid image coverage. After 1,000 failed attempts
  the sampler errors instead of silently changing the requested ratio.
- A background patch may contain unknown annotation regions. These remain
  unsupervised, not confirmed negatives. Every crop includes `loss_valid`;
  future loss and metrics must honor it. No clinical negative case is inferred.
- Positive count is `floor(count * positive_fraction + 0.5)` per study; the
  remainder is background. The category order is shuffled. A missing required
  center pool is an error. There is no fallback to another split or class.
- Crops have fixed dimensions, with zero padding and zero validity outside the
  image. The chosen voxel is at `size // 2`. Even-sized patches therefore extend
  one voxel farther on their low side. The 16-million-voxel patch limit is a
  guard, not a measured peak-memory guarantee. Source volumes and candidate
  indices still occupy memory; full-dataset scalability has not been measured.

## Reproducibility and safety gates

The CLI reads only frozen train rows and checks the preprocessing study token,
partition and exact split-file hash before reading arrays. Outputs marked
not training-ready require explicit `--smoke-test`. This flag permits testing
the sampler only; it does not override the unresolved semantic/alignment gates
for actual training.

Each study gets a SHA256-derived seed from the user seed and study token. NumPy
PCG64 then draws centers and shuffles categories. Study processing is sorted,
so filesystem order does not choose samples. The report records the algorithm,
NumPy version, dimensions, requested fraction, source array/provenance hashes,
centers, per-patch hashes and supervised voxel counts. Repeating the real-data
command reproduced the saved report. Different results cannot overwrite it.
Keep the report for each experiment; cross-version RNG behavior is not assumed.

The generator supplies individual patches for later batching. It does not
invent average lesions per batch: that report field remains null because neither
validated lesion instances nor an executed training batch exist. Duplicate
centers are permitted by the stated with-replacement policy.

## Validation and remaining work

The full suite passed 105 tests, including exact requested counts, deterministic
repeats, changed seeds, edge padding, unknown-label masking, impossible ratios,
invalid settings, mismatched physical grids, stale split provenance, the smoke
gate, train-only CLI access and identical report reuse after JSON serialization.
Lint and formatting checks passed. The real smoke run used 96-cube patches and
an equal positive/background ratio; this is not a tuned training configuration.

Annotation semantics and whole-volume
alignment review remain outstanding before model training.
