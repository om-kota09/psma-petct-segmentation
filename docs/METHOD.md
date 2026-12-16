# Method

There are two training paths. The full-cohort pipeline
(`scripts/run_cohort.py`, `petct.cohort`, `petct.training.streaming`) produced
the December 2026 results and the released checkpoint. It is described first.
The smaller in-memory engine (`petct.training.engine`), used by the synthetic
demo and the earlier three-patient smoke run, is described after it, in
sections 1 to 12. Both share the DICOM inspection, pairing and resampling code.
Test coverage for each stage is listed in
[REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Full-cohort pipeline

**Download and selection.** `scripts/download_tcia_cohort.py` fetches the
collection inventory and one complete CT/PT/SEG study per patient from the
NBIA API: 378 patients and 1,134 series. Whole patients are split 70/15/15
from that inventory before any image is read
(`petct.cohort.cohort_splits`). The HMAC patient tokens are ranked as in
section 1, which gave 264 / 57 / 57.

**Study preparation** (`petct.cohort.prepare_study`). Each study is inspected
and paired as described in [DATA.md](DATA.md). A study is kept only if exactly
one CT/PT/SEG group pairs up with no issues. 15 failed, because their SEG references a different study
or has inconsistent slice geometry, and were excluded rather than repaired.
That leaves 252 / 56 / 55. Then:

1. *SUV.* `petct.imaging.suv` converts PET to body-weight SUV. It accepts only
   `Units = BQML` with `DecayCorrection = START`, and needs patient weight,
   injected dose and half-life. Injection time comes from
   `RadiopharmaceuticalStartDateTime`, or from `SeriesDate` with
   `RadiopharmaceuticalStartTime`, and the decay reference is
   `SeriesDate`/`SeriesTime`. The uptake time must lie between 0 and 6 hours.
   Anything else is refused with a reason rather than guessed.
2. *Resampling.* As in section 2: a 4 mm isotropic grid over the PET volume,
   linear for SUV and CT and nearest neighbour for the mask, with
   `image_valid` marking where both scans have data. `annotation_valid` is 1
   on the PET planes the SEG encodes. For patients with lesions, TCIA's SEG
   objects encode only the planes that contain a lesion, a median of about a
   tenth of the scan in training patients. For the 19 lesion-free training
   patients they encode every plane, all empty. The full-cohort path does not
   apply section 10's complete-annotation rule.
3. *Crop and storage.* The volume is cropped to the box around
   `image_valid & CT > -500 HU` plus 4 voxels. It is stored as memory-mappable
   arrays: SUV as float16 clipped to [0, 60,000], CT as int16 clipped to
   [-1024, 3071], and the masks as uint8. Validation and test studies also keep
   their SUV, reference mask and plane map on the native PET grid.

**Inputs and model.** The network sees SUV/10 clipped at SUV 50, and CT HU
clipped to [-1000, 1000] and mapped to [0, 1] (`network_inputs`). There is no
per-volume normalization. The model is the `LesionUNet` of section 5 with
channels [16, 32, 64, 128, 256], strides [2, 2, 2, 2], one residual unit per
level and instance normalization. The PET-only model uses the SUV channel
alone.

**Training** (`petct.training.streaming`). DataLoader workers memory-map the
training arrays and cut fresh 64³ patches on the fly. With probability 0.5 a
patch is centred on a random lesion voxel, shifted by up to 16 voxels per
axis; otherwise it is centred on a random voxel of the cropped volume.
Augmentation multiplies SUV by a factor drawn from U(0.85, 1.15) and flips the
patch left-right with probability 0.5. The loss is the masked Dice + BCE of
section 6, computed on `annotation_valid & image_valid`. So in patients with
lesions only the lesion-bearing planes are supervised, while lesion-free
patients are supervised on every plane. AdamW starts at a learning rate of
1e-3 with polynomial decay (power 0.9), with batch 4 and 40 epochs of 250 steps. Every 5 epochs the
model runs over each whole validation volume (sliding window, 25% overlap,
Gaussian blending), and the checkpoint with the best mean case Dice at
p = 0.5 is kept. A run resumes from `last.pt` if the saved config matches;
only `workers` and `cpu_threads` may differ. RNG state is not saved, and the
patch sampler mixes the wall-clock time into its seed, so a run is not
bit-reproducible.

**Thresholds and scoring** (`scripts/run_cohort.py evaluate`,
`petct.evaluation.cohort_eval`). The probability map is linearly resampled
onto the native PET grid. On the validation patients only, the model
threshold is picked from 0.3 to 0.7 in steps of 0.1, and the SUV baseline
threshold from 3, 4, 5, 6, 8, 10, 12 and 15, each by mean Dice. They came out
at 0.4 and SUV 4. The test set
is then scored once per model:

- *Voxel metrics.* Dice, precision and recall are computed on the PET planes
  the SEG encodes, which for patients with lesions are the lesion-bearing
  planes. False-positive voxels on other planes therefore do not lower Dice.
  `run_cohort.py dice-scope` rescores the validation patients on the whole
  volume: the PET+CT model's mean Dice drops from 0.60 to 0.44 and the SUV
  baseline's from 0.20 to 0.10. The test set was not rescored. They do count as
  false-positive components. Dice is averaged over patients with lesions, with
  a 2,000-sample patient bootstrap for the 95% CI.
- *Detection.* Reference lesions and predictions are 26-connected components
  on the whole volume, matched one-to-one with any shared voxel as overlap
  (section 9). Sensitivity is pooled over lesions; false positives are the
  unmatched predicted components.
- *Burden and radiomics.* Whole-body features (total volume, total lesion
  uptake, lesion count) use the whole volume. Lesion features
  (`petct.evaluation.radiomics`) pair each reference lesion with the predicted
  component that overlaps it most, so one component can pair with several
  lesions. Agreement is ICC(2,1) on raw values and Spearman correlation.

**False-positive filter** (`postprocess`). A grid of minimum component volume
(0–2 mL) by minimum component SUVmax (0–8) is scored on validation. The rule,
fixed before tuning, keeps settings within 0.01 Dice and 0.02 sensitivity of
the unfiltered model and takes the one with the fewest false-positive
components. It chose SUVmax ≥ 3 with no volume floor, and the test set was
scored once with it.

**False-positive locations** (`locate-fp`, `petct.evaluation.fp_regions`,
validation only). Lungs are found on CT as large enclosed air regions, after
dropping the flat slab of the hollow scanner table. Their apex and base split
the scan into head and neck, thorax, upper abdomen (within 150 mm below the
lung base) and lower abdomen and pelvis. Each predicted component that touches
no reference lesion is placed in a band and tagged by CT density, distance to
the nearest lesion, size and SUVmax.

## Smaller engine: synthetic demo and smoke run

### 1. Patient-level split (`petct.data.splits`)

Only complete CT/PT/SEG groups from the inspection step are eligible. Each
patient is ranked by `sha256("patient-split-v1:{seed}:{patient token}")`, and
the ranked list is cut by largest-remainder quotas (default 70/15/15). All
studies from one patient stay in the same partition, and the split is checked
for patient, study and series overlap. Ratios that would leave a partition
empty are rejected. The three-patient subset needs `--smoke-test` with
0.34/0.33/0.33 ratios to get one patient per partition.

The split is written to `outputs/splits.json` with hashes of the cohort and
the pairing audit, and later stages refuse to run if those hashes change.

### 2. Preprocessing (`petct.imaging.preprocess`)

1. Load the CT and PET slices sorted by physical position along the slice
   normal, using the DICOM orientation, origin, pixel spacing and measured
   slice spacing. Each frame's rescale slope and intercept are applied once,
   and missing or non-positive slopes are rejected.
2. Place the binary SEG frames onto the PET planes they reference. A second
   volume, `annotation_valid`, records which PET planes the SEG actually
   encoded. During training, planes the SEG skipped count as unknown, not as
   background.
3. Build an axis-aligned target grid covering the PET volume at the requested
   spacing (4 mm isotropic in all runs so far), with a 100-million-voxel cap.
4. Resample with SimpleITK in physical space using an identity transform:
   linear interpolation for PET and CT, nearest neighbour for masks. Padding
   is 0 for PET and masks and -1024 HU for CT. `image_valid` marks where both
   PET and CT actually have data.
5. Normalize. PET is clipped at zero and divided by its own 99th percentile
   inside `image_valid`, with no upper clip. CT is clipped to [-1000, 1000] HU
   and scaled to [0, 1]. Both are set to zero outside `image_valid`. No
   statistics are shared across patients. An unnormalized PET volume is kept
   separately, in the scanner's units, for later measurements.

Each study folder gets seven NIfTI volumes plus a provenance JSON (split hash,
grid, PET scale factor, coverage and positive voxel counts before and after
resampling). Resampling onto a common grid does not register the two scans:
it trusts the shared DICOM frame of reference. Nearest-neighbour downsampling
to 4 mm can shrink or remove very small lesions; in the subset, positive voxel
counts went from 600 to 225, 11,219 to 5,708 and 178 to 89.

### 3. Patch sampling (`petct.training.patches`)

Training uses fixed-size crops (z, y, x order). The supervised region is
`image_valid AND annotation_valid`.

- A requested fraction of patches (rounded) is centred on a random supervised
  lesion voxel; the rest are centred on supervised background. Sampling is
  with replacement, so larger lesions are picked more often.
- A background patch is rejected if it contains any lesion voxel at all, and
  after 1,000 failed tries the sampler raises an error rather than quietly
  changing the ratio.
- Crops are zero-padded at the volume edge, and every crop carries a
  `loss_valid` map so the loss ignores padding and unknown planes.
- The seed for each study is derived from the run seed and the study token,
  so the same inputs always give the same patches.

### 4. Augmentation (`petct.training.augmentation`)

Optional and conservative. The same random integer shift (up to 2 voxels per
axis, so 8 mm at 4 mm spacing) is applied to PET, CT, mask and all validity
maps, with zero padding and no wrap-around. If a shift would push lesion
voxels out of the patch, the patch is left unshifted. PET and CT then get
independent intensity jitter: a scale within ±5%, an offset within ±0.02 and
Gaussian noise with SD 0.01, applied inside valid voxels only. Flips,
rotations and elastic deformation are left out until there is a reason, specific
to this data, to believe they are safe. Validation and
test data are never augmented.

### 5. Model (`petct.models.unet`)

`LesionUNet` wraps MONAI's 3D `UNet` with one residual unit per level and
instance normalization. Input is PET, CT, or PET then CT as two channels. The
output is a single logit channel, and sigmoid is applied only for inference.
The config (`UNetConfig`) is validated strictly: one stride per level
transition, and patch sizes divisible by the total downsampling factor with at
least 2 voxels left at the bottom. Weights are initialized from the configured
seed without disturbing the global RNG.

The real-data smoke runs used a deliberately tiny network: channels [4, 8, 16]
and strides [2, 2], which gives 8,867 parameters (9,083 for PET+CT). The
synthetic demo uses [8, 16, 32].

### 6. Loss (`petct.training.losses`)

All losses take logits, a binary target and a binary validity map, and only
valid voxels contribute. With p = sigmoid(logit), smoothing s = 1e-5 and soft
TP/FP/FN summed over valid voxels:

- Dice = 1 − (2TP + s) / (2TP + FP + FN + s)
- Dice + BCE = Dice + mean BCE-with-logits over valid voxels (weights 1 and 1)
- Tversky = 1 − (TP + s) / (TP + αFP + βFN + s), with α = 0.3 and β = 0.7

The loss is averaged over samples that contain at least one valid voxel, and a
batch with no supervision raises an error. Dice + BCE is the default because
pure overlap losses give weak gradients on all-background patches, while plain
BCE is dominated by the background class when lesions are tiny.

### 7. Training engine (`petct.training.engine`)

Epoch-based training on in-memory batches, with validation after every epoch,
early stopping on validation loss (patience and minimum delta are configurable)
and two checkpoints: `best.pt` (lowest validation loss) and `last.pt`. Each
checkpoint holds the model, optimizer, AMP scaler and RNG state, the history
and the early-stopping counters, and is written atomically. Resuming checks
that the config, the input data fingerprint, the source-file hashes and the
PyTorch/MONAI versions all match, so a resumed run is bit-identical to an
uninterrupted one (this is tested). Runs use deterministic algorithms. CPU is
the tested device. CUDA and mixed precision are implemented but have not been
run.

Each run writes `run.json` with a UUID, the Git commit and dirty flag, source
hashes, package versions, the full config, data hashes and per-epoch metrics.

### 8. Experiment adapter (`petct.training.experiment`)

Ties the stages together for real data. It checks the frozen split and
preprocessing provenance, confirms the three partitions hold disjoint patients
and requires the independent mask audit (section 10) to have passed. It then
samples one fixed set of patches and reuses those exact arrays for the PET, CT
and PET+CT models, so the input channels are the only difference between them.
`--ablation` adds PET+CT runs with augmentation and with Dice-only loss, and is
rejected unless everything else matches the control run.

### 9. Inference and scoring

1. Sliding-window inference over the preprocessed test volume (MONAI, 64³
   windows, 25% overlap, Gaussian blending).
2. Sigmoid, then zero probability outside `image_valid`.
3. Linear resampling of the probability map back onto the native PET grid,
   then a 0.5 threshold.
4. Scoring on the full native grid against the reconstructed reference mask.

Voxel metrics are Dice, IoU, precision and recall. An undefined ratio is
reported as null, never as a perfect score. Lesion metrics treat each
26-connected component as a lesion and find a maximum one-to-one matching
between predicted and reference components, where any shared voxel counts as
overlap (`petct.evaluation.lesions`). Sensitivity is matched reference
components over all reference components, and false positives are unmatched
predicted components. Because of the one-to-one rule, one huge prediction
that touches every lesion still counts as only one detection.

### 10. Reference masks and the threshold baseline (`petct.evaluation.native_baseline`)

The SEG objects store only planes containing a lesion. TCIA's collection
description says every PSMA-avid tumor lesion was annotated, so for this
collection omitted planes are treated as background. This rule is specific to
this dataset and needs the `--tcia-v2-complete-tumor-protocol` flag. As an
independent check, every reconstructed mask is compared against highdicom's
own SEG reader, and all three matched exactly.

The baseline marks native PET voxels at or above the volume's 99th percentile.
The threshold was fixed before looking at any test result, and there is no
organ masking, size filter or smoothing. It is meant as a weak reference
point. PSMA tracer also accumulates in healthy organs such as the kidneys,
salivary glands and bladder, so a global threshold cannot separate those from
lesions.

### 11. Volumes, radiomics and error panels

- `petct.evaluation.quantitative` measures every predicted component as its
  voxel count times the native voxel volume (product of the spacings), in mm³
  and mL, and sums the components for each patient and model. The SUV columns
  stay empty until PET timing can be validated.
- `petct.evaluation.radiomics_readiness` documents why no radiomics features
  were extracted: features computed on masks this inaccurate would describe
  prediction errors, not tumors.
- `petct.evaluation.error_analysis` picks the axial slices with the most false
  positives, the most false negatives, and the smallest and largest reference
  lesions. It renders PET, CT, reference, prediction, FP and FN panels for
  each.

### 12. SwinUNETR probe (`scripts/assess_second_model.py`)

A forward-pass check only. With feature size 12 and instance normalization,
MONAI's SwinUNETR (4.08 M parameters) fails on 32³ inputs because the deepest
level has a single voxel. It runs on 64³ inputs and returns finite outputs.
It has not been trained, and comparing it against an undertrained U-Net
would not tell us anything, so that comparison is left for later.
