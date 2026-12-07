# Second-architecture feasibility

Assessment completed. A bounded synthetic SwinUNETR probe ran successfully at
64-cube input, but a trained architecture comparison is deferred. No second model
was added to the training registry, no pretrained weights were downloaded, and no
new dataset or held-out predictions were used.

## Actual local evidence

Host: Intel Core i7-1355U, 16876888064 bytes physical RAM (about 15.72 GiB).
PyTorch 2.14.0+cpu reports CUDA unavailable. MONAI is 1.6.0. The probe used two CPU
threads, batch size one, two input channels, one output channel, feature size 12,
four depth-2 stages, heads [3,6,12,24], instance normalization and checkpointing
configured on. Inference mode does not validate checkpointed backward execution.

| Check | Observed result |
|---|---|
| Current PET+CT U-Net parameters | 9083 |
| Tested SwinUNETR parameters | 4078483 |
| Current 32x32x32 input | Rejected: deepest instance-normalization input has one spatial element |
| Synthetic 64x64x64 input | Completed; finite logits, shape [1,1,64,64,64] |
| Backward/optimizer | Not tested |
| Peak memory or full training runtime | Not measured |
| Trained segmentation comparison | Not performed |

The 32-cube failure occurred in eval/inference mode; the underlying normalization
error includes the word "training", but no training was attempted. Larger input
makes this specific forward configuration executable; it does not establish
acceptable training time or memory. CPU training is not claimed to be impossible.
The parameter-count difference alone is not a performance benchmark.

The first attempt found missing optional dependency `einops`; installing pinned
`einops==0.8.1` in the local virtual environment resolved that import failure.
No global environment or Git configuration was modified.

## Decision

The existing U-Net pipeline is operationally tested, but its two-epoch model is
not an adequately trained scientific baseline. There is only one patient per
partition, and native predictions fail segmentation evaluation. Comparing this
baseline against a larger model would not answer the research question.

Changing to 64-cube training patches would also change sampled image context and
memory requirements. Both architectures would need a newly frozen matched
protocol, sufficient training budget and validation-only model selection.
Full alignment review and a larger independent evaluation cohort are still
required. The current test case is already repeatedly inspected and must not
be used to tune a future research benchmark.

Accordingly, second-model
training is deferred. No architecture quality scores or GPU/runtime estimates
are invented. MONAI's [SwinUNETR documentation](https://monai.readthedocs.io/en/latest/networks.html)
provides the architecture interface, and its [reference training example](https://github.com/Project-MONAI/research-contributions/blob/main/SwinUNETR/BTCV/main.py)
shows the configurable feature size and checkpointing. Installed source and
executed local results are authoritative for this probe.

## Reproduction and validation

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-second-model.txt
.venv\Scripts\python.exe scripts/assess_second_model.py
```

The default output is ignored `outputs/reports/second_model_feasibility.json`.
It records input/output shapes, failures, finite-output status, parameter counts,
configuration hash and installed candidate source hash. Existing evidence is
preserved: use `--output` with a new local path for another probe. The recorded
decision/reasons concern the current smoke experiment, not a general
architecture-admission algorithm. Passing another config does not reevaluate
scientific readiness. No other model files are changed.

The actual synthetic probe, output invariants, dependency consistency, lint and
format checks passed. The prior 192-test suite was not rerun for this standalone
probe and documentation addition.
