# Model card: technical 3D U-Net smoke models

## Status and intended use

Three MONAI 3D U-Nets (PET, CT and PET+CT) were trained for two CPU epochs on the
three-patient PSMA-PET-CT-Lesions Version 2 subset. These are pipeline-verification
models with extremely poor native-test segmentation performance. They are not
suitable for clinical deployment, tumor burden estimation or radiomics analysis.

This project is for educational and research purposes and is not intended for clinical diagnosis or treatment.

## Inputs and training

4 mm preprocessed volumes, normalized PET and/or CT, features [4,8,16], strides
[2,2], one output logit, masked Dice+BCE, AdamW 0.001, seed 42, batch size one.
Eight fixed 32-cube patches per train/validation study; one patient per partition.
Checkpoint selection uses validation loss. Full PET/CT alignment remains unreviewed.
See [training protocol](EXPERIMENTS.md) and [configuration](../configs/core_smoke.yaml).

## Evaluation and limitations

Single-study Dice: PET 0.00005914, CT 0.00005606, PET+CT 0.00004901. All have severe
false positives. PET+CT forms one giant merged component; its zero extra-component
count must not be interpreted as accurate detection. No subgroup, external-cohort
or prospective evaluation exists. Unknown historical annotation support is masked
during training; native evaluation uses the separately reviewed collection policy.
SUV conversion, radiomics extraction and trained transformer comparison remain
deferred. See [results](EXPERIMENTS.md), [errors](ERROR_ANALYSIS.md) and
[reproduction limits](REPRODUCIBILITY.md). Local checkpoints are ignored by Git.
