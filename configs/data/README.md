# Dataset configuration

`configs/default.yaml` is the shared project config, and its `data.root` is left
empty on purpose. To point the tools at your local copy of the data, either
pass `--dataset-root`, set `PETCT_DATASET_ROOT`, or copy the config to
`configs/local.yaml` (ignored by Git) and set `data.root` there. They are
checked in that order. Paths in a YAML file are resolved relative to that file.
See [docs/DATA.md](../../docs/DATA.md) for how to get the data.
