# Dataset configuration

The active full configuration is ../default.yaml. Set `data.root` in a private full copy named `configs/local.yaml` (ignored by Git). YAML paths are resolved relative to the YAML file. `data.root` remains null in the shared config because no dataset has been downloaded.

CLI `--dataset-root` overrides `PETCT_DATASET_ROOT`, which overrides YAML `data.root`. CLI/environment relative paths resolve against the current directory. Full command examples are in docs/DATA.md.
