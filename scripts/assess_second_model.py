"""Bounded synthetic SwinUNETR feasibility probe, not a trained comparison."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import monai
import torch
import yaml
from monai.networks.nets import SwinUNETR

from petct.models.unet import LesionUNet
from petct.training.engine import TrainingRunConfig
from petct.utils.config import UniqueKeyLoader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/core_smoke.yaml"))
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/reports/second_model_feasibility.json")
    )
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Preserve the existing assessment before rerunning")
    raw = args.config.read_bytes()
    config = TrainingRunConfig.model_validate(yaml.load(raw, Loader=UniqueKeyLoader))
    torch.set_num_threads(2)
    torch.manual_seed(config.model.seed)
    baseline = LesionUNet(config.model)
    settings = dict(
        in_channels=baseline.input_channels,
        out_channels=1,
        feature_size=12,
        depths=(2, 2, 2, 2),
        num_heads=(3, 6, 12, 24),
        norm_name="instance",
        spatial_dims=3,
        use_checkpoint=True,
    )
    candidate = SwinUNETR(**settings).eval()
    probes = []
    for size in (tuple(config.model.patch_size), (64, 64, 64)):
        sample = torch.randn(1, baseline.input_channels, *size)
        try:
            with torch.inference_mode():
                output = candidate(sample)
            probes.append(
                {
                    "input_shape": list(sample.shape),
                    "status": "forward_completed",
                    "output_shape": list(output.shape),
                    "finite": bool(torch.isfinite(output).all()),
                }
            )
            del output
        except ValueError as exc:
            probes.append(
                {"input_shape": list(sample.shape), "status": "rejected", "error": str(exc)}
            )
        del sample
    evidence = {
        "scope": "synthetic_forward_feasibility_only_not_performance_benchmark",
        "torch": torch.__version__,
        "monai": monai.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cpu_threads": 2,
        "baseline_config_sha256": hashlib.sha256(raw).hexdigest(),
        "baseline_parameters": sum(p.numel() for p in baseline.parameters()),
        "candidate_parameters": sum(p.numel() for p in candidate.parameters()),
        "candidate_settings": settings,
        "installed_candidate_source_sha256": hashlib.sha256(
            Path(inspect.getfile(SwinUNETR)).read_bytes()
        ).hexdigest(),
        "probes": probes,
        "backward_or_optimizer_tested": False,
        "peak_memory_measured": False,
        "trained_comparison_performed": False,
        "decision": "defer_trained_second_architecture_comparison",
        "reasons": [
            "Current baseline has only two epochs and fails native segmentation evaluation",
            "One patient per partition cannot establish generalizable architecture differences",
            "No research training budget or validated larger-patch matched protocol exists",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, indent=2)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
