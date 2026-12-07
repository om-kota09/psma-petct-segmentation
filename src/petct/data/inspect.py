"""CLI: metadata discovery/audits with optional native-grid QA."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from petct.data.discovery import discover, group_series
from petct.data.pairing import pair_studies
from petct.data.privacy import Privacy
from petct.data.reports import SCHEMAS, summary, tables, write_csv
from petct.utils.config import load_config
from petct.utils.hardware import command, hardware_summary


def resolve_root(cli_root, config_root, environment):
    """CLI > PETCT_DATASET_ROOT > YAML data.root. CLI/env relative to cwd."""
    value = cli_root or environment.get("PETCT_DATASET_ROOT") or config_root
    if value is None:
        return None
    if not str(value).strip():
        raise ValueError("Dataset root must not be blank")
    return Path(value).expanduser().resolve()


def inspect_dataset(
    root: Path | None,
    outputs: Path,
    max_studies=None,
    qa_studies=0,
    check_pixels=False,
    synthetic=False,
) -> dict:
    if max_studies is not None and max_studies < 1:
        raise ValueError("max_studies must be positive")
    outputs = outputs.resolve()
    if root is not None:
        root = root.resolve()
        if not root.is_dir():
            raise ValueError("Dataset root does not exist or is not a directory")
        if outputs == root or outputs.is_relative_to(root):
            raise ValueError("Outputs must be outside the raw dataset root")
    privacy = Privacy.local(outputs)
    reports = outputs / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    objects, quality, stats = (
        [],
        [],
        {
            "total_files_inspected": 0,
            "total_local_bytes": 0,
            "dicom_objects_discovered": 0,
            "unreadable_or_non_dicom_files": 0,
            "header_failures": 0,
            "non_dicom_files": 0,
            "symlinks_skipped": 0,
            "duplicate_sop_uids": 0,
            "duplicate_extra_instances": 0,
        },
    )
    if root is not None:
        objects, quality, stats = discover(root)
    series = group_series(objects)
    keys = sorted({s["key"][:2] for s in series}, key=lambda k: privacy.token("study", k))
    if max_studies is not None:
        keys = keys[:max_studies]
    selected_keys = set(keys)
    selected = [s for s in series if s["key"][:2] in selected_keys]
    selected_objects = [o for s in selected for o in s["objects"]]
    if check_pixels:
        from petct.visualization.qa import validate_pixels

        quality.extend(validate_pixels(selected_objects))
        for obj in selected_objects:
            if obj.get("pixel_status") != "pixels_valid":
                obj["issues"].append(obj["pixel_status"])
        selected = group_series(selected_objects)
    pairs = pair_studies(selected, objects)
    report_tables = tables(selected, pairs, quality, privacy)
    if qa_studies:
        from petct.visualization.qa import make_qa

        candidates = sorted(pairs, key=lambda p: privacy.token("study", p["key"]))
        complete = [p for p in candidates if p["status"] == "complete"]
        for pair in complete[:qa_studies]:
            report_tables["qa_audit"].append(
                make_qa(pair, outputs / "figures" / "qa" / run_id, privacy)
            )
        for pair in candidates:
            if pair["status"] != "complete":
                report_tables["qa_audit"].append(
                    {
                        "study_instance_uid": privacy.token("study", pair["key"][1]),
                        "status": "skipped",
                        "figure": None,
                        "details": "pair_requires_review",
                    }
                )
    repo_dir = str(Path(__file__).resolve().parents[3])
    git_status = command(["git", "-C", repo_dir, "status", "--porcelain"])
    result = summary(objects, selected, pairs, stats, root is not None, max_studies)
    result.update(
        run_id=run_id,
        synthetic=synthetic,
        real_files_inspected=0 if synthetic else stats["total_files_inspected"],
        real_studies_inspected=0 if synthetic else len(pairs),
        qa_figures_created=sum(r["status"] == "created" for r in report_tables["qa_audit"]),
        qa_figure_subdirectory="figures/qa/" + run_id,
        root_token=privacy.token("root", root),
        options={
            "max_studies": max_studies,
            "qa_studies": qa_studies,
            "validate_pixels": check_pixels,
            "synthetic": synthetic,
        },
        versions={
            name: importlib.metadata.version(name)
            for name in ("pet-ct-lesion-segmentation", "pydicom", "numpy", "matplotlib")
        },
        source_commit=command(
            ["git", "-C", str(Path(__file__).resolve().parents[3]), "rev-parse", "HEAD"]
        ),
        source_dirty=bool(git_status) if git_status is not None else None,
        inventory_fingerprint_kind="HMAC_identifiers_and_paths_not_pixel_content_checksum",
        inventory_fingerprint=hashlib.sha256(
            json.dumps(
                sorted(
                    (privacy.token("sop", o["SOPInstanceUID"]), privacy.token("file", o["path"]))
                    for o in objects
                )
            ).encode()
        ).hexdigest(),
    )
    if synthetic:
        result["status"] = "synthetic_fixture_validation_only"
    if check_pixels:
        result["pixel_integrity"] = "decoded_selected_objects_see_quality_audit"
    for name, rows in report_tables.items():
        write_csv(reports / (name + ".csv"), rows, SCHEMAS[name])
    (reports / "dataset_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_csv(
        reports / "dataset_summary.csv",
        [{"metric": k, "value": v} for k, v in result.items()],
        ["metric", "value"],
    )
    return result


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-studies", type=positive)
    parser.add_argument("--qa-studies", type=positive)
    parser.add_argument("--validate-pixels", action="store_true")
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument(
        "--synthetic", action="store_true", help="Mark all counts as synthetic fixture data"
    )
    args = parser.parse_args()
    if args.metadata_only and (args.qa_studies or args.validate_pixels):
        parser.error("--metadata-only cannot be combined with pixel validation or QA")
    try:
        config = load_config(args.config) if args.config else None
        root = resolve_root(args.dataset_root, config.data.root if config else None, os.environ)
        outputs = args.output_dir or (Path(config.outputs_dir) if config else Path("outputs"))
        result = inspect_dataset(
            root,
            outputs,
            args.max_studies,
            args.qa_studies or 0,
            args.validate_pixels,
            args.synthetic,
        )
        (outputs / "reports" / "hardware_summary.json").write_text(
            json.dumps(hardware_summary(outputs.resolve()), indent=2), encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "status",
                        "real_files_inspected",
                        "real_studies_inspected",
                        "qa_figures_created",
                    )
                },
                indent=2,
            )
        )
    except Exception as error:
        # Do not expose arbitrary DICOM values, source paths, or tracebacks on stdout/stderr.
        print(
            "Inspection failed ("
            + type(error).__name__
            + "). Check input directory, config, and output permissions.",
            file=sys.stderr,
        )
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
