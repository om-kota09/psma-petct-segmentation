"""Recursive metadata discovery, no filename-based modality inference or raw-data edits."""

import os
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import pydicom

from petct.data.metadata import extract


def discover(root: Path) -> tuple[list[dict], list[dict], dict]:
    if not root.is_dir():
        raise ValueError("Dataset root must be an existing directory")
    objects, quality = [], []
    stats = {
        "total_files_inspected": 0,
        "total_local_bytes": 0,
        "unreadable_or_non_dicom_files": 0,
        "header_failures": 0,
        "non_dicom_files": 0,
        "symlinks_skipped": 0,
    }

    def walk_error(error):
        quality.append({"path": str(error.filename), "issue": "directory_unreadable"})

    for directory, dirs, names in os.walk(root, followlinks=False, onerror=walk_error):
        dirs[:] = sorted(d for d in dirs if not Path(directory, d).is_symlink())
        for name in sorted(names):
            path = Path(directory, name)
            if path.is_symlink():
                stats["symlinks_skipped"] += 1
                continue
            stats["total_files_inspected"] += 1
            try:
                stats["total_local_bytes"] += path.stat().st_size
                with warnings.catch_warnings(record=True) as notices:
                    warnings.simplefilter("always")
                    # Stop before PixelData: header discovery never reads or decodes pixel payloads.
                    ds = pydicom.dcmread(path, stop_before_pixels=True, force=False)
                    obj = extract(ds, path)
                if not obj["sop_class"] or not obj["SOPInstanceUID"]:
                    raise ValueError("Missing DICOM identity")
                if notices:
                    obj["issues"].append("dicom_parser_warning")
                objects.append(obj)
            except pydicom.errors.InvalidDicomError:
                try:
                    # Some legitimate datasets omit the Part 10 preamble.
                    with warnings.catch_warnings(record=True):
                        warnings.simplefilter("always")
                        ds = pydicom.dcmread(path, force=True, stop_before_pixels=True)
                        if not getattr(ds, "SOPClassUID", None) or not getattr(
                            ds, "SOPInstanceUID", None
                        ):
                            raise ValueError("Not identifiable as DICOM")
                        obj = extract(ds, path)
                    obj["issues"].append("missing_part10_preamble")
                    objects.append(obj)
                except Exception:
                    stats["non_dicom_files"] += 1
                    stats["unreadable_or_non_dicom_files"] += 1
                    quality.append({"path": path, "issue": "non_dicom_or_unrecognized_file"})
            except Exception as error:
                stats["header_failures"] += 1
                stats["unreadable_or_non_dicom_files"] += 1
                # Never log exception text, which can contain paths or patient metadata.
                quality.append({"path": path, "issue": "header_error_" + type(error).__name__})
    uids = Counter(o["SOPInstanceUID"] for o in objects)
    stats["duplicate_sop_uids"] = sum(n > 1 for n in uids.values())
    stats["duplicate_extra_instances"] = sum(n - 1 for n in uids.values() if n > 1)
    series_owners, study_owners = defaultdict(set), defaultdict(set)
    for obj in objects:
        series_owners[obj["SeriesInstanceUID"]].add((obj["PatientID"], obj["StudyInstanceUID"]))
        study_owners[obj["StudyInstanceUID"]].add(obj["PatientID"])
    for obj in objects:
        if uids[obj["SOPInstanceUID"]] > 1:
            obj["issues"].append("duplicate_sop_uid")
        if len(series_owners[obj["SeriesInstanceUID"]]) > 1:
            obj["issues"].append("series_uid_multiple_owners")
        if len(study_owners[obj["StudyInstanceUID"]]) > 1:
            obj["issues"].append("study_uid_multiple_patients")
        quality.extend({"path": obj["path"], "issue": issue} for issue in set(obj["issues"]))
    stats["dicom_objects_discovered"] = len(objects)
    return objects, quality, stats


def group_series(objects: list[dict]) -> list[dict]:
    """Group by metadata keys; incomplete keys never merge unrelated files."""
    groups = defaultdict(list)
    for obj in objects:
        keys = tuple(
            obj[k] or "missing:" + str(obj["path"])
            for k in ("PatientID", "StudyInstanceUID", "SeriesInstanceUID")
        )
        groups[keys].append(obj)
    series = []
    for key, items in sorted(groups.items()):
        modalities = {o["modality"] for o in items}
        issues = sorted({i for o in items for i in o["issues"]})
        if len(modalities) != 1:
            issues.append("inconsistent_modality")
        for field in ("date", "manufacturer", "model"):
            if len({o[field] for o in items}) > 1:
                issues.append("inconsistent_" + field)
        series.append(
            {
                "key": key,
                "objects": items,
                "modality": next(iter(modalities)) if len(modalities) == 1 else "inconsistent",
                "issues": issues,
            }
        )
    return series
