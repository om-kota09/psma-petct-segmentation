"""Freeze patient-level partitions from a reviewed, pseudonymized pairing audit."""

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

NAMES = ("train", "validation", "test")


def validate_partitions(partitions):
    """Reject patient, study, or series reuse, including duplicate study records."""
    patients, studies, series = {}, set(), set()
    if set(partitions) != set(NAMES):
        raise ValueError("Expected train, validation, and test partitions")
    for name, rows in partitions.items():
        if not rows:
            raise ValueError("Every partition must contain at least one patient")
        for row in rows:
            patient = row["patient_id"]
            if patients.setdefault(patient, name) != name:
                raise ValueError("Patient leakage across partitions")
            if row["study_instance_uid"] in studies:
                raise ValueError("Repeated study across or within partitions")
            studies.add(row["study_instance_uid"])
            for field in ("pet", "ct", "seg"):
                if row[field] in series:
                    raise ValueError("Repeated series across or within partitions")
                series.add(row[field])


def make_splits(rows, *, seed=42, ratios=(0.7, 0.15, 0.15), smoke_test=False):
    """SHA256 ranking plus largest-remainder allocation; never split a patient."""
    if type(seed) is not int or not 0 <= seed <= 4294967295:
        raise ValueError("Seed must be an integer in [0, 4294967295]")
    if (
        len(ratios) != 3
        or any(not math.isfinite(r) or r <= 0 for r in ratios)
        or not math.isclose(sum(ratios), 1.0, abs_tol=1e-9, rel_tol=0)
    ):
        raise ValueError("Three positive finite ratios must sum to one")
    cohort = []
    for row in rows:
        if row.get("status") != "complete" or json.loads(row.get("issues", "null")) != []:
            raise ValueError("All input studies must have complete, issue-free pairing audits")
        item = {}
        for field, prefix in (
            ("patient_id", "patient"),
            ("study_instance_uid", "study"),
            ("pet", "series"),
            ("ct", "series"),
            ("seg", "series"),
        ):
            value = row.get(field, "")
            if not re.fullmatch(prefix + r"_[0-9a-f]{24}", value):
                raise ValueError("Missing or non-pseudonymized identity in pairing audit")
            item[field] = value
        cohort.append(item)
    cohort.sort(key=lambda row: (row["patient_id"], row["study_instance_uid"]))
    patients = sorted(
        {row["patient_id"] for row in cohort},
        key=lambda patient: (
            hashlib.sha256(f"patient-split-v1:{seed}:{patient}".encode()).digest(),
            patient,
        ),
    )
    if smoke_test and len(patients) != 3:
        raise ValueError("Smoke-test mode requires exactly three patients")
    quotas = [len(patients) * ratio for ratio in ratios]
    counts = [math.floor(value) for value in quotas]
    for index in sorted(range(3), key=lambda i: (-(quotas[i] - counts[i]), i))[
        : len(patients) - sum(counts)
    ]:
        counts[index] += 1
    if min(counts) == 0:
        raise ValueError(
            "Ratios produce an empty partition; use a larger cohort or explicit ratios"
        )
    partitions = {}
    offset = 0
    for name, count in zip(NAMES, counts, strict=True):
        chosen = set(patients[offset : offset + count])
        partitions[name] = [row for row in cohort if row["patient_id"] in chosen]
        offset += count
    validate_partitions(partitions)
    return {
        "schema_version": 1,
        "algorithm": "sha256-patient-rank-largest-remainder-v1",
        "seed": seed,
        "requested_ratios": dict(zip(NAMES, ratios, strict=True)),
        "scope": "three_patient_technical_smoke_test" if smoke_test else "candidate_research_split",
        "benchmark_validated": False,
        "cohort_sha256": hashlib.sha256(json.dumps(cohort, sort_keys=True).encode()).hexdigest(),
        "counts": {
            name: {
                "patients": len({r["patient_id"] for r in group}),
                "studies": len(group),
                "lesion_count": None,
            }
            for name, group in partitions.items()
        },
        "lesion_distribution": "unknown; DICOM segment counts are not lesion counts",
        "partitions": partitions,
    }


def save_splits(path, result):
    """Exclusive creation prevents accidental replacement of a frozen experiment."""
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) == result:
            return
        raise ValueError("Existing split differs; choose a new output for a new experiment")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairing-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/splits.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.15, 0.15))
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    try:
        audit = args.pairing_audit.read_bytes()
        rows = list(csv.DictReader(audit.decode("utf-8-sig").splitlines()))
        result = make_splits(rows, seed=args.seed, ratios=args.ratios, smoke_test=args.smoke_test)
        result["pairing_audit_sha256"] = hashlib.sha256(audit).hexdigest()
        save_splits(args.output, result)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Split generation failed: {exc}\n")
    print(json.dumps({"scope": result["scope"], "counts": result["counts"]}, indent=2))


if __name__ == "__main__":
    main()
