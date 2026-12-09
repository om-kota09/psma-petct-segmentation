"""Download one complete CT/PT/SEG study per patient from TCIA PSMA-PET-CT-Lesions v2.

Reads a series inventory (JSON list as returned by the NBIA ``getSeries`` API,
or fetched live with --fetch-inventory), keeps studies that have CT, PT and
SEG, picks one study per patient with a seeded random choice, and downloads
each series through the public NBIA ``getImage`` endpoint. Every ZIP is CRC
checked, every DICOM header is checked against the inventory (patient, study,
series, object count), and ZIPs are deleted after extraction. Reruns skip
series that are already complete, so the script can be stopped and resumed.

Layout: <root>/<PatientID>/<Modality>_<SeriesInstanceUID>/<SOPInstanceUID>.dcm
"""

import argparse
import io
import json
import random
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pydicom

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
COLLECTION = "PSMA-PET-CT-Lesions"


def fetch_inventory():
    url = f"{API}/getSeries?" + urllib.parse.urlencode({"Collection": COLLECTION})
    with urllib.request.urlopen(url, timeout=120) as response:
        return json.loads(response.read())


def choose_studies(inventory, seed, limit):
    studies = defaultdict(list)
    for row in inventory:
        studies[(row["PatientID"], row["StudyInstanceUID"])].append(row)
    by_patient = defaultdict(list)
    for (patient, study), rows in studies.items():
        modalities = [r["Modality"] for r in rows]
        if sorted(modalities) == ["CT", "PT", "SEG"]:
            by_patient[patient].append(study)
    rng = random.Random(seed)
    chosen = []
    for patient in sorted(by_patient):
        study = rng.choice(sorted(by_patient[patient]))
        chosen.extend(studies[(patient, study)])
    patients = sorted({r["PatientID"] for r in chosen})
    if limit:
        keep = set(rng.sample(patients, min(limit, len(patients))))
        chosen = [r for r in chosen if r["PatientID"] in keep]
    return chosen


def download_series(row, root, retries=4):
    dest = root / row["PatientID"] / f"{row['Modality']}_{row['SeriesInstanceUID']}"
    done = dest / ".complete"
    if done.exists():
        return "skipped"
    dest.mkdir(parents=True, exist_ok=True)
    url = f"{API}/getImage?" + urllib.parse.urlencode(
        {"SeriesInstanceUID": row["SeriesInstanceUID"]}
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=300) as response:
                payload = response.read()
            break
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(10 * (attempt + 1))
    seen = set()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP CRC failure")
        for info in archive.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".dcm"):
                continue
            data = archive.read(info)
            ds = pydicom.dcmread(io.BytesIO(data), stop_before_pixels=True)
            if (
                str(ds.PatientID) != row["PatientID"]
                or str(ds.StudyInstanceUID) != row["StudyInstanceUID"]
                or str(ds.SeriesInstanceUID) != row["SeriesInstanceUID"]
            ):
                raise ValueError("DICOM identity does not match the inventory")
            sop = str(ds.SOPInstanceUID)
            if sop in seen or not all(c in "0123456789." for c in sop):
                raise ValueError("Duplicate or malformed SOP Instance UID")
            seen.add(sop)
            (dest / f"{sop}.dcm").write_bytes(data)
    if len(seen) != int(row["ImageCount"]):
        raise ValueError(f"Expected {row['ImageCount']} objects, got {len(seen)}")
    done.write_text(json.dumps({"objects": len(seen), "bytes": len(payload)}))
    return "downloaded"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root", type=Path, required=True, help="dataset folder (outside the repo)"
    )
    parser.add_argument("--inventory", type=Path, help="saved getSeries JSON")
    parser.add_argument("--fetch-inventory", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit", type=int, help="maximum number of patients")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if bool(args.inventory) == args.fetch_inventory:
        parser.error("give exactly one of --inventory or --fetch-inventory")
    inventory = (
        fetch_inventory() if args.fetch_inventory else json.loads(args.inventory.read_text())
    )
    rows = choose_studies(inventory, args.seed, args.limit)
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "cohort.json").write_text(json.dumps(rows, indent=1))
    total = sum(int(r["FileSize"]) for r in rows)
    patients = len({r["PatientID"] for r in rows})
    print(f"{patients} patients, {len(rows)} series, {total / 1e9:.1f} GB", flush=True)
    done = failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_series, r, args.root): r for r in rows}
        for future, row in futures.items():
            try:
                future.result()
                done += 1
            except Exception as error:  # report and continue; a rerun retries it
                failed += 1
                print(f"FAILED {row['PatientID']} {row['Modality']}: {error}", flush=True)
            if (done + failed) % 25 == 0:
                print(f"{done + failed}/{len(rows)} series ({failed} failed)", flush=True)
    print(f"DONE {done} ok, {failed} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
