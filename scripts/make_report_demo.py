"""Layout demo for petct-predict on a synthetic phantom. No patient data.

Writes the torso phantom from scripts/synthetic_demo.py as a synthetic DICOM
study (PET in Bq/mL with a made-up dose and weight, CT in HU), runs
petct-predict on it with the locally trained PET+CT checkpoint and saves the
report's MIP panel as docs/figures/predict_report_demo.png.

The phantom is not a scan. What the model predicts on it says nothing about
performance; the figure only shows what the report looks like.

The DICOM writer here is also used by tests/test_predict.py.
"""

import argparse
import importlib.util
import json
import math
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.pixels import pack_bits
from pydicom.uid import (
    CTImageStorage,
    ExplicitVRLittleEndian,
    PositronEmissionTomographyImageStorage,
    SegmentationStorage,
)

ROOT = Path(__file__).resolve().parents[1]
CLASSES = {
    "CT": CTImageStorage,
    "PT": PositronEmissionTomographyImageStorage,
    "SEG": SegmentationStorage,
}
# Made-up acquisition: 70 kg, 200 MBq 18F injected one hour before the series.
WEIGHT_KG = 70.0
DOSE_BQ = 200e6
HALF_LIFE_S = 6586.0
UPTAKE_S = 3600.0
DEMO_TITLE = "Synthetic phantom - layout demo, not a result"


def uid(label):
    return "2.25." + str(uuid.uuid5(uuid.NAMESPACE_URL, label).int)


def suv_to_bqml():
    """Bq/mL per SUV unit for the made-up acquisition above."""
    decayed = DOSE_BQ * math.pow(2.0, -UPTAKE_S / HALF_LIFE_S)
    return decayed / (WEIGHT_KG * 1000.0)


def _dataset(ids, series, sop, modality, image, description):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CLASSES[modality]
    meta.MediaStorageSOPInstanceUID = uid(sop)
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = CLASSES[modality]
    ds.SOPInstanceUID = uid(sop)
    ds.PatientID = ids["patient_id"]
    ds.PatientName = ids["patient_name"]
    ds.PatientBirthDate = ids["birth_date"]
    ds.StudyInstanceUID = uid(ids["study"])
    ds.SeriesInstanceUID = uid(series)
    ds.FrameOfReferenceUID = uid(ids["study"] + "/frame")
    ds.Modality = modality
    ds.StudyDate = ids["study_date"]
    ds.SeriesDate = ids["study_date"]
    ds.SeriesTime = "110000"
    ds.SeriesDescription = description
    ds.Manufacturer = "Synthetic"
    ds.ManufacturerModelName = "Phantom"
    size = image.GetSize()
    spacing = image.GetSpacing()
    ds.Rows, ds.Columns = size[1], size[0]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.PixelSpacing = [spacing[1], spacing[0]]
    ds.SliceThickness = spacing[2]
    ds.SpacingBetweenSlices = spacing[2]
    return ds


def _pet_header(ds, units):
    ds.Units = units
    ds.DecayCorrection = "START"
    ds.CorrectedImage = ["ATTN", "DECY"]
    ds.PatientWeight = WEIGHT_KG
    radio = Dataset()
    radio.Radiopharmaceutical = "Synthetic tracer"
    radio.RadionuclideTotalDose = DOSE_BQ
    radio.RadionuclideHalfLife = HALF_LIFE_S
    radio.RadiopharmaceuticalStartDateTime = ds.SeriesDate + "100000"
    radio.RadiopharmaceuticalStartTime = "100000"
    ds.RadiopharmaceuticalInformationSequence = [radio]


def write_series(root, ids, image, modality, name, description, units="BQML"):
    """Write one axial series. PET ``image`` is in SUV, CT in HU. Returns the datasets."""
    array = sitk.GetArrayFromImage(image).astype(np.float64)
    if modality == "PT":
        values = array * suv_to_bqml()
        slope = max(float(values.max()), 1.0) / 60000.0
        stored, intercept = np.round(np.clip(values, 0, None) / slope), 0.0
    else:
        slope, intercept = 1.0, -1024.0
        stored = np.round(np.clip(array, -1024, 3071) + 1024)
    origin, spacing = image.GetOrigin(), image.GetSpacing()
    datasets = []
    for z in range(array.shape[0]):
        ds = _dataset(
            ids, ids["study"] + name, f"{ids['study']}{name}{z}", modality, image, description
        )
        ds.InstanceNumber = z + 1
        ds.ImagePositionPatient = [origin[0], origin[1], origin[2] + z * spacing[2]]
        ds.RescaleSlope = slope
        ds.RescaleIntercept = intercept
        if modality == "PT":
            _pet_header(ds, units)
        ds.PixelData = stored[z].astype(np.uint16).tobytes()
        path = Path(root) / name / f"{z:04d}"
        path.parent.mkdir(parents=True, exist_ok=True)
        ds.save_as(path, enforce_file_format=True)
        datasets.append(ds)
    return datasets


def write_seg(root, ids, pet_datasets, mask, z):
    """Single-frame binary SEG on PET plane ``z`` (enough for prepare_study)."""
    source = pet_datasets[z]
    seg = _dataset(ids, ids["study"] + "SEG", ids["study"] + "SEG0", "SEG", mask, "Synthetic SEG")
    seg.SegmentationType = "BINARY"
    seg.BitsAllocated = 1
    seg.BitsStored = 1
    seg.HighBit = 0
    seg.NumberOfFrames = 1
    segment = Dataset()
    segment.SegmentNumber = 1
    segment.SegmentLabel = "lesion"
    segment.SegmentAlgorithmType = "MANUAL"
    seg.SegmentSequence = [segment]
    ref = Dataset()
    ref.ReferencedSOPClassUID = source.SOPClassUID
    ref.ReferencedSOPInstanceUID = source.SOPInstanceUID
    series_ref = Dataset()
    series_ref.SeriesInstanceUID = source.SeriesInstanceUID
    series_ref.ReferencedInstanceSequence = [ref]
    seg.ReferencedSeriesSequence = [series_ref]
    group = Dataset()
    position = Dataset()
    position.ImagePositionPatient = list(source.ImagePositionPatient)
    group.PlanePositionSequence = [position]
    identifier = Dataset()
    identifier.ReferencedSegmentNumber = 1
    group.SegmentIdentificationSequence = [identifier]
    derivation = Dataset()
    derivation.SourceImageSequence = [ref]
    group.DerivationImageSequence = [derivation]
    seg.PerFrameFunctionalGroupsSequence = [group]
    seg.PixelData = pack_bits(sitk.GetArrayFromImage(mask)[z].astype(np.uint8))
    path = Path(root) / "SEG" / "0000"
    path.parent.mkdir(parents=True, exist_ok=True)
    seg.save_as(path, enforce_file_format=True)
    return seg


def write_study(root, suv, ct, mask=None, ids=None, pet_units="BQML"):
    """Write a synthetic PT + CT (+ optional single-plane SEG) study under ``root``."""
    ids = {
        "patient_id": "SYNTHETIC",
        "patient_name": "SYNTHETIC^PHANTOM",
        "birth_date": "19000101",
        "study_date": "20000101",
        "study": "phantom",
        **(ids or {}),
    }
    pet = write_series(root, ids, suv, "PT", "PT", "PET phantom", units=pet_units)
    write_series(root, ids, ct, "CT", "CT", "CT phantom")
    if mask is not None:
        positives = sitk.GetArrayFromImage(mask).sum(axis=(1, 2))
        write_seg(root, ids, pet, mask, int(np.argmax(positives)))
    return ids


def load_synthetic_demo():
    spec = importlib.util.spec_from_file_location(
        "synthetic_demo", ROOT / "scripts" / "synthetic_demo.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "outputs/cohort/runs/unet_petct")
    parser.add_argument("--work", type=Path, default=ROOT / "outputs/predict_demo")
    parser.add_argument(
        "--figure", type=Path, default=ROOT / "docs/figures/predict_report_demo.png"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    from petct.inference import main as predict
    from petct.visualization.report import mip_png

    pet, ct, _, lesions = load_synthetic_demo().make_case(args.seed)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    dicom = args.work / stamp / "dicom"
    write_study(dicom, pet, ct)
    out = args.work / stamp / "prediction"
    predict(
        [
            "--dicom", str(dicom),
            "--model-dir", str(args.model_dir),
            "--out", str(out),
            "--threads", str(args.threads),
        ]
    )  # fmt: skip
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    suv = sitk.ReadImage(str(out / "suv.nii.gz"))
    labels = sitk.ReadImage(str(out / "lesions.nii.gz"))
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    args.figure.write_bytes(mip_png(suv, labels, title=DEMO_TITLE, dpi=130))
    print(
        json.dumps(
            {
                "phantom_lesions_planted": len(lesions),
                "predicted": report["summary"],
                "figure": str(args.figure),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
