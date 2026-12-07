"""Extract DICOM metadata in memory, including enhanced/SEG functional groups."""

import math
from pathlib import Path

from pydicom.dataset import Dataset

IDENTITY = ("PatientID", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID")
PET_FIELDS = (
    "Units",
    "SUVType",
    "RescaleSlope",
    "RescaleIntercept",
    "DecayCorrection",
    "CorrectedImage",
    "PatientWeight",
    "AcquisitionTime",
    "AcquisitionDateTime",
    "AcquisitionDate",
    "SeriesTime",
    "StudyTime",
    "ActualFrameDuration",
    "DecayFactor",
    "DoseCalibrationFactor",
)
RADIO_FIELDS = (
    "Radiopharmaceutical",
    "RadionuclideTotalDose",
    "RadionuclideHalfLife",
    "RadiopharmaceuticalStartTime",
    "RadiopharmaceuticalStartDateTime",
)


def plain(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)) or type(value).__name__ == "MultiValue":
        return [plain(v) for v in value]
    return str(value)


def number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (ValueError, TypeError):
        return None


def vector(value, size):
    if value is None:
        return None
    try:
        values = [number(v) for v in value]
        return values if len(values) == size and None not in values else None
    except TypeError:
        return None


def first(ds, key):
    seq = getattr(ds, key, [])
    return seq[0] if seq else Dataset()


def references(ds):
    """Collect reference UIDs recursively; retain frame source associations separately."""
    found = {"series": set(), "studies": set(), "sops": set()}
    for element in ds:
        if element.VR != "SQ":
            continue
        for item in element.value:
            if element.keyword == "ReferencedSeriesSequence":
                uid = str(getattr(item, "SeriesInstanceUID", ""))
                if uid:
                    found["series"].add(uid)
            if element.keyword == "StudiesContainingOtherReferencedInstancesSequence":
                uid = str(getattr(item, "StudyInstanceUID", ""))
                if uid:
                    found["studies"].add(uid)
            uid = str(getattr(item, "ReferencedSOPInstanceUID", ""))
            if uid:
                # A detached study reference identifies the study, not a missing image file.
                is_study = element.keyword in {
                    "ReferencedStudySequence",
                    "RTReferencedStudySequence",
                }
                is_detached = (
                    str(getattr(item, "ReferencedSOPClassUID", "")) == "1.2.840.10008.3.1.2.3.1"
                )
                found["studies" if is_study and is_detached else "sops"].add(uid)
            child = references(item)
            for key in found:
                found[key].update(child[key])
    return {key: sorted(value) for key, value in found.items()}


def source_refs(ds):
    result = []
    for element in ds:
        if element.VR != "SQ":
            continue
        for item in element.value:
            if element.keyword == "SourceImageSequence":
                frames = getattr(item, "ReferencedFrameNumber", None)
                if frames is not None:
                    frames = list(frames) if hasattr(frames, "__iter__") else [frames]
                result.append(
                    {
                        "sop": str(getattr(item, "ReferencedSOPInstanceUID", "")),
                        "frames": [int(f) for f in frames] if frames else [],
                    }
                )
            result.extend(source_refs(item))
    return result


def extract(ds: Dataset, path: Path) -> dict:
    """Raw identity/free text is transient and MUST NOT be serialized directly."""
    obj = {key: str(getattr(ds, key, "")) for key in IDENTITY}
    obj.update(
        path=path,
        modality=str(getattr(ds, "Modality", "")),
        sop_class=str(getattr(ds, "SOPClassUID", "")),
        description=str(getattr(ds, "SeriesDescription", "")),
        date=str(getattr(ds, "StudyDate", "")),
        frame_of_reference=str(getattr(ds, "FrameOfReferenceUID", "")),
        rows=number(getattr(ds, "Rows", None)),
        columns=number(getattr(ds, "Columns", None)),
        manufacturer=str(getattr(ds, "Manufacturer", "")),
        model=str(getattr(ds, "ManufacturerModelName", "")),
        instance_number=number(getattr(ds, "InstanceNumber", None)),
        transfer_syntax=str(getattr(ds.file_meta, "TransferSyntaxUID", "")),
        refs=references(ds),
        series_references=[
            {"series": str(getattr(r, "SeriesInstanceUID", "")), "sops": references(r)["sops"]}
            for r in getattr(ds, "ReferencedSeriesSequence", [])
        ],
        issues=[],
    )
    count = number(getattr(ds, "NumberOfFrames", 1))
    obj["num_frames"] = int(count) if count and count.is_integer() and count > 0 else 0
    if not obj["num_frames"]:
        obj["issues"].append("invalid_frame_count")
    for key in IDENTITY:
        if not obj[key]:
            obj["issues"].append("missing_" + key)
    if obj["modality"] in {"PT", "CT", "SEG"}:
        if not obj["rows"] or not obj["columns"] or min(obj["rows"], obj["columns"]) <= 0:
            obj["issues"].append("invalid_dimensions")
        if not obj["frame_of_reference"]:
            obj["issues"].append("missing_frame_of_reference")
    if not obj["modality"]:
        obj["issues"].append("missing_modality")
    expected_classes = {
        "1.2.840.10008.5.1.4.1.1.2": "CT",
        "1.2.840.10008.5.1.4.1.1.2.1": "CT",
        "1.2.840.10008.5.1.4.1.1.128": "PT",
        "1.2.840.10008.5.1.4.1.1.130": "PT",
        "1.2.840.10008.5.1.4.1.1.66.4": "SEG",
    }
    if (
        obj["sop_class"] in expected_classes
        and expected_classes[obj["sop_class"]] != obj["modality"]
    ):
        obj["issues"].append("SOP_class_modality_mismatch")
    shared = first(ds, "SharedFunctionalGroupsSequence")
    per_frame = list(getattr(ds, "PerFrameFunctionalGroupsSequence", []))
    if obj["num_frames"] > 1 and len(per_frame) != obj["num_frames"]:
        obj["issues"].append("missing_or_inconsistent_per_frame_geometry")
    frames = []
    for index in range(min(obj["num_frames"], 100000)):
        group = per_frame[index] if index < len(per_frame) else Dataset()

        def attr(seq, key, group=group):
            for source in (group, shared):
                item = first(source, seq)
                if hasattr(item, key):
                    return getattr(item, key)
            return getattr(ds, key, None)

        frame = {
            "index": index,
            "orientation": vector(attr("PlaneOrientationSequence", "ImageOrientationPatient"), 6),
            "origin": vector(attr("PlanePositionSequence", "ImagePositionPatient"), 3),
            "spacing": vector(attr("PixelMeasuresSequence", "PixelSpacing"), 2),
            "thickness": number(attr("PixelMeasuresSequence", "SliceThickness")),
            "spacing_between": number(attr("PixelMeasuresSequence", "SpacingBetweenSlices")),
            "slope": number(attr("PixelValueTransformationSequence", "RescaleSlope")),
            "intercept": number(attr("PixelValueTransformationSequence", "RescaleIntercept")),
            "segment": number(
                getattr(
                    first(group, "SegmentIdentificationSequence"), "ReferencedSegmentNumber", None
                )
            ),
            "sources": source_refs(group) or source_refs(shared),
        }
        frames.append(frame)
    if obj["num_frames"] > 100000:
        obj["issues"].append("frame_metadata_limit_exceeded")
    obj["frames"] = frames
    obj["pet"] = {key: plain(getattr(ds, key, None)) for key in PET_FIELDS}
    radios = []
    for radio in getattr(ds, "RadiopharmaceuticalInformationSequence", []):
        record = {key: plain(getattr(radio, key, None)) for key in RADIO_FIELDS}
        record["radionuclide_codes"] = [
            {
                "scheme": str(getattr(c, "CodingSchemeDesignator", "")),
                "code": str(getattr(c, "CodeValue", "")),
                "meaning": str(getattr(c, "CodeMeaning", "")),
            }
            for c in getattr(radio, "RadionuclideCodeSequence", [])
        ]
        radios.append(record)
    obj["pet"]["radiopharmaceuticals"] = radios
    obj["segmentation_type"] = str(getattr(ds, "SegmentationType", ""))
    obj["segments"] = [
        {
            "number": number(getattr(s, "SegmentNumber", None)),
            "label": str(getattr(s, "SegmentLabel", "")),
            "property_codes": [
                {
                    "scheme": str(getattr(c, "CodingSchemeDesignator", "")),
                    "code": str(getattr(c, "CodeValue", "")),
                }
                for c in getattr(s, "SegmentedPropertyTypeCodeSequence", [])
            ],
        }
        for s in getattr(ds, "SegmentSequence", [])
    ]
    if obj["modality"] == "SEG":
        if obj["segmentation_type"] not in {"BINARY", "FRACTIONAL", "LABELMAP"}:
            obj["issues"].append("unknown_segmentation_type")
        numbers = [s["number"] for s in obj["segments"]]
        if (
            not numbers
            or any(n is None or n <= 0 or not n.is_integer() for n in numbers)
            or len(set(numbers)) != len(numbers)
        ):
            obj["issues"].append("invalid_segment_sequence")
        if not obj["refs"]["series"] and not obj["refs"]["sops"]:
            obj["issues"].append("missing_seg_references")
        for frame in frames:
            if frame["segment"] not in numbers:
                obj["issues"].append("invalid_frame_segment_reference")
            if not frame["sources"]:
                obj["issues"].append("frame_source_reference_missing")
    return obj
