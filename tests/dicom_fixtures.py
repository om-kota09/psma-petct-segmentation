"""Tiny synthetic DICOM generator. No patient data or downloaded fixtures."""

import uuid
from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.pixels import pack_bits
from pydicom.uid import (
    CTImageStorage,
    ExplicitVRLittleEndian,
    PositronEmissionTomographyImageStorage,
    SegmentationStorage,
)


def uid(label):
    return "2.25." + str(uuid.uuid5(uuid.NAMESPACE_URL, label).int)


def base(patient, study, series, sop, modality):
    meta = FileMetaDataset()
    classes = {
        "CT": CTImageStorage,
        "PT": PositronEmissionTomographyImageStorage,
        "SEG": SegmentationStorage,
    }
    meta.MediaStorageSOPClassUID = classes[modality]
    meta.MediaStorageSOPInstanceUID = uid(sop)
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = classes[modality]
    ds.SOPInstanceUID = uid(sop)
    ds.PatientID = patient
    ds.PatientName = "PRIVATE^NAME"
    ds.StudyInstanceUID = uid(study)
    ds.SeriesInstanceUID = uid(series)
    ds.Modality = modality
    ds.StudyDate = "20240101"
    ds.SeriesDescription = "PRIVATE description " + patient
    ds.FrameOfReferenceUID = uid(study + "/frame")
    ds.Rows = 16
    ds.Columns = 16
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.ImagePositionPatient = [0, 0, 0]
    ds.PixelSpacing = [2, 2]
    ds.SliceThickness = 3
    ds.SpacingBetweenSlices = 3
    ds.RescaleSlope = 1
    ds.RescaleIntercept = 0
    ds.Manufacturer = "Synthetic"
    ds.ManufacturerModelName = "Fixture"
    return ds


def save(ds, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(path, enforce_file_format=True)
    return path


def study_fixture(root: Path, patient="PRIVATE_PATIENT", study="studyA", ct_spacing=2, empty=False):
    paths = {"PT": [], "CT": [], "SEG": []}
    datasets = {"PT": [], "CT": [], "SEG": []}
    for modality in ("PT", "CT"):
        for index in range(3):
            ds = base(patient, study, study + modality, f"{study}{modality}{index}", modality)
            ds.InstanceNumber = index + 1
            ds.ImagePositionPatient = [0, 0, index * 3]
            if modality == "CT":
                ds.PixelSpacing = [ct_spacing, ct_spacing]
            else:
                ds.Units = "BQML"
                ds.PatientWeight = 70
                ds.DecayCorrection = "START"
                ds.CorrectedImage = ["ATTN", "DECY"]
                ds.AcquisitionDateTime = "20240101110000"
                ds.AcquisitionTime = "110000"
                radio = Dataset()
                radio.Radiopharmaceutical = "Synthetic tracer"
                radio.RadionuclideTotalDose = 100000000
                radio.RadionuclideHalfLife = 6586
                radio.RadiopharmaceuticalStartDateTime = "20240101100000"
                radio.RadiopharmaceuticalStartTime = "100000"
                code = Dataset()
                code.CodingSchemeDesignator = "SCT"
                code.CodeValue = "77004003"
                code.CodeMeaning = "Fluorine-18"
                radio.RadionuclideCodeSequence = [code]
                ds.RadiopharmaceuticalInformationSequence = [radio]
            ds.PixelData = (np.arange(256).reshape(16, 16).astype(np.uint16) + index).tobytes()
            paths[modality].append(save(ds, root / study / f"mixed_{modality}_{2 - index}"))
            datasets[modality].append(ds)
    seg = base(patient, study, study + "SEG", study + "SEG0", "SEG")
    seg.SegmentationType = "BINARY"
    seg.BitsAllocated = 1
    seg.BitsStored = 1
    seg.HighBit = 0
    seg.NumberOfFrames = 1
    segment = Dataset()
    segment.SegmentNumber = 1
    segment.SegmentLabel = "PRIVATE_LABEL"
    segment.SegmentAlgorithmType = "MANUAL"
    seg.SegmentSequence = [segment]
    source = datasets["PT"][1]
    ref = Dataset()
    ref.ReferencedSOPClassUID = source.SOPClassUID
    ref.ReferencedSOPInstanceUID = source.SOPInstanceUID
    series_ref = Dataset()
    series_ref.SeriesInstanceUID = source.SeriesInstanceUID
    series_ref.ReferencedInstanceSequence = [ref]
    seg.ReferencedSeriesSequence = [series_ref]
    group = Dataset()
    position = Dataset()
    position.ImagePositionPatient = [0, 0, 3]
    group.PlanePositionSequence = [position]
    identifier = Dataset()
    identifier.ReferencedSegmentNumber = 1
    group.SegmentIdentificationSequence = [identifier]
    derivation = Dataset()
    derivation.SourceImageSequence = [ref]
    group.DerivationImageSequence = [derivation]
    seg.PerFrameFunctionalGroupsSequence = [group]
    mask = np.zeros((16, 16), dtype=np.uint8)
    if not empty:
        mask[5:10, 6:11] = 1
    seg.PixelData = pack_bits(mask)
    paths["SEG"].append(save(seg, root / study / "annotation_without_extension"))
    datasets["SEG"].append(seg)
    return paths, datasets
