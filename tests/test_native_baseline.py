from pathlib import Path

import pydicom
import pytest

from petct.evaluation.native_baseline import reviewed_seg


def segment():
    ds = pydicom.Dataset()
    ds.SegmentationType = "BINARY"
    item = pydicom.Dataset()
    item.SegmentLabel = "Tumor lesions"
    item.SegmentAlgorithmType = "MANUAL"
    code = pydicom.Dataset()
    code.CodingSchemeDesignator = "SCT"
    code.CodeValue = "108369006"
    item.SegmentedPropertyTypeCodeSequence = [code]
    ds.SegmentSequence = [item]
    return ds


def test_reviewed_tumor_semantics(monkeypatch):
    ds = segment()
    monkeypatch.setattr(pydicom, "dcmread", lambda *a, **k: ds)
    obj = {"path": Path("synthetic.dcm")}
    assert reviewed_seg({"objects": [obj]}) == obj


@pytest.mark.parametrize(
    "field,value",
    [("SegmentLabel", "Organ"), ("SegmentAlgorithmType", "AUTOMATIC"), ("SegmentLabel", "")],
)
def test_other_semantics_not_silently_promoted(monkeypatch, field, value):
    ds = segment()
    setattr(ds.SegmentSequence[0], field, value)
    monkeypatch.setattr(pydicom, "dcmread", lambda *a, **k: ds)
    with pytest.raises(ValueError, match="semantics"):
        reviewed_seg({"objects": [{"path": Path("synthetic.dcm")}]})


def test_multiple_segments_rejected(monkeypatch):
    ds = segment()
    ds.SegmentSequence.append(ds.SegmentSequence[0])
    monkeypatch.setattr(pydicom, "dcmread", lambda *a, **k: ds)
    with pytest.raises(ValueError, match="one binary"):
        reviewed_seg({"objects": [{"path": Path("synthetic.dcm")}]})
