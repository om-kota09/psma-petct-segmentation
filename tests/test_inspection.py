import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from dicom_fixtures import save, study_fixture, uid

from petct.data.discovery import discover, group_series
from petct.data.geometry import compare, geometry
from petct.data.inspect import inspect_dataset, resolve_root
from petct.data.metadata import extract
from petct.data.pairing import pair_studies
from petct.data.pet_audit import audit_pet, readiness
from petct.data.privacy import Privacy
from petct.visualization.qa import make_qa, validate_pixels


@pytest.fixture
def sample(tmp_path):
    root = tmp_path / "raw"
    paths, datasets = study_fixture(root)
    return root, paths, datasets


def run_pair(root):
    objects, _, _ = discover(root)
    series = group_series(objects)
    return objects, series, pair_studies(series, objects)


def test_metadata_detection_ignores_filenames(sample):
    root, _, _ = sample
    objects, _, stats = discover(root)
    assert len(objects) == 7
    assert stats["total_files_inspected"] == 7
    assert {o["modality"] for o in objects} == {"PT", "CT", "SEG"}
    assert {o["rows"] for o in objects} == {16}
    assert all(o["StudyInstanceUID"] for o in objects)


def test_patient_and_repeat_study_grouping(sample):
    root, _, _ = sample
    study_fixture(root, study="studyB")
    study_fixture(root, patient="SECOND_PRIVATE", study="studyC")
    objects, series, pairs = run_pair(root)
    assert len({o["PatientID"] for o in objects}) == 2
    assert len(series) == 9
    assert len(pairs) == 3
    assert all(p["status"] == "complete" for p in pairs)


def test_seg_direct_references(sample):
    _, _, datasets = sample
    obj = extract(datasets["SEG"][0], Path("placeholder"))
    assert obj["segments"][0]["label"] == "PRIVATE_LABEL"
    assert obj["refs"]["series"] == [uid("studyAPT")]
    assert obj["frames"][0]["sources"][0]["sop"] == uid("studyAPT1")
    assert obj["frames"][0]["origin"] == [0, 0, 3]


def test_complete_pair_and_reference_plane(sample):
    objects, _, pairs = run_pair(sample[0])
    assert pairs[0]["status"] == "complete"
    assert pairs[0]["references"][0]["frames_verified_on_source_grid"] == 1
    assert "pet:direct_SEG_reference" in pairs[0]["evidence"]
    assert len(objects) == 7


@pytest.mark.parametrize(
    "modality,status", [("PT", "missing_pet"), ("CT", "missing_ct"), ("SEG", "missing_seg")]
)
def test_missing_modalities(sample, modality, status):
    root, paths, _ = sample
    for path in paths[modality]:
        path.unlink()
    assert status in run_pair(root)[2][0]["issues"]


def test_duplicate_uid_detected(sample):
    root, paths, _ = sample
    shutil.copyfile(paths["PT"][0], root / "duplicate")
    objects, _, stats = discover(root)
    assert stats["duplicate_sop_uids"] == 1
    assert stats["duplicate_extra_instances"] == 1
    assert sum("duplicate_sop_uid" in o["issues"] for o in objects) == 2
    assert run_pair(root)[2][0]["status"] != "complete"


def test_multiple_ct_ambiguous(sample):
    root, _, datasets = sample
    ds = datasets["CT"][0]
    ds.ImagePositionPatient = [0, 0, 3]
    ds.SeriesInstanceUID = uid("extraCT")
    ds.SOPInstanceUID = uid("extraSOP")
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    save(ds, root / "another")
    assert "ambiguous_ct" in run_pair(root)[2][0]["issues"]


def test_direct_pet_reference_disambiguates(sample):
    root, _, datasets = sample
    ds = datasets["PT"][0]
    ds.SeriesInstanceUID = uid("extraPT")
    ds.SOPInstanceUID = uid("extraPTsop")
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    save(ds, root / "extra")
    pair = run_pair(root)[2][0]
    assert pair["selected"]["pet"]["key"][2] == uid("studyAPT")


def test_frame_of_reference_mismatch(sample):
    root, paths, datasets = sample
    for path, ds in zip(paths["CT"], datasets["CT"], strict=True):
        ds.FrameOfReferenceUID = uid("wrong_frame")
        save(ds, path)
    assert "geometry_mismatch" in run_pair(root)[2][0]["issues"]


def test_reference_wrong_source_frame(sample):
    root, paths, datasets = sample
    seg = datasets["SEG"][0]
    seg.PerFrameFunctionalGroupsSequence[0].DerivationImageSequence[0].SourceImageSequence[
        0
    ].ReferencedFrameNumber = 7
    save(seg, paths["SEG"][0])
    pair = run_pair(root)[2][0]
    assert "reference_mismatch" in pair["issues"]
    assert "invalid_source_frame_number" in pair["references"][0]["issues"]


def test_cross_patient_reference(sample):
    root, paths, datasets = sample
    _, other = study_fixture(root, patient="OTHER", study="other")
    ds = datasets["SEG"][0]
    ds.ReferencedSeriesSequence[0].SeriesInstanceUID = other["PT"][0].SeriesInstanceUID
    save(ds, paths["SEG"][0])
    assert any("reference_mismatch" in p["issues"] for p in run_pair(root)[2])


def test_geometry_same_and_different_resolution(sample, tmp_path):
    _, series, _ = run_pair(sample[0])
    ct = next(s for s in series if s["modality"] == "CT")
    pt = next(s for s in series if s["modality"] == "PT")
    assert compare(geometry(ct), geometry(pt))["status"] == "same_grid"
    root = tmp_path / "different"
    study_fixture(root, ct_spacing=1)
    _, _, pairs = run_pair(root)
    assert pairs[0]["comparisons"][0]["status"] == "compatible_frame_different_grid"


def test_missing_slice_and_nonmonotonic_order(sample):
    root, paths, datasets = sample
    ds = datasets["CT"][1]
    ds.ImagePositionPatient = [0, 0, 9]
    save(ds, paths["CT"][1])
    _, series, _ = run_pair(root)
    issues = next(s for s in series if s["modality"] == "CT")["geometry"]["issues"]
    assert "irregular_spacing_or_possible_missing_slices" in issues
    assert "nonmonotonic_instance_number_order" in issues


def test_missing_metadata_and_bad_file(sample):
    root, paths, datasets = sample
    ds = datasets["CT"][0]
    del ds.PatientID
    del ds.ImageOrientationPatient
    save(ds, paths["CT"][0])
    (root / "not_dicom.txt").write_text("This is not a DICOM object")
    objects, quality, stats = discover(root)
    assert stats["unreadable_or_non_dicom_files"] == 1
    assert any(q["issue"] == "missing_PatientID" for q in quality)
    assert any("missing_PatientID" in o["issues"] for o in objects)


def test_pet_metadata_candidate(sample):
    _, _, datasets = sample
    obj = extract(datasets["PT"][0], Path("dummy"))
    assert obj["pet"]["Units"] == "BQML"
    assert readiness(obj["pet"])[0] == "suvbw_computable"
    _, series, _ = run_pair(sample[0])
    assert audit_pet(next(s for s in series if s["modality"] == "PT"))["radionuclide"] == "18F"


@pytest.mark.parametrize(
    "updates,status",
    [
        ({"Units": None}, "units_unknown"),
        ({"Units": "GML", "SUVType": None}, "requires_manual_review"),
        ({"Units": "GML", "SUVType": "BW"}, "already_suv"),
        ({"Units": "CNTS"}, "requires_manual_review"),
        ({"PatientWeight": None}, "metadata_incomplete"),
        ({"DecayCorrection": "NONE"}, "requires_manual_review"),
        ({"AcquisitionDateTime": None}, "requires_manual_review"),
    ],
)
def test_pet_readiness_does_not_assume_suv(sample, updates, status):
    obj = extract(sample[2]["PT"][0], Path("dummy"))
    obj["pet"].update(updates)
    assert readiness(obj["pet"])[0] == status


def test_pet_inconsistent_units(sample):
    root, paths, datasets = sample
    datasets["PT"][0].Units = "CNTS"
    save(datasets["PT"][0], paths["PT"][0])
    _, series, _ = run_pair(root)
    assert (
        audit_pet(next(s for s in series if s["modality"] == "PT"))["suv_readiness"]
        == "requires_manual_review"
    )


def test_manifest_privacy_and_summary(sample, tmp_path, capsys):
    root, _, datasets = sample
    outputs = tmp_path / "reports_out"
    result = inspect_dataset(root, outputs, synthetic=True)
    assert result["real_files_inspected"] == 0
    assert result["patients_discovered"] == 1
    assert result["complete_groups"] == 1
    reports = list((outputs / "reports").glob("*"))
    assert len(reports) == 9
    text = "".join(p.read_text() for p in reports)
    for forbidden in ("PRIVATE", str(root), "20240101", datasets["PT"][0].SOPInstanceUID):
        assert forbidden not in text
    assert "PRIVATE" not in capsys.readouterr().out
    assert "patient_" in text


def test_limit_preserves_whole_study_and_labels_scope(sample, tmp_path):
    root, _, _ = sample
    study_fixture(root, study="second")
    result = inspect_dataset(root, tmp_path / "limited", max_studies=1, synthetic=True)
    assert result["studies_discovered"] == 2
    assert result["studies_audited"] == 1
    assert result["dicom_objects_discovered"] == 14
    assert result["series_counts_audited"] == {"CT": 1, "PT": 1, "SEG": 1}


def test_root_precedence_and_missing(tmp_path):
    assert resolve_root("cli", "config", {"PETCT_DATASET_ROOT": "env"}) == Path("cli").resolve()
    assert resolve_root(None, "config", {"PETCT_DATASET_ROOT": "env"}) == Path("env").resolve()
    assert resolve_root(None, None, {}) is None
    result = inspect_dataset(None, tmp_path / "none")
    assert result["status"] == "dataset_not_configured"
    assert result["real_studies_inspected"] == 0
    with pytest.raises(ValueError):
        inspect_dataset(tmp_path / "missing", tmp_path / "output")


def test_never_write_into_raw_root(sample):
    with pytest.raises(ValueError, match="outside"):
        inspect_dataset(sample[0], sample[0] / "output")


def test_pixels_and_qa(sample, tmp_path):
    objects, _, pairs = run_pair(sample[0])
    assert all(row["issue"] == "pixels_valid" for row in validate_pixels(objects))
    result = make_qa(pairs[0], tmp_path / "qa", Privacy(b"x" * 32))
    assert result["status"] == "created"
    assert result["details"] == "native_grid_overlays"
    assert (tmp_path / "qa" / result["figure"]).is_file()


def test_different_grid_withholds_overlay(tmp_path):
    root = tmp_path / "raw"
    study_fixture(root, ct_spacing=1)
    pairs = run_pair(root)[2]
    result = make_qa(pairs[0], tmp_path / "qa", Privacy(b"x" * 32))
    assert result["status"] == "created"
    assert result["details"] == "CT_overlay_withheld_diagnostic_only"


def test_truncated_pixels_flagged(sample):
    root, paths, datasets = sample
    ds = datasets["PT"][0]
    ds.PixelData = b"\0\0"
    save(ds, paths["PT"][0])
    objects, _, _ = discover(root)
    assert any(row["issue"].startswith("pixel_decode_failed") for row in validate_pixels(objects))


def test_empty_seg_not_interpreted_as_no_seg(tmp_path):
    root = tmp_path / "raw"
    study_fixture(root, empty=True)
    objects, _, _ = run_pair(root)
    validate_pixels(objects)
    seg = next(o for o in objects if o["modality"] == "SEG")
    assert seg["seg_nonzero_samples"] == 0
    assert len(seg["segments"]) == 1


def test_cli_hides_raw_path_on_error(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "petct.data.inspect",
            "--dataset-root",
            str(tmp_path / "PRIVATE_PATIENT"),
            "--output-dir",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "PRIVATE" not in result.stdout + result.stderr
    assert "Traceback" not in result.stderr


def test_summary_json_valid(sample, tmp_path):
    inspect_dataset(sample[0], tmp_path / "out", check_pixels=True, qa_studies=1, synthetic=True)
    result = json.loads((tmp_path / "out/reports/dataset_summary.json").read_text())
    assert result["qa_figures_created"] == 1
    assert result["synthetic"] is True


def test_enhanced_functional_groups_and_source_frames(sample):
    from pydicom.dataset import Dataset

    root, paths, datasets = sample
    ds = datasets["PT"][0]
    ds.NumberOfFrames = 3
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.130"
    ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID
    del ds.ImageOrientationPatient
    del ds.ImagePositionPatient
    del ds.PixelSpacing
    shared = Dataset()
    orientation = Dataset()
    orientation.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    shared.PlaneOrientationSequence = [orientation]
    measures = Dataset()
    measures.PixelSpacing = [2, 2]
    measures.SliceThickness = 3
    shared.PixelMeasuresSequence = [measures]
    ds.SharedFunctionalGroupsSequence = [shared]
    groups = []
    for z in (0, 3, 6):
        group = Dataset()
        plane = Dataset()
        plane.ImagePositionPatient = [0, 0, z]
        group.PlanePositionSequence = [plane]
        groups.append(group)
    ds.PerFrameFunctionalGroupsSequence = groups
    ds.PixelData = ds.PixelData * 3
    save(ds, paths["PT"][0])
    for path in paths["PT"][1:]:
        path.unlink()
    seg = datasets["SEG"][0]
    ref = seg.PerFrameFunctionalGroupsSequence[0].DerivationImageSequence[0].SourceImageSequence[0]
    ref.ReferencedSOPInstanceUID = ds.SOPInstanceUID
    ref.ReferencedFrameNumber = 2
    seg.ReferencedSeriesSequence[0].ReferencedInstanceSequence = [ref]
    save(seg, paths["SEG"][0])
    _, series, pairs = run_pair(root)
    pet = next(s for s in series if s["modality"] == "PT")
    assert pet["geometry"]["dimensions"] == [16, 16, 3]
    assert pairs[0]["references"][0]["frames_verified_on_source_grid"] == 1
    assert audit_pet(pet)["suv_readiness"] == "requires_manual_review"


def test_invalid_segment_id_is_reported(sample):
    root, paths, datasets = sample
    seg = datasets["SEG"][0]
    seg.PerFrameFunctionalGroupsSequence[0].SegmentIdentificationSequence[
        0
    ].ReferencedSegmentNumber = 9
    save(seg, paths["SEG"][0])
    assert "metadata_quality_issue" in run_pair(root)[2][0]["issues"]


def test_invalid_dimensions_block_pair(sample):
    root, paths, datasets = sample
    datasets["CT"][0].Rows = 0
    save(datasets["CT"][0], paths["CT"][0])
    assert run_pair(root)[2][0]["status"] != "complete"


def test_unknown_modality_not_inferred_from_directory(sample):
    root, paths, datasets = sample
    datasets["PT"][0].Modality = "MR"
    save(datasets["PT"][0], paths["PT"][0])
    objects, _, _ = discover(root)
    assert any("SOP_class_modality_mismatch" in o["issues"] for o in objects)


def test_pseudonyms_are_keyed_and_stable():
    a, b = Privacy(b"a" * 32), Privacy(b"b" * 32)
    assert a.token("patient", "person") == a.token("patient", "person")
    assert a.token("patient", "person") != b.token("patient", "person")
    assert a.token("patient", "person") != a.token("study", "person")


def test_missing_part10_header_is_not_filename_dependent(sample):
    root, paths, _ = sample
    path = paths["CT"][0]
    path.write_bytes(path.read_bytes()[132:])
    objects, _, _ = discover(root)
    assert len(objects) == 7
    assert any("missing_part10_preamble" in o["issues"] for o in objects)


def test_metadata_only_does_not_call_pixel_decoder(sample, tmp_path, monkeypatch):
    import pydicom.pixels

    def forbidden(*args, **kwargs):
        raise AssertionError("Metadata inspection attempted pixel decoding")

    monkeypatch.setattr(pydicom.pixels, "pixel_array", forbidden)
    assert inspect_dataset(sample[0], tmp_path / "out")["complete_groups"] == 1


def test_disjoint_coverage_is_mismatched(sample):
    root, paths, datasets = sample
    for ds, path in zip(datasets["CT"], paths["CT"], strict=True):
        ds.ImagePositionPatient = [10000, 0, ds.ImagePositionPatient[2]]
        save(ds, path)
    assert "geometry_mismatch" in run_pair(root)[2][0]["issues"]


def test_same_study_uid_multiple_patients_is_quarantined(sample):
    root, paths, datasets = sample
    datasets["CT"][0].PatientID = "OTHER_PRIVATE"
    save(datasets["CT"][0], paths["CT"][0])
    objects, _, _ = discover(root)
    assert any("study_uid_multiple_patients" in o["issues"] for o in objects)


def test_cli_metadata_options_conflict():
    result = subprocess.run(
        [sys.executable, "-m", "petct.data.inspect", "--metadata-only", "--qa-studies", "1"],
        capture_output=True,
    )
    assert result.returncode == 2


def test_reference_declared_series_must_contain_sop(sample):
    root, paths, datasets = sample
    seg = datasets["SEG"][0]
    seg.ReferencedSeriesSequence[0].SeriesInstanceUID = datasets["CT"][0].SeriesInstanceUID
    save(seg, paths["SEG"][0])
    pair = run_pair(root)[2][0]
    assert "referenced_sop_not_in_declared_series" in pair["references"][0]["issues"]


def test_sparse_seg_coverage_uses_actual_extents(sample):
    import copy

    _, series, _ = run_pair(sample[0])
    seg = copy.deepcopy(next(s for s in series if s["modality"] == "SEG"))
    frame = seg["objects"][0]["frames"][0]
    seg["objects"][0]["frames"] = []
    for z in (0, 3, 6, 30):
        copied = copy.deepcopy(frame)
        copied["origin"] = [0, 0, z]
        seg["objects"][0]["frames"].append(copied)
    assert geometry(seg)["slice_span_mm"] == 30


def test_missing_seg_annotation_is_not_negative(sample, tmp_path):
    import csv

    for path in sample[1]["SEG"]:
        path.unlink()
    inspect_dataset(sample[0], tmp_path / "out", synthetic=True)
    with (tmp_path / "out/reports/annotation_audit.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert row["negative_representation"] == "missing_SEG_does_not_establish_negative_study"


@pytest.mark.parametrize("same_study", [True, False])
def test_detached_study_reference_is_not_an_image(sample, same_study):
    from pydicom.dataset import Dataset

    root, paths, datasets = sample
    seg = datasets["SEG"][0]
    reference = Dataset()
    reference.ReferencedSOPClassUID = "1.2.840.10008.3.1.2.3.1"
    reference.ReferencedSOPInstanceUID = (
        seg.StudyInstanceUID if same_study else uid("different_study")
    )
    seg.ReferencedStudySequence = [reference]
    save(seg, paths["SEG"][0])
    pair = run_pair(root)[2][0]
    issues = pair["references"][0]["issues"]
    assert "missing_or_duplicate_referenced_sop" not in issues
    assert ("cross_study_reference" in issues) is not same_study
    if same_study:
        assert pair["status"] == "complete"
