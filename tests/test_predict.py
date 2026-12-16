import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

torch = pytest.importorskip("torch")
pytest.importorskip("monai")

from petct import inference  # noqa: E402
from petct.cohort import prepare_study  # noqa: E402
from petct.evaluation.cohort_eval import native_probability  # noqa: E402
from petct.models.unet import LesionUNet, UNetConfig  # noqa: E402
from petct.training import streaming  # noqa: E402
from petct.training.streaming import StreamingConfig  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "make_report_demo", Path(__file__).parents[1] / "scripts" / "make_report_demo.py"
)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)

IDS = {
    "patient_id": "PID-SECRET-4242",
    "patient_name": "DOE^JANE",
    "birth_date": "19511231",
    "study_date": "20230615",
    "study": "secretstudy",
}
HOT = ((20.0, 0.0, 10.0), 8.0)  # centre (x, y, z) mm, SUV
COLD = ((-25.0, 0.0, -20.0), 2.0)


@pytest.fixture(autouse=True)
def few_threads():
    torch.set_num_threads(2)


def image(array, spacing, origin):
    result = sitk.GetImageFromArray(array)
    result.SetSpacing(spacing)
    result.SetOrigin(origin)
    return result


def phantom(seed=0):
    """Small torso with a hot (SUV 8) and a cold (SUV 2) sphere; CT on its own grid."""
    rng = np.random.default_rng(seed)

    def grid(size, spacing, origin):
        axes = [o + np.arange(n) * s for n, s, o in zip(size, spacing, origin, strict=True)]
        x, y, z = np.meshgrid(*axes, indexing="ij")
        return x.T, y.T, z.T  # z/y/x arrays

    def sphere(x, y, z, centre, radius=10.0):
        return (x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z - centre[2]) ** 2 <= radius**2

    pet_geometry = ((40, 40, 32), (4.0, 4.0, 4.0), (-78.0, -78.0, -62.0))
    x, y, z = grid(*pet_geometry)
    body = (x / 70) ** 2 + (y / 55) ** 2 + (z / 58) ** 2 <= 1
    suv = np.where(body, 1.0, 0.02) + rng.normal(0, 0.03, x.shape) * body
    for centre, value in (HOT, COLD):
        suv[sphere(x, y, z, centre)] = value
    mask = sphere(x, y, z, HOT[0]).astype(np.uint8)
    ct_geometry = ((54, 54, 32), (3.0, 3.0, 4.0), (-79.5, -79.5, -62.0))
    xc, yc, zc = grid(*ct_geometry)
    ct = np.where((xc / 70) ** 2 + (yc / 55) ** 2 + (zc / 58) ** 2 <= 1, 40.0, -1000.0)
    ct[(np.abs(xc) < 10) & (np.abs(yc - 35) < 10)] = 700.0  # a "spine"
    return (
        image(np.maximum(suv, 0).astype(np.float32), *pet_geometry[1:]),
        image(ct.astype(np.float32), *ct_geometry[1:]),
        image(mask, *pet_geometry[1:]),
    )


def tiny_model(folder, names=inference.MODEL_LAYOUTS["run"], epoch=3):
    folder.mkdir(parents=True, exist_ok=True)
    config = StreamingConfig(
        model=UNetConfig(channels=[4, 8], strides=[2], patch_size=[16, 16, 16], seed=1)
    )
    model = LesionUNet(config.model)
    torch.save({"model": model.state_dict(), "epoch": epoch}, folder / names[0])
    (folder / names[1]).write_text(config.model_dump_json(), encoding="utf-8")
    (folder / names[2]).write_text(json.dumps({"model_threshold": 0.4}), encoding="utf-8")
    return folder


@pytest.fixture
def study(tmp_path):
    suv, ct, mask = phantom()
    demo.write_study(tmp_path / "dicom", suv, ct, mask, ids=IDS)
    return tmp_path, suv


def test_dicom_run_matches_evaluation_path_and_stays_on_native_grid(study):
    tmp_path, suv = study
    model_dir = tiny_model(tmp_path / "model")
    out = tmp_path / "pred"
    args = ["--dicom", str(tmp_path / "dicom"), "--model-dir", str(model_dir), "--out", str(out)]
    assert inference.main([*args, "--save-probability", "--threads", "2"]) == 0
    names = ("lesions.nii.gz", "suv.nii.gz", "probability.nii.gz", "lesions.csv")
    for name in (*names, "report.json", "report.html"):
        assert (out / name).is_file()
    labels = sitk.ReadImage(str(out / "lesions.nii.gz"))
    assert labels.GetSize() == suv.GetSize()
    assert np.allclose(labels.GetSpacing(), suv.GetSpacing())
    assert np.allclose(labels.GetOrigin(), suv.GetOrigin())
    assert np.issubdtype(sitk.GetArrayFromImage(labels).dtype, np.integer)
    native_suv = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "suv.nii.gz")))
    assert np.allclose(native_suv, sitk.GetArrayFromImage(suv), atol=1e-2)  # 16-bit DICOM

    # The same study through prepare_study + cohort_eval gives the same probability.
    prepare_study(tmp_path / "dicom", tmp_path / "case", "validation")
    model, config, _, provenance = inference.load_model(model_dir)
    reference = sitk.ReadImage(str(tmp_path / "case" / "native_mask.nii.gz"))
    expected = native_probability(
        model, tmp_path / "case", config.model.modality, config.model.patch_size, reference
    )
    saved = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "probability.nii.gz")))
    assert np.array_equal(saved, expected)

    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["disclaimer"] == "Research use only. Not for clinical use."
    assert report["threshold"] == 0.4 and report["model"]["epoch"] == 3
    assert report["model"]["sha256"] == provenance["sha256"]
    assert report["filter"] == {"enabled": True, "min_suvmax": 3.0, "min_volume_ml": 0.0}
    secrets = [*(IDS[k] for k in ("patient_id", "patient_name", "birth_date", "study_date"))]
    secrets.append(demo.uid(IDS["study"]))
    for name in ("report.json", "report.html", "lesions.csv"):
        text = (out / name).read_text(encoding="utf-8")
        assert not [s for s in secrets if s in text], name
    assert "Research use only. Not for clinical use." in (out / "report.html").read_text("utf-8")


def fake_probability(model, case, modality, patch, overlap=0.25):
    """Planted prediction: everything brighter than SUV 1.5 (both spheres)."""
    a = case.arrays
    return ((np.asarray(a["suv"]) >= 1.5) & (np.asarray(a["image_valid"]) > 0)).astype(np.float32)


def test_suvmax_filter_drops_planted_cold_component(tmp_path, monkeypatch):
    monkeypatch.setattr(streaming, "predict_volume", fake_probability)
    suv, ct, _ = phantom()
    sitk.WriteImage(suv, str(tmp_path / "suv_in.nii.gz"))
    sitk.WriteImage(ct, str(tmp_path / "ct_in.nii.gz"))
    model_dir = tiny_model(tmp_path / "model")
    base = [
        "--pet-suv", str(tmp_path / "suv_in.nii.gz"),
        "--ct", str(tmp_path / "ct_in.nii.gz"),
        "--model-dir", str(model_dir),
        "--threads", "2",
    ]  # fmt: skip
    inference.main([*base, "--out", str(tmp_path / "filtered")])
    inference.main([*base, "--out", str(tmp_path / "unfiltered"), "--no-filter"])
    filtered = json.loads((tmp_path / "filtered" / "report.json").read_text(encoding="utf-8"))
    unfiltered = json.loads((tmp_path / "unfiltered" / "report.json").read_text(encoding="utf-8"))
    assert unfiltered["summary"]["lesion_count"] == 2
    assert filtered["summary"]["lesion_count"] == 1
    (kept,) = filtered["lesions"]
    assert kept["suv_max"] == pytest.approx(8.0, abs=0.01)
    assert kept["centroid_x_mm"] == pytest.approx(HOT[0][0], abs=1.0)
    assert filtered["input"] == "nifti"
    assert not (tmp_path / "filtered" / "probability.nii.gz").exists()
    labels = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "filtered" / "lesions.nii.gz")))
    assert set(np.unique(labels)) == {0, 1}
    rows = (tmp_path / "filtered" / "lesions.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("label,volume_ml,suv_max") and len(rows) == 2


def test_label_components_filter_and_order():
    probability = np.zeros((10, 10, 10), np.float32)
    probability[1:3, 1:3, 1:3] = 0.9  # small, hot
    probability[5:9, 5:9, 5:9] = 0.9  # large, cold
    suv = np.where(probability > 0, 1.0, 0.0)
    suv[1:3, 1:3, 1:3] = 6.0
    labels = inference.label_components(probability, suv, (4.0, 4.0, 4.0), 0.4, 0.0, 0.0)
    assert labels.max() == 2 and labels[6, 6, 6] == 1  # largest first
    labels = inference.label_components(probability, suv, (4.0, 4.0, 4.0), 0.4, 0.0, 3.0)
    assert labels.max() == 1 and labels[1, 1, 1] == 1 and labels[6, 6, 6] == 0


def test_check_does_not_load_weights(study, monkeypatch, capsys):
    tmp_path, _ = study

    def refuse(*args, **kwargs):
        raise AssertionError("weights loaded during --check")

    monkeypatch.setattr(inference, "load_checkpoint", refuse)
    monkeypatch.setattr(torch, "load", refuse)
    model_dir = tiny_model(tmp_path / "model")
    out = tmp_path / "never"
    args = ["--dicom", str(tmp_path / "dicom"), "--model-dir", str(model_dir), "--out", str(out)]
    assert inference.main([*args, "--check"]) == 0
    printed = capsys.readouterr().out
    assert "suv conversion: ok" in printed and "not loaded" in printed
    assert "model grid before body crop: [40, 40, 32]" in printed
    assert IDS["patient_id"] not in printed
    assert not out.exists()


def test_release_named_file_with_wrong_digest_is_refused(study):
    tmp_path, _ = study
    model_dir = tiny_model(tmp_path / "release", names=inference.MODEL_LAYOUTS["release"])
    args = ["--dicom", str(tmp_path / "dicom"), "--model-dir", str(model_dir)]
    with pytest.raises(SystemExit, match="SHA-256"):
        inference.main([*args, "--out", str(tmp_path / "pred")])
    assert not (tmp_path / "pred").exists()


def test_several_pet_series_are_listed_and_selectable(study, capsys):
    tmp_path, suv = study
    demo.write_series(tmp_path / "dicom", IDS, suv, "PT", "PT2", "PET second recon")
    args = ["--dicom", str(tmp_path / "dicom"), "--check"]
    with pytest.raises(SystemExit) as refused:
        inference.main(args)
    message = str(refused.value)
    assert "--pet-series" in message and "[0] PT" in message and "[1] PT" in message
    assert "PET second recon" in message and "32 slices" in message
    assert IDS["patient_id"] not in message and demo.uid(IDS["study"]) not in message
    assert inference.main([*args, "--pet-series", "1"]) == 0
    assert "PET second recon" in capsys.readouterr().out


def test_untrusted_suv_header_points_to_pet_suv(tmp_path):
    suv, ct, _ = phantom()
    demo.write_study(tmp_path / "dicom", suv, ct, pet_units="CNTS")
    with pytest.raises(SystemExit, match="units_not_bqml.*--pet-suv"):
        inference.main(["--dicom", str(tmp_path / "dicom"), "--check"])


def test_output_inside_input_folder_is_refused(study):
    tmp_path, _ = study
    out = tmp_path / "dicom" / "pred"
    with pytest.raises(SystemExit, match="inside the input"):
        inference.main(["--dicom", str(tmp_path / "dicom"), "--out", str(out), "--check"])
