"""petct-predict: run the PET+CT U-Net on one study that has no reference segmentation.

Preprocessing and inference follow the evaluation path in scripts/run_cohort.py
exactly: body-weight SUV from the PET header, the 4 mm grid, the body crop, the
float16 SUV / int16 CT casts used on disk, the same network inputs, a gaussian
sliding window with overlap 0.25, and the probability resampled linearly back
onto the native PET grid. The threshold comes from the model's validation
tuning file, and components are filtered by SUVmax as chosen on validation.

Outputs carry no patient name, ID, birth date, study date or UIDs.
Research use only. Not for clinical use.
"""

import argparse
import csv
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk
from scipy import ndimage

from petct.cohort import grid_record, unlabelled_model_grid
from petct.data.discovery import discover, group_series
from petct.data.geometry import compare, geometry
from petct.evaluation.fp_regions import BONE_HU, lung_slices, native_ct, region_of
from petct.evaluation.radiomics import uptake_features
from petct.imaging.preprocess import load_volume, target_grid
from petct.imaging.suv import suv_factor
from petct.models.checkpoint import load_checkpoint, release_digest, verify

DISCLAIMER = "Research use only. Not for clinical use."
SPACING = (4.0, 4.0, 4.0)
OVERLAP = 0.25  # predict_volume's default, as used by cohort_eval.native_probability
DEFAULT_MODEL_DIR = Path("outputs/cohort/runs/unet_petct")
# Validation-chosen filter (results/cohort_2026_12/summary.json, petct_postprocessing.chosen).
DEFAULT_MIN_SUVMAX = 3.0
DEFAULT_MIN_VOLUME_ML = 0.0
MODEL_LAYOUTS = {
    "release": (
        "unet_petct_epoch40.pt",
        "unet_petct_config.json",
        "unet_petct_validation_tuning.json",
    ),
    "run": ("best.pt", "config.json", "validation_tuning.json"),
}
CSV_COLUMNS = (
    "label",
    "volume_ml",
    "suv_max",
    "suv_mean",
    "suv_peak",
    "total_lesion_uptake",
    "centroid_x_mm",
    "centroid_y_mm",
    "centroid_z_mm",
    "region",
    "bone",
)


class InputError(ValueError):
    """A problem with the inputs that the user can fix; shown without a traceback."""


# ---------------------------------------------------------------- inputs


def series_summary(series):
    """Modality, slice count and the series description as stored; no names, IDs or UIDs.

    The description is free text written by the scanner site and is shown only on
    the console, never written to the outputs.
    """
    return {
        "modality": series["modality"],
        "description": series["objects"][0].get("description", "") or "(no description)",
        "slices": sum(len(o["frames"]) for o in series["objects"]),
    }


def _pick(label, flag, candidates, index):
    def listing():
        return "\n".join(
            "  [{}] {modality}  {slices} slices  {description}".format(i, **series_summary(s))
            for i, s in enumerate(candidates)
        )

    if not candidates:
        raise InputError(f"No {label} series found in the DICOM folder.")
    if index is not None:
        if not 0 <= index < len(candidates):
            raise InputError(f"{flag} {index} is out of range. {label} candidates:\n{listing()}")
        return candidates[index]
    if len(candidates) > 1:
        raise InputError(
            f"The folder holds {len(candidates)} {label} series; choose one with {flag} N:\n"
            + listing()
        )
    return candidates[0]


def select_series(folder, pet_index=None, ct_index=None):
    """The PT and CT series to use from a DICOM folder. SEG series are ignored."""
    objects, _, _ = discover(Path(folder))
    series = group_series(objects)
    pet = _pick("PT", "--pet-series", [s for s in series if s["modality"] == "PT"], pet_index)
    ct = _pick("CT", "--ct-series", [s for s in series if s["modality"] == "CT"], ct_index)
    if pet["key"][:2] != ct["key"][:2]:
        raise InputError("The chosen PT and CT series belong to different studies.")
    for item in (pet, ct):
        item["geometry"] = geometry(item)
    status = compare(pet["geometry"], ct["geometry"])
    if status["status"] == "mismatched":
        raise InputError(f"PT and CT do not share a usable geometry: {status['reason']}.")
    return pet, ct


def dicom_suv(pet_series):
    """(factor, details) from the PET header, or InputError with suv_factor's reason."""
    header = pydicom.dcmread(pet_series["objects"][0]["path"], stop_before_pixels=True)
    factor, status, details = suv_factor(header)
    if factor is None:
        raise InputError(
            f"Cannot convert this PET to SUV from its header ({status}). Convert it to "
            "body-weight SUV yourself and pass --pet-suv FILE --ct FILE instead."
        )
    return factor, details


def load_dicom(folder, pet_index=None, ct_index=None, read_ct=True):
    """Native SUV and CT images, exactly as prepare_study builds them."""
    pet_series, ct_series = select_series(folder, pet_index, ct_index)
    factor, details = dicom_suv(pet_series)
    pet, _ = load_volume(pet_series)
    suv = sitk.Cast(pet, sitk.sitkFloat32) * float(factor)
    ct = load_volume(ct_series)[0] if read_ct else None
    info = {
        "input": "dicom",
        "pet": series_summary(pet_series),
        "ct": series_summary(ct_series),
        "suv": {"status": "ok", "tracer": details.get("tracer")},
    }
    return suv, ct, info


def load_nifti(pet_path, ct_path, read_ct=True):
    """PET already in body-weight SUV and CT in HU, from NIfTI/MHA files."""
    images = []
    for path in (pet_path, ct_path) if read_ct else (pet_path,):
        if not Path(path).is_file():
            raise InputError(f"File not found: {path}")
        try:
            image = sitk.ReadImage(str(path))
        except RuntimeError as error:
            reason = str(error).strip().splitlines()[-1]
            raise InputError(f"{Path(path).name}: cannot read image ({reason})") from error
        if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
            raise InputError(f"{Path(path).name}: expected a 3D scalar image")
        images.append(sitk.Cast(image, sitk.sitkFloat32))
    info = {"input": "nifti", "suv": {"status": "provided as SUV"}}
    return images[0], images[1] if read_ct else None, info


# ---------------------------------------------------------------- model


def model_files(model_dir):
    """(layout, checkpoint, config, tuning) paths found in ``model_dir``."""
    model_dir = Path(model_dir)
    for layout, names in MODEL_LAYOUTS.items():
        paths = [model_dir / n for n in names]
        if all(p.is_file() for p in paths):
            return (layout, *paths)
    expected = " or ".join(", ".join(names) for names in MODEL_LAYOUTS.values())
    raise InputError(f"{model_dir} does not hold a model. Expected {expected}.")


def read_json(path):
    """Read a JSON file, checking its digest first if it carries a release name."""
    expected = release_digest(path)
    if expected:
        verify(path, expected)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_model(model_dir):
    """Model, StreamingConfig, tuning dict and provenance for a model folder."""
    from petct.models.unet import LesionUNet
    from petct.training.streaming import StreamingConfig

    _, checkpoint, config_path, tuning_path = model_files(model_dir)
    config = StreamingConfig.model_validate(read_json(config_path))
    tuning = read_json(tuning_path)
    released = release_digest(checkpoint) is not None
    state, digest = load_checkpoint(checkpoint)
    model = LesionUNet(config.model)
    model.load_state_dict(state["model"])
    model.eval()
    provenance = {
        "checkpoint": checkpoint.name,
        "sha256": digest,
        "release_verified": released,
        "epoch": state.get("epoch"),
        "modality": config.model.modality,
        "patch_size": list(config.model.patch_size),
        "overlap": OVERLAP,
    }
    return model, config, tuning, provenance


# ---------------------------------------------------------------- prediction


class PreparedStudy:
    """In-memory equivalent of a prepared case folder (the parts inference needs)."""

    def __init__(self, arrays, meta):
        self.arrays = arrays
        self.meta = meta


def prepare(suv, ct):
    """4 mm grid, body crop and on-disk casts, as prepare_study does."""
    images, stored, box = unlabelled_model_grid(suv, ct, SPACING)
    arrays = {k: stored[k] for k in ("suv", "ct", "image_valid")}
    return PreparedStudy(arrays, {"grid": grid_record(images["image_valid"]), "crop_zyx": box})


def to_native(cropped, meta, reference):
    """Cropped model-grid array placed in its grid and resampled linearly onto ``reference``."""
    grid = meta["grid"]
    full = np.zeros(tuple(reversed(grid["size_xyz"])), np.float32)
    full[tuple(slice(a, b) for a, b in meta["crop_zyx"])] = cropped
    image = sitk.GetImageFromArray(full)
    image.SetSpacing(grid["spacing_xyz"])
    image.SetOrigin(grid["origin_xyz"])
    image.SetDirection(grid["direction"])
    mapped = sitk.Resample(
        image, reference, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear, 0.0
    )
    return sitk.GetArrayFromImage(mapped)


def native_probability(model, prepared, modality, patch, reference):
    """Same computation as cohort_eval.native_probability, on an in-memory study."""
    from petct.training import streaming

    probability = streaming.predict_volume(model, prepared, modality, patch)
    return to_native(probability, prepared.meta, reference)


def label_components(probability, suv, spacing_zyx, threshold, min_volume_ml, min_suvmax):
    """Threshold, filter and label 26-connected components, largest first (uint32)."""
    from petct.evaluation.cohort_eval import filter_components

    prediction = (probability >= threshold).astype(np.uint8)
    kept = filter_components(prediction, suv, spacing_zyx, min_volume_ml, min_suvmax)
    labels = sitk.ConnectedComponent(sitk.GetImageFromArray(kept.astype(np.uint8)), True)
    labels = sitk.RelabelComponent(labels, sortByObjectSize=True)
    return sitk.GetArrayFromImage(labels).astype(np.uint32)


def lesion_rows(labels, suv, ct, reference):
    """One row per label: size, uptake, centroid (LPS mm), body band and bone tag."""
    count = int(labels.max(initial=0))
    if count == 0:
        return []
    spacing = tuple(reversed(reference.GetSpacing()))
    voxel_ml = float(np.prod(spacing)) / 1000.0
    index = np.arange(1, count + 1)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    ct_mean = np.asarray(ndimage.mean(ct, labels, index))
    centres = ndimage.center_of_mass(np.ones_like(labels), labels, index)
    run = lung_slices(ct, spacing)
    z_mm = lambda z: reference.TransformContinuousIndexToPhysicalPoint(  # noqa: E731
        (0.0, 0.0, float(z))
    )[2]
    apex_mm = base_mm = None
    if run is not None:
        apex_mm, base_mm = sorted((z_mm(run[0]), z_mm(run[1])), reverse=True)
    pad = [int(math.ceil(7 / s)) + 1 for s in spacing]
    rows = []
    for label, box in enumerate(ndimage.find_objects(labels), start=1):
        box = tuple(
            slice(max(b.start - p, 0), min(b.stop + p, n))
            for b, p, n in zip(box, pad, suv.shape, strict=True)
        )
        roi = labels[box] == label
        volume = float(sizes[label - 1] * voxel_ml)
        uptake = uptake_features(suv[box], roi, spacing, volume)
        centre = centres[label - 1]
        x, y, z = reference.TransformContinuousIndexToPhysicalPoint(
            [float(c) for c in reversed(centre)]
        )
        rows.append(
            {
                "label": label,
                "volume_ml": volume,
                **uptake,
                "centroid_x_mm": x,
                "centroid_y_mm": y,
                "centroid_z_mm": z,
                "region": region_of(z_mm(centre[0]), apex_mm, base_mm),
                "bone": bool(ct_mean[label - 1] >= BONE_HU),
            }
        )
    return rows


# ---------------------------------------------------------------- outputs


def package_version():
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("psma-petct-segmentation")
    except PackageNotFoundError:
        return "unknown"


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()}
            )


def build_report(rows, info, provenance, threshold, source, floors, native, model_grid):
    min_volume_ml, min_suvmax = floors
    return {
        "disclaimer": DISCLAIMER,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "package_version": package_version(),
        "input": info["input"],
        "suv_conversion": info["suv"],
        "native_grid": {
            "size_xyz": list(native.GetSize()),
            "spacing_mm": [round(s, 4) for s in native.GetSpacing()],
        },
        "model_grid_size_xyz": list(model_grid),
        "model": provenance,
        "threshold": threshold,
        "threshold_source": source,
        "filter": {
            "enabled": min_volume_ml > 0 or min_suvmax > 0,
            "min_suvmax": min_suvmax,
            "min_volume_ml": min_volume_ml,
        },
        "summary": {
            "lesion_count": len(rows),
            "total_volume_ml": float(sum(r["volume_ml"] for r in rows)),
            "total_lesion_uptake": float(sum(r["total_lesion_uptake"] for r in rows)),
            "max_suv_max": max((r["suv_max"] for r in rows), default=None),
        },
        "lesions": rows,
    }


# ---------------------------------------------------------------- command line


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="petct-predict",
        description="Segment PSMA PET/CT lesion candidates in one study. " + DISCLAIMER,
    )
    source = parser.add_argument_group("input (either --dicom, or --pet-suv with --ct)")
    source.add_argument("--dicom", type=Path, help="folder with one PT and one CT series")
    source.add_argument("--pet-suv", type=Path, help="PET in body-weight SUV (NIfTI/MHA)")
    source.add_argument("--ct", type=Path, help="CT in HU (NIfTI/MHA)")
    source.add_argument("--pet-series", type=int, help="index of the PT series to use")
    source.add_argument("--ct-series", type=int, help="index of the CT series to use")
    parser.add_argument(
        "--model-dir",
        type=Path,
        help=f"release files or a run folder (default: {Path(DEFAULT_MODEL_DIR).as_posix()})",
    )
    parser.add_argument("--out", type=Path, help="default: outputs/predict/<UTC timestamp>")
    parser.add_argument("--threshold", type=float, help="default: model_threshold from tuning")
    floor = parser.add_mutually_exclusive_group()
    floor.add_argument(
        "--min-suvmax",
        type=float,
        help="drop components whose SUVmax is below this "
        f"(default {DEFAULT_MIN_SUVMAX:g}, chosen on validation patients)",
    )
    parser.add_argument(
        "--min-volume-ml",
        type=float,
        help=f"drop components smaller than this (default {DEFAULT_MIN_VOLUME_ML:g})",
    )
    floor.add_argument(
        "--no-filter", action="store_true", help="keep every component (no SUVmax filter)"
    )
    parser.add_argument(
        "--save-probability", action="store_true", help="also write probability.nii.gz"
    )
    parser.add_argument("--threads", type=int, default=4, help="CPU threads (default 4)")
    parser.add_argument(
        "--check",
        action="store_true",
        help="find the series, check the PET header and grid, then exit without loading "
        "the model (CT pixel data is not read)",
    )
    args = parser.parse_args(argv)
    nifti = args.pet_suv is not None or args.ct is not None
    if (args.dicom is None) == (not nifti) or (nifti and (args.pet_suv is None or args.ct is None)):
        parser.error("give either --dicom DIR, or both --pet-suv FILE and --ct FILE")
    if nifti and (args.pet_series is not None or args.ct_series is not None):
        parser.error("--pet-series/--ct-series only apply to --dicom")
    if args.threshold is not None and not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    if args.no_filter and args.min_volume_ml is not None:
        parser.error("--no-filter cannot be combined with --min-volume-ml")
    if args.min_suvmax is None:
        args.min_suvmax = DEFAULT_MIN_SUVMAX
    if args.min_volume_ml is None:
        args.min_volume_ml = DEFAULT_MIN_VOLUME_ML
    return args


def output_dir(args):
    out = args.out or Path("outputs/predict") / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    resolved = out.resolve()
    if args.dicom is not None and resolved.is_relative_to(args.dicom.resolve()):
        raise InputError("--out must not be inside the input DICOM folder.")
    for path in (args.pet_suv, args.ct):
        if path is not None and path.resolve().is_relative_to(resolved):
            raise InputError("--out must not contain the input files.")
    if out.exists() and not out.is_dir():
        raise InputError(f"{out} exists and is not a folder")
    if out.exists() and any(out.iterdir()):
        raise InputError(f"{out} already exists and is not empty.")
    return out


def load_inputs(args, read_ct=True):
    if args.dicom is not None:
        if not args.dicom.is_dir():
            raise InputError(f"Not a folder: {args.dicom}")
        return load_dicom(args.dicom, args.pet_series, args.ct_series, read_ct)
    return load_nifti(args.pet_suv, args.ct, read_ct)


def check(args, out):
    """Discovery, series choice, SUV check and grid size; no model is loaded."""
    suv, _, info = load_inputs(args, read_ct=args.dicom is None)
    model_dir = args.model_dir or DEFAULT_MODEL_DIR
    try:
        layout, checkpoint, _, _ = model_files(model_dir)
        model_line = f"{model_dir} ({layout} files, {checkpoint.name}; not loaded)"
    except InputError as error:
        model_line = f"not ready: {error}"
    lines = [f"input: {info['input']}"]
    if info["input"] == "dicom":
        for name in ("pet", "ct"):
            s = info[name]
            lines.append(f"{name}: {s['modality']} {s['slices']} slices  {s['description']}")
    lines += [
        f"suv conversion: {info['suv']['status']}",
        f"native PET grid: {list(suv.GetSize())} at {[round(s, 3) for s in suv.GetSpacing()]} mm",
        f"model grid before body crop: {list(target_grid(suv, SPACING).GetSize())} at 4 mm",
        f"model: {model_line}",
        f"output: {out}",
        "check only: nothing written",
    ]
    print("\n".join(lines))


def run(args, out):
    import torch

    torch.set_num_threads(args.threads)
    model, config, tuning, provenance = load_model(args.model_dir or DEFAULT_MODEL_DIR)
    suv, ct, info = load_inputs(args)
    prepared = prepare(suv, ct)
    probability = native_probability(
        model, prepared, config.model.modality, config.model.patch_size, suv
    )
    if args.threshold is not None:
        threshold, source = args.threshold, "command line"
    else:
        if "model_threshold" not in tuning:
            raise InputError("the tuning file has no model_threshold; pass --threshold")
        threshold, source = float(tuning["model_threshold"]), "validation tuning file"
    floors = (0.0, 0.0) if args.no_filter else (args.min_volume_ml, args.min_suvmax)
    suv_array = sitk.GetArrayFromImage(suv)
    spacing_zyx = tuple(reversed(suv.GetSpacing()))
    labels = label_components(probability, suv_array, spacing_zyx, threshold, *floors)
    rows = lesion_rows(labels, suv_array, native_ct(prepared, suv), suv)
    report = build_report(
        rows,
        info,
        provenance,
        threshold,
        source,
        floors,
        suv,
        prepared.meta["grid"]["size_xyz"],
    )

    from petct.visualization.report import mip_png, render_html

    out.mkdir(parents=True, exist_ok=True)
    label_image = sitk.GetImageFromArray(
        labels.astype(np.uint16 if len(rows) < 65535 else np.uint32)
    )
    label_image.CopyInformation(suv)
    sitk.WriteImage(label_image, str(out / "lesions.nii.gz"), True)
    sitk.WriteImage(sitk.Cast(suv, sitk.sitkFloat32), str(out / "suv.nii.gz"), True)
    if args.save_probability:
        image = sitk.GetImageFromArray(probability.astype(np.float32))
        image.CopyInformation(suv)
        sitk.WriteImage(image, str(out / "probability.nii.gz"), True)
    write_csv(out / "lesions.csv", rows)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    png = mip_png(suv, label_image)
    (out / "report.html").write_text(render_html(report, rows, png), encoding="utf-8")
    summary = report["summary"]
    print(
        f"{summary['lesion_count']} components, {summary['total_volume_ml']:.1f} mL, "
        f"threshold {threshold:g}, written to {out}\n{DISCLAIMER}"
    )
    return report


def main(argv=None):
    args = parse_args(argv)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.threads)
    try:
        out = output_dir(args)
        if args.check:
            check(args, out)
            return 0
        if args.model_dir is None and not DEFAULT_MODEL_DIR.is_dir():
            raise InputError(f"No model at {DEFAULT_MODEL_DIR}; pass --model-dir.")
        run(args, out)
    except (InputError, ValueError) as error:
        raise SystemExit(f"petct-predict: {error}") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
