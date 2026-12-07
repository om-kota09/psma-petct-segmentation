"""Physical-space grid audit. No resampling or anatomical-registration claim."""

import numpy as np

POSITION_TOLERANCE_MM = 0.1
DIRECTION_TOLERANCE = 1e-4
SPACING_TOLERANCE_MM = 0.01


def geometry(series: dict) -> dict:
    frames = [(o, f) for o in series["objects"] for f in o["frames"]]
    issues = []
    result = {
        "valid": False,
        "issues": issues,
        "frame_count": len(frames),
        "slice_spacing": None,
        "origin": None,
        "orientation": None,
        "spacing": None,
        "dimensions": None,
        "coverage_min": None,
        "coverage_max": None,
        "slice_positions": [],
        "slice_span_mm": None,
        "frame_of_reference": None,
    }
    if not frames:
        issues.append("no_frames")
        return result
    obj, frame = frames[0]
    if any(f[k] is None for _, f in frames for k in ("origin", "orientation", "spacing")):
        issues.append("missing_geometry")
        return result
    orientation = np.asarray(frame["orientation"])
    x, y = orientation[:3], orientation[3:]
    if not (
        np.isclose(np.linalg.norm(x), 1, atol=DIRECTION_TOLERANCE)
        and np.isclose(np.linalg.norm(y), 1, atol=DIRECTION_TOLERANCE)
        and abs(x @ y) < DIRECTION_TOLERANCE
    ):
        issues.append("invalid_direction_cosines")
    if any(
        not o["rows"]
        or not o["columns"]
        or min(o["rows"], o["columns"]) <= 0
        or min(f["spacing"]) <= 0
        for o, f in frames
    ):
        issues.append("invalid_dimensions_or_spacing")
        return result
    if any(
        not np.allclose(f["orientation"], orientation, atol=DIRECTION_TOLERANCE, rtol=0)
        or not np.allclose(f["spacing"], frame["spacing"], atol=SPACING_TOLERANCE_MM, rtol=0)
        or (o["rows"], o["columns"]) != (obj["rows"], obj["columns"])
        for o, f in frames
    ):
        issues.append("inconsistent_intraseries_geometry")
    fors = {o["frame_of_reference"] for o, _ in frames}
    if len(fors) != 1 or not next(iter(fors)):
        issues.append("inconsistent_or_missing_frame_of_reference")
    origins = np.array([f["origin"] for _, f in frames])
    normal = np.cross(x, y)
    positions = origins @ normal
    unique = np.unique(np.round(positions, 5))
    diffs = np.diff(unique)
    if len(diffs):
        spacing = float(np.median(diffs))
        result["slice_spacing"] = spacing
        if series["modality"] != "SEG" and not np.allclose(
            diffs, spacing, atol=POSITION_TOLERANCE_MM, rtol=0
        ):
            issues.append("irregular_spacing_or_possible_missing_slices")
        declared = [f["spacing_between"] for _, f in frames if f["spacing_between"]]
        if (
            declared
            and series["modality"] != "SEG"
            and any(
                not np.allclose(diffs, abs(s), atol=POSITION_TOLERANCE_MM, rtol=0) for s in declared
            )
        ):
            issues.append("declared_spacing_disagrees_with_positions")
    if series["modality"] != "SEG":
        if len(unique) != len(positions):
            issues.append("duplicate_slice_positions_or_dynamic_series")
        offset = origins - origins[0]
        if (
            np.max(np.abs(offset @ x)) > POSITION_TOLERANCE_MM
            or np.max(np.abs(offset @ y)) > POSITION_TOLERANCE_MM
        ):
            issues.append("inplane_origin_drift")
        numbered = [
            (o["instance_number"], float(p)) for (o, _), p in zip(frames, positions, strict=True)
        ]
        if all(n is not None for n, _ in numbered) and len({n for n, _ in numbered}) == len(
            numbered
        ):
            ordered = np.array([p for _, p in sorted(numbered)])
            steps = np.diff(ordered)
            if len(steps) and not (np.all(steps > 0) or np.all(steps < 0)):
                issues.append("nonmonotonic_instance_number_order")
    # Coverage is voxel-center bounds, not a claim about common field of view.
    corners = np.concatenate(
        [
            origins,
            origins + x * (obj["columns"] - 1) * frame["spacing"][1],
            origins + y * (obj["rows"] - 1) * frame["spacing"][0],
            origins
            + x * (obj["columns"] - 1) * frame["spacing"][1]
            + y * (obj["rows"] - 1) * frame["spacing"][0],
        ]
    )
    result.update(
        valid=not issues,
        origin=origins[np.argmin(positions)].tolist(),
        orientation=orientation.tolist(),
        spacing=frame["spacing"],
        dimensions=[int(obj["columns"]), int(obj["rows"]), len(unique)],
        slice_positions=unique.tolist(),
        slice_span_mm=float(unique[-1] - unique[0]),
        coverage_min=corners.min(axis=0).tolist(),
        coverage_max=corners.max(axis=0).tolist(),
        frame_of_reference=obj["frame_of_reference"],
    )
    return result


def compare(a: dict, b: dict) -> dict:
    if not a["valid"] or not b["valid"]:
        return {"status": "ambiguous", "reason": "invalid_or_incomplete_geometry"}
    if a["frame_of_reference"] != b["frame_of_reference"]:
        return {"status": "mismatched", "reason": "different_frame_of_reference"}
    if np.any(
        np.minimum(a["coverage_max"], b["coverage_max"])
        < np.maximum(a["coverage_min"], b["coverage_min"]) - POSITION_TOLERANCE_MM
    ):
        return {"status": "mismatched", "reason": "disjoint_patient_axis_coverage"}
    if not np.allclose(a["orientation"], b["orientation"], atol=DIRECTION_TOLERANCE, rtol=0):
        return {"status": "requires_resampling", "reason": "different_orientation_same_frame"}
    # Check overlap in the common orientation basis, not just patient-axis AABBs.
    x, y = np.array(a["orientation"][:3]), np.array(a["orientation"][3:])
    basis = np.array([x, y, np.cross(x, y)])

    def bounds(g):
        low = basis @ np.array(g["origin"])
        span = np.array(
            [
                (g["dimensions"][0] - 1) * g["spacing"][1],
                (g["dimensions"][1] - 1) * g["spacing"][0],
                g["slice_span_mm"],
            ]
        )
        return low, low + span

    lo_a, hi_a = bounds(a)
    lo_b, hi_b = bounds(b)
    if np.any(np.minimum(hi_a, hi_b) < np.maximum(lo_a, lo_b) - POSITION_TOLERANCE_MM):
        return {"status": "mismatched", "reason": "disjoint_coverage"}
    same = (
        a["dimensions"] == b["dimensions"]
        and np.allclose(
            a["slice_positions"], b["slice_positions"], atol=POSITION_TOLERANCE_MM, rtol=0
        )
        and np.allclose(a["origin"], b["origin"], atol=POSITION_TOLERANCE_MM, rtol=0)
        and np.allclose(a["spacing"], b["spacing"], atol=SPACING_TOLERANCE_MM, rtol=0)
        and abs((a["slice_spacing"] or 0) - (b["slice_spacing"] or 0)) < SPACING_TOLERANCE_MM
    )
    if same:
        return {"status": "same_grid", "reason": "metadata_compatible_visual_review_required"}
    return {
        "status": "compatible_frame_different_grid",
        "reason": "resampling_needed_for_overlay_visual_review_required",
    }


def same_plane(obj_a, frame_a, obj_b, frame_b):
    if (
        obj_a["frame_of_reference"] != obj_b["frame_of_reference"]
        or not obj_a["frame_of_reference"]
    ):
        return False
    if (obj_a["rows"], obj_a["columns"]) != (obj_b["rows"], obj_b["columns"]):
        return False
    return all(
        frame_a[k] is not None
        and frame_b[k] is not None
        and np.allclose(frame_a[k], frame_b[k], atol=tolerance, rtol=0)
        for k, tolerance in (
            ("origin", POSITION_TOLERANCE_MM),
            ("orientation", DIRECTION_TOLERANCE),
            ("spacing", SPACING_TOLERANCE_MM),
        )
    )
