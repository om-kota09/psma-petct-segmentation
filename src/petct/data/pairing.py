"""Evidence-based study pairing, preserving ambiguity and broken references."""

from collections import defaultdict

from petct.data.geometry import compare, geometry, same_plane


def audit_references(seg: dict, all_objects: list[dict]) -> dict:
    by_sop = defaultdict(list)
    by_series = defaultdict(list)
    for obj in all_objects:
        by_sop[obj["SOPInstanceUID"]].append(obj)
        by_series[obj["SeriesInstanceUID"]].append(obj)
    issues, source_series = [], set()
    mapped_frames = 0
    for obj in seg["objects"]:
        for declared in obj["series_references"]:
            for sop in declared["sops"]:
                if any(target["SeriesInstanceUID"] != declared["series"] for target in by_sop[sop]):
                    issues.append("referenced_sop_not_in_declared_series")
        if any(uid != obj["StudyInstanceUID"] for uid in obj["refs"]["studies"]):
            issues.append("cross_study_reference")
        for uid in obj["refs"]["series"]:
            targets = by_series[uid]
            if not targets:
                issues.append("referenced_series_not_local")
            source_series.add(uid)
            if any(
                t["StudyInstanceUID"] != obj["StudyInstanceUID"]
                or t["PatientID"] != obj["PatientID"]
                for t in targets
            ):
                issues.append("cross_patient_or_study_reference")
        for uid in obj["refs"]["sops"]:
            targets = by_sop[uid]
            if len(targets) != 1:
                issues.append("missing_or_duplicate_referenced_sop")
            else:
                source_series.add(targets[0]["SeriesInstanceUID"])
                if (targets[0]["PatientID"], targets[0]["StudyInstanceUID"]) != (
                    obj["PatientID"],
                    obj["StudyInstanceUID"],
                ):
                    issues.append("cross_patient_or_study_reference")
        for frame in obj["frames"]:
            valid = bool(frame["sources"])
            if not valid:
                issues.append("frame_source_reference_missing")
            for reference in frame["sources"]:
                targets = by_sop[reference["sop"]]
                if len(targets) != 1:
                    issues.append("missing_or_duplicate_frame_source")
                    valid = False
                    continue
                target = targets[0]
                frame_numbers = reference["frames"] or ([1] if target["num_frames"] == 1 else [])
                if not frame_numbers:
                    issues.append("ambiguous_source_frame_number")
                    valid = False
                for n in frame_numbers:
                    if n < 1 or n > len(target["frames"]):
                        issues.append("invalid_source_frame_number")
                        valid = False
                    elif not same_plane(obj, frame, target, target["frames"][n - 1]):
                        issues.append("source_frame_geometry_differs")
                        valid = False
            mapped_frames += int(valid)
    return {
        "issues": sorted(set(issues)),
        "source_series": sorted(source_series),
        "frames_verified_on_source_grid": mapped_frames,
    }


def pair_studies(series: list[dict], all_objects: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for item in series:
        item["geometry"] = geometry(item)
        groups[item["key"][:2]].append(item)
    results = []
    for key, items in sorted(groups.items()):
        issues = []
        selected = {}
        segs = [s for s in items if s["modality"] == "SEG"]
        references = [audit_references(s, all_objects) for s in segs]
        referenced = {uid for ref in references for uid in ref["source_series"]}
        evidence = []
        for modality, label in (("PT", "pet"), ("CT", "ct")):
            candidates = [s for s in items if s["modality"] == modality]
            direct = [s for s in candidates if s["key"][2] in referenced]
            if direct:
                candidates = direct
                evidence.append(label + ":direct_SEG_reference")
            else:
                evidence.append(label + ":same_study")
            if len(candidates) > 1 and len(segs) == 1:
                seg_for = segs[0]["geometry"]["frame_of_reference"]
                compatible = [
                    s
                    for s in candidates
                    if seg_for
                    and s["geometry"]["frame_of_reference"] == seg_for
                    and compare(s["geometry"], segs[0]["geometry"])["status"]
                    not in {"mismatched", "ambiguous"}
                ]
                if len(compatible) == 1:
                    candidates = compatible
                    evidence.append(label + ":unique_frame_and_geometry_candidate")
            if len(candidates) == 1:
                selected[label] = candidates[0]
            else:
                issues.append(("missing_" if not candidates else "ambiguous_") + label)
        if len(segs) == 1:
            selected["seg"] = segs[0]
        else:
            issues.append("missing_seg" if not segs else "ambiguous_seg")
        if any(ref["issues"] for ref in references):
            issues.append("reference_mismatch")
        if any(s["issues"] for s in items):
            issues.append("metadata_quality_issue")
        comparisons = []
        for a, b in (("pet", "ct"), ("pet", "seg"), ("ct", "seg")):
            if a in selected and b in selected:
                comparisons.append(
                    {
                        "pair": a + "_" + b,
                        **compare(selected[a]["geometry"], selected[b]["geometry"]),
                    }
                )
        if any(c["status"] == "mismatched" for c in comparisons):
            issues.append("geometry_mismatch")
        if any(c["status"] == "ambiguous" for c in comparisons):
            issues.append("geometry_ambiguous")
        results.append(
            {
                "key": key,
                "selected": selected,
                "series": items,
                "issues": sorted(set(issues)),
                "status": "complete" if not issues else issues[0],
                "evidence": evidence,
                "comparisons": comparisons,
                "references": references,
            }
        )
    return results
