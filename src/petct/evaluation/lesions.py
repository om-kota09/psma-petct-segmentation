"""Explicit component-based detection metrics for complete binary reference masks."""

from collections import deque

import numpy as np
import SimpleITK as sitk


def lesion_metrics(prediction, target):
    """26-connected components; maximum one-to-one matching on any voxel overlap.

    Components are an operational lesion definition, not adjudicated clinical
    instances. Splits create extra false positives; merges leave unmatched targets.
    """
    if prediction.shape != target.shape or target.ndim != 3:
        raise ValueError("Expected matching 3D masks")
    if any(not np.isin(a, [0, 1]).all() for a in (prediction, target)):
        raise ValueError("Binary masks required")

    def components(array):
        image = sitk.ConnectedComponent(sitk.GetImageFromArray(array.astype(np.uint8)), True)
        return sitk.GetArrayFromImage(image)

    p, t = components(prediction), components(target)
    npred, ntrue = int(p.max(initial=0)), int(t.max(initial=0))
    overlap = (p > 0) & (t > 0)
    pairs = np.unique(np.column_stack((p[overlap], t[overlap])), axis=0)
    edges = {}
    for a, b in pairs:
        edges.setdefault(int(a), []).append(int(b))
    matched_p, matched_t = {}, {}
    # Breadth-first augmenting paths avoid recursive depth limits in large scans.
    for start in sorted(edges):
        queue, parents, seen_p = deque([start]), {}, {start}
        endpoint = None
        while queue and endpoint is None:
            a = queue.popleft()
            for b in edges.get(a, []):
                if b in parents:
                    continue
                parents[b] = a
                if b not in matched_t:
                    endpoint = b
                    break
                next_p = matched_t[b]
                if next_p not in seen_p:
                    seen_p.add(next_p)
                    queue.append(next_p)
        while endpoint is not None:
            a = parents[endpoint]
            previous = matched_p.get(a)
            matched_p[a], matched_t[endpoint] = endpoint, a
            endpoint = previous
    hits = len(matched_p)
    return {
        "reference_components": ntrue,
        "predicted_components": npred,
        "matched_components": hits,
        "lesion_sensitivity": hits / ntrue if ntrue else None,
        "false_positives_per_scan": npred - hits,
        "false_negative_components": ntrue - hits,
        "definition": "26_connected_maximum_one_to_one_any_voxel_overlap",
    }
