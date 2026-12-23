from dataclasses import replace
from typing import Any

import pymupdf

from models import FieldCandidate


def _overlap_ratio(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    inter = a & b
    if inter.is_empty or not inter.is_valid:
        return 0.0
    min_area = min(a.width * a.height, b.width * b.height)
    if min_area <= 0.0:
        return 0.0
    return (inter.width * inter.height) / min_area


def resolve_page_fields(
    candidates: list[FieldCandidate],
    existing_rects: list[pymupdf.Rect],
    bounds: pymupdf.Rect,
    cfg: dict[str, Any],
) -> list[FieldCandidate]:
    res_cfg = cfg["resolver"]
    overlap_thr = float(res_cfg["overlap_min_area_ratio"])
    min_w = float(res_cfg["min_field_width"])
    min_h = float(res_cfg["min_field_height"])

    ordered = sorted(
        candidates,
        key=lambda c: (
            c.priority,
            -c.confidence,
            round(c.rect.y0, 1),
            round(c.rect.x0, 1),
        ),
    )

    accepted_rects: list[pymupdf.Rect] = [r & bounds for r in existing_rects if not (r & bounds).is_empty]
    accepted: list[FieldCandidate] = []
    used_names: set[str] = set()

    for cand in ordered:
        rect = (cand.rect & bounds).normalize()
        if rect.is_empty or not rect.is_valid:
            continue
        if rect.width < min_w or rect.height < min_h:
            continue
        if any(_overlap_ratio(rect, kept) >= overlap_thr for kept in accepted_rects):
            continue

        base_name = cand.name.replace(".", "_") or "fld"
        unique_name = base_name
        suffix = 2
        while unique_name in used_names:
            unique_name = f"{base_name}_{suffix}"
            suffix += 1
        used_names.add(unique_name)

        accepted_rects.append(rect)
        accepted.append(replace(cand, name=unique_name, rect=rect))

    accepted.sort(key=lambda item: (round(item.rect.y0, 1), round(item.rect.x0, 1)))
    return accepted
