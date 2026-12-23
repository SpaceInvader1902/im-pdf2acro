import re
from typing import Any

import pymupdf

from detectors.semantics import (
    color_luminance,
    extract_closed_rect_from_lines,
    get_priority_rank,
    region_has_content,
    sanitize_field_name,
)
from models import FieldCandidate, PageTextIndex


def detect_checkboxes(
    page: pymupdf.Page,
    text_index: PageTextIndex,
    drawings: list[dict[str, Any]],
    bounds: pymupdf.Rect,
    cfg: dict[str, Any],
) -> list[FieldCandidate]:
    det = cfg["detection"]
    style = cfg["field_style"]
    max_name_len = int(cfg["labels"]["max_field_name_length"])

    if not bool(det["detect_checkboxes"]):
        return []

    target_chars = {str(ch) for ch in det["checkbox_chars"]}
    text_patterns = [re.compile(str(p)) for p in det["checkbox_text_patterns"]]
    min_size = float(det["checkbox_min_size"])
    max_size = float(det["checkbox_max_size"])
    max_aspect = float(det["checkbox_max_aspect_ratio"])
    padding = float(det["checkbox_padding"])
    max_rgb = float(det["box_stroke_max_rgb"])
    max_stroke_w = float(det["box_max_stroke_width"])
    y_tol = float(det["draw_line_y_tolerance"])
    max_char_gap = float(det["underline_max_char_gap"])
    placeholder_regex = re.compile(str(det["text_placeholder_chars_regex"]))
    prefix = str(style["checkbox_field_prefix"])

    candidates: list[FieldCandidate] = []
    page_num = page.number + 1
    counter = 0
    priority = get_priority_rank(cfg, "checkbox")

    raw = text_index.rawdict
    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            chars: list[dict[str, Any]] = []
            for span in line.get("spans", []):
                for ch in span.get("chars", []):
                    chars.append(ch)
                    if ch.get("c") in target_chars:
                        bx0, by0, bx1, by1 = ch["bbox"]
                        w = float(bx1) - float(bx0)
                        h = float(by1) - float(by0)
                        if min_size <= w <= max_size and min_size <= h <= max_size:
                            rect = pymupdf.Rect(
                                bx0 - padding, by0 - padding, bx1 + padding, by1 + padding
                            ) & bounds
                            if not rect.is_empty and rect.is_valid:
                                counter += 1
                                candidates.append(
                                    FieldCandidate(
                                        page_index=page.number,
                                        kind="checkbox",
                                        source="checkbox_char",
                                        semantic_type="checkbox",
                                        name=sanitize_field_name(
                                            prefix, page_num, "", counter, max_name_len
                                        ),
                                        label="",
                                        rect=rect,
                                        multiline=False,
                                        priority=priority,
                                        confidence=0.95,
                                    )
                                )

            if text_patterns and chars:
                chars.sort(key=lambda ch: float(ch["bbox"][0]))
                buf: list[str] = []
                refs: list[dict[str, Any] | None] = []
                prev_x1: float | None = None
                for ch in chars:
                    bx0 = float(ch["bbox"][0])
                    bx1 = float(ch["bbox"][2])
                    if prev_x1 is not None and (bx0 - prev_x1) > max_char_gap:
                        buf.append(" ")
                        refs.append(None)
                    buf.append(str(ch.get("c", "")))
                    refs.append(ch)
                    prev_x1 = bx1
                line_text = "".join(buf)
                for pattern in text_patterns:
                    for match in pattern.finditer(line_text):
                        segment = [c for c in refs[match.start() : match.end()] if c is not None]
                        if not segment:
                            continue
                        x0 = min(float(c["bbox"][0]) for c in segment)
                        y0 = min(float(c["bbox"][1]) for c in segment)
                        x1 = max(float(c["bbox"][2]) for c in segment)
                        y1 = max(float(c["bbox"][3]) for c in segment)
                        w = x1 - x0
                        h = y1 - y0
                        if min_size <= w <= max_size * 1.5 and min_size <= h <= max_size:
                            rect = pymupdf.Rect(x0, y0, x1, y1) & bounds
                            if not rect.is_empty and rect.is_valid:
                                counter += 1
                                candidates.append(
                                    FieldCandidate(
                                        page_index=page.number,
                                        kind="checkbox",
                                        source="checkbox_text",
                                        semantic_type="checkbox",
                                        name=sanitize_field_name(
                                            prefix, page_num, "", counter, max_name_len
                                        ),
                                        label="",
                                        rect=rect,
                                        multiline=False,
                                        priority=priority,
                                        confidence=0.85,
                                    )
                                )

    for drawing in drawings:
        stroke_lum = color_luminance(drawing.get("color"))
        fill_lum = color_luminance(drawing.get("fill"))
        width = float(drawing.get("width") or 0.0)
        stroke_op = drawing.get("stroke_opacity")
        stroke_visible = stroke_op is None or float(stroke_op) > 0.0
        if not stroke_visible or stroke_lum is None or stroke_lum > max_rgb:
            continue
        if width <= 0.0 or width > max_stroke_w:
            continue
        if fill_lum is not None and fill_lum <= max_rgb:
            continue

        items = drawing.get("items", [])
        drawn_rects: list[pymupdf.Rect] = []
        closed_rect = extract_closed_rect_from_lines(items, y_tol)
        if closed_rect is not None:
            drawn_rects.append(closed_rect)
        else:
            for item in items:
                cmd = item[0]
                if cmd == "re":
                    drawn_rects.append(pymupdf.Rect(item[1]).normalize())
                elif cmd == "qu":
                    drawn_rects.append(pymupdf.Quad(item[1]).rect.normalize())

        for raw_rect in drawn_rects:
            rect = raw_rect & bounds
            if rect.is_empty or not rect.is_valid:
                continue
            w, h = rect.width, rect.height
            if not (min_size <= w <= max_size and min_size <= h <= max_size):
                continue
            aspect = max(w, h) / max(min(w, h), 1e-6)
            if aspect > max_aspect:
                continue
            if region_has_content(text_index, rect, 0.5, 0.5, placeholder_regex):
                continue
            padded = pymupdf.Rect(
                rect.x0 - padding, rect.y0 - padding, rect.x1 + padding, rect.y1 + padding
            ) & bounds
            if padded.is_empty or not padded.is_valid:
                continue
            counter += 1
            candidates.append(
                FieldCandidate(
                    page_index=page.number,
                    kind="checkbox",
                    source="checkbox_vector",
                    semantic_type="checkbox",
                    name=sanitize_field_name(prefix, page_num, "", counter, max_name_len),
                    label="",
                    rect=padded,
                    multiline=False,
                    priority=priority,
                    confidence=0.92,
                )
            )

    return candidates
