import re
from typing import Any

import pymupdf

from detectors.semantics import (
    ActiveKeywords,
    classify_label,
    color_luminance,
    color_min_channel,
    compute_text_bbox,
    extract_closed_rect_from_lines,
    find_best_label_for_rect,
    get_priority_rank,
    region_has_content,
    sanitize_field_name,
)
from models import FieldCandidate, PageTextIndex


def _build_line_field_rect(
    x0: float,
    x1: float,
    y_top: float,
    height: float,
    y_offset: float,
    bounds: pymupdf.Rect,
    semantic_type: str,
    label_dir: str,
    label_rect: pymupdf.Rect | None,
    sig_height: float,
    sig_min_height: float,
    sig_top_clearance: float,
) -> pymupdf.Rect:
    target_h = sig_height if semantic_type == "signature" else height
    y_bottom = y_top + y_offset
    y_start = y_bottom - target_h
    if semantic_type == "signature" and label_dir == "above" and label_rect is not None:
        clamped_start = max(y_start, label_rect.y1 + sig_top_clearance)
        if (y_bottom - clamped_start) >= sig_min_height:
            y_start = clamped_start
    rect = pymupdf.Rect(x0, y_start, x1, y_bottom) & bounds
    return rect


def _detect_underlines(
    page: pymupdf.Page,
    text_index: PageTextIndex,
    bounds: pymupdf.Rect,
    cfg: dict[str, Any],
    active_kw: ActiveKeywords,
    table_bboxes: list[pymupdf.Rect],
    placeholder_regex: re.Pattern[str],
) -> list[FieldCandidate]:
    det = cfg["detection"]
    style = cfg["field_style"]
    max_name_len = int(cfg["labels"]["max_field_name_length"])

    if not bool(det["detect_underlines"]):
        return []

    patterns = [re.compile(str(p)) for p in det["underline_patterns"]]
    max_char_gap = float(det["underline_max_char_gap"])
    skip_toc = bool(det["skip_toc_dotlines"])
    toc_regex = re.compile(str(det["toc_page_number_pattern"]))
    field_height = float(det["underline_field_height"])
    y_offset = float(det["underline_y_offset"])
    min_width = float(det["underline_min_width"])
    skip_non_empty = bool(det["skip_non_empty_underlines"])
    sig_height = float(det["signature_field_height"])
    sig_min_height = float(det["signature_min_height"])
    sig_top_clearance = float(det["signature_top_clearance"])
    pad_x = float(style["cell_padding_x"])
    pad_y = float(style["cell_padding_y"])
    line_prefix = str(style["line_field_prefix"])
    sig_prefix = str(style["signature_field_prefix"])

    raw = text_index.rawdict
    candidates: list[FieldCandidate] = []
    page_num = page.number + 1
    line_counter = 0
    sig_counter = 0

    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            chars: list[dict[str, Any]] = []
            for span in line.get("spans", []):
                chars.extend(span.get("chars", []))
            if not chars:
                continue
            chars.sort(key=lambda ch: float(ch["bbox"][0]))

            buf_chars: list[str] = []
            char_refs: list[dict[str, Any] | None] = []
            prev_x1: float | None = None
            for ch in chars:
                bx0 = float(ch["bbox"][0])
                bx1 = float(ch["bbox"][2])
                if prev_x1 is not None and (bx0 - prev_x1) > max_char_gap:
                    buf_chars.append(" ")
                    char_refs.append(None)
                buf_chars.append(str(ch.get("c", "")))
                char_refs.append(ch)
                prev_x1 = bx1

            line_text = "".join(buf_chars)
            matched_spans: list[tuple[int, int]] = []

            for pattern in patterns:
                for match in pattern.finditer(line_text):
                    m_start, m_end = match.start(), match.end()
                    if any(not (m_end <= s or m_start >= e) for s, e in matched_spans):
                        continue
                    seg_text = match.group(0)
                    if skip_toc and "_" not in seg_text:
                        tail = line_text[m_end:].strip()
                        if tail and toc_regex.match(tail):
                            continue
                    segment = [c for c in char_refs[m_start:m_end] if c is not None]
                    if not segment:
                        continue
                    x0 = min(float(c["bbox"][0]) for c in segment)
                    x1 = max(float(c["bbox"][2]) for c in segment)
                    if (x1 - x0) < min_width:
                        continue

                    baseline_y = max(float(c["bbox"][3]) for c in segment)
                    anchor = pymupdf.Rect(x0, baseline_y - 1.0, x1, baseline_y) & bounds
                    if anchor.is_empty or not anchor.is_valid:
                        continue
                    center = pymupdf.Point((anchor.x0 + anchor.x1) / 2.0, (anchor.y0 + anchor.y1) / 2.0)
                    if any(tb.contains(center) for tb in table_bboxes):
                        continue

                    anchor = pymupdf.Rect(
                        x0,
                        max(bounds.y0, min(anchor.y0, baseline_y - field_height + y_offset)),
                        x1,
                        min(bounds.y1, max(anchor.y1, baseline_y)),
                    )
                    label, sem_type, label_dir, label_rect = find_best_label_for_rect(
                        text_index, anchor, bounds, cfg, active_kw
                    )
                    rect = _build_line_field_rect(
                        x0, x1, baseline_y, field_height, y_offset, bounds,
                        sem_type, label_dir, label_rect, sig_height, sig_min_height, sig_top_clearance,
                    )
                    if sem_type == "signature" and not rect.is_empty and rect.width > (pad_x * 2.0):
                        sig_check = pymupdf.Rect(
                            rect.x0 + pad_x,
                            rect.y0 + pad_y,
                            rect.x1 - pad_x,
                            rect.y1 - pad_y,
                        )
                        if not sig_check.is_empty and sig_check.is_valid:
                            blocker_bbox = text_index.text_bbox(sig_check)
                            if blocker_bbox is not None:
                                clipped_y0 = blocker_bbox.y1 + sig_top_clearance
                                if clipped_y0 > rect.y0:
                                    rect = pymupdf.Rect(rect.x0, clipped_y0, rect.x1, rect.y1)
                    if rect.is_empty or rect.width < min_width:
                        continue
                    if sem_type == "signature" and rect.height < sig_min_height:
                        continue
                    if skip_non_empty and region_has_content(text_index, rect, pad_x, pad_y, placeholder_regex):
                        continue

                    matched_spans.append((m_start, m_end))
                    if sem_type == "signature":
                        sig_counter += 1
                        candidates.append(
                            FieldCandidate(
                                page_index=page.number,
                                kind="signature",
                                source="underline",
                                semantic_type="signature",
                                name=sanitize_field_name(
                                    sig_prefix, page_num, label, sig_counter, max_name_len
                                ),
                                label=label or str(style["default_signature_tooltip"]),
                                rect=rect,
                                multiline=False,
                                priority=get_priority_rank(cfg, "signature"),
                                confidence=0.88,
                            )
                        )
                    else:
                        line_counter += 1
                        candidates.append(
                            FieldCandidate(
                                page_index=page.number,
                                kind="underline",
                                source="underline",
                                semantic_type=sem_type,
                                name=sanitize_field_name(
                                    line_prefix, page_num, label, line_counter, max_name_len
                                ),
                                label=label,
                                rect=rect,
                                multiline=False,
                                priority=get_priority_rank(cfg, "underline"),
                                confidence=0.8,
                            )
                        )

    return candidates


def _detect_drawn_lines(
    page: pymupdf.Page,
    text_index: PageTextIndex,
    drawings: list[dict[str, Any]],
    bounds: pymupdf.Rect,
    cfg: dict[str, Any],
    active_kw: ActiveKeywords,
    table_bboxes: list[pymupdf.Rect],
    placeholder_regex: re.Pattern[str],
) -> list[FieldCandidate]:
    det = cfg["detection"]
    style = cfg["field_style"]
    max_name_len = int(cfg["labels"]["max_field_name_length"])

    if not bool(det["detect_drawn_lines"]):
        return []

    max_thickness = float(det["draw_line_max_thickness"])
    y_tol = float(det["draw_line_y_tolerance"])
    merge_tol = float(det["draw_line_merge_tolerance"])
    min_width = float(det["draw_line_min_width"])
    max_width = float(det["draw_line_max_width"])
    max_rgb = float(det["draw_line_max_rgb"])
    line_height = float(det["draw_line_field_height"])
    y_offset = float(det["draw_line_y_offset"])
    skip_non_empty = bool(det["skip_non_empty_drawn_lines"])
    sig_height = float(det["signature_field_height"])
    sig_min_height = float(det["signature_min_height"])
    sig_top_clearance = float(det["signature_top_clearance"])
    pad_x = float(style["cell_padding_x"])
    pad_y = float(style["cell_padding_y"])
    dline_prefix = str(style["drawn_line_field_prefix"])
    sig_prefix = str(style["signature_field_prefix"])

    raw_segments: list[tuple[float, float, float, float]] = []
    for drawing in drawings:
        fill = drawing.get("fill")
        stroke = drawing.get("color")
        fill_lum = color_luminance(fill)
        stroke_lum = color_luminance(stroke)
        width = float(drawing.get("width") or 0.0)
        fill_op = drawing.get("fill_opacity")
        stroke_op = drawing.get("stroke_opacity")
        fill_visible = fill_op is None or float(fill_op) > 0.0
        stroke_visible = stroke_op is None or float(stroke_op) > 0.0

        for item in drawing.get("items", []):
            cmd = item[0]
            if cmd == "re" and fill_visible and fill_lum is not None and fill_lum <= max_rgb:
                r = pymupdf.Rect(item[1]).normalize()
                if r.width > 0.0 and r.height <= max_thickness:
                    raw_segments.append((r.x0, r.x1, r.y0, r.y1))
            elif (
                cmd == "l"
                and stroke_visible
                and stroke_lum is not None
                and stroke_lum <= max_rgb
                and 0.0 < width <= max_thickness
            ):
                p1, p2 = item[1], item[2]
                x1, y1 = float(p1[0]), float(p1[1])
                x2, y2 = float(p2[0]), float(p2[1])
                if abs(y1 - y2) <= max_thickness:
                    lx0, lx1 = min(x1, x2), max(x1, x2)
                    if lx1 > lx0:
                        raw_segments.append(
                            (lx0, lx1, min(y1, y2) - width / 2.0, max(y1, y2) + width / 2.0)
                        )

    if not raw_segments:
        return []

    raw_segments.sort(key=lambda seg: ((seg[2] + seg[3]) / 2.0, seg[0]))
    y_groups: list[list[tuple[float, float, float, float]]] = []
    group_centers: list[float] = []
    for seg in raw_segments:
        y_mid = (seg[2] + seg[3]) / 2.0
        if y_groups and abs(y_mid - group_centers[-1]) <= y_tol:
            y_groups[-1].append(seg)
        else:
            y_groups.append([seg])
            group_centers.append(y_mid)

    merged_lines: list[tuple[float, float, float, float]] = []
    for group in y_groups:
        group.sort(key=lambda seg: seg[0])
        cx0, cx1, cy0, cy1 = group[0]
        for sx0, sx1, sy0, sy1 in group[1:]:
            if sx0 <= cx1 + merge_tol:
                cx1 = max(cx1, sx1)
                cy0 = min(cy0, sy0)
                cy1 = max(cy1, sy1)
            else:
                merged_lines.append((cx0, cx1, cy0, cy1))
                cx0, cx1, cy0, cy1 = sx0, sx1, sy0, sy1
        merged_lines.append((cx0, cx1, cy0, cy1))

    expanded_tables = [
        pymupdf.Rect(tb.x0 - y_tol, tb.y0 - y_tol, tb.x1 + y_tol, tb.y1 + y_tol)
        for tb in table_bboxes
    ]

    candidates: list[FieldCandidate] = []
    page_num = page.number + 1
    line_counter = 0
    sig_counter = 0

    for x0, x1, y_top, y_bot in merged_lines:
        seg_width = x1 - x0
        if seg_width < min_width or seg_width > max_width:
            continue
        center = pymupdf.Point((x0 + x1) / 2.0, (y_top + y_bot) / 2.0)
        if any(tb.contains(center) for tb in expanded_tables):
            continue

        anchor = pymupdf.Rect(x0, y_top, x1, max(y_top + 0.5, y_bot)) & bounds
        if anchor.is_empty or not anchor.is_valid:
            continue

        anchor = pymupdf.Rect(
            x0,
            max(bounds.y0, min(anchor.y0, y_top - line_height + y_offset)),
            x1,
            min(bounds.y1, max(anchor.y1, y_top)),
        )
        label, sem_type, label_dir, label_rect = find_best_label_for_rect(
            text_index, anchor, bounds, cfg, active_kw
        )
        det_cfg = cfg["detection"]
        hdr_max_y = float(det_cfg["draw_line_skip_unlabeled_in_header_pt"])
        hdr_min_w_ratio = float(det_cfg["draw_line_header_min_width_ratio"])
        if (
            hdr_max_y > 0.0
            and not label
            and y_top <= hdr_max_y
            and (x1 - x0) >= (bounds.width * hdr_min_w_ratio)
        ):
            continue
        rect = _build_line_field_rect(
            x0, x1, y_top, line_height, y_offset, bounds,
            sem_type, label_dir, label_rect, sig_height, sig_min_height, sig_top_clearance,
        )
        if sem_type == "signature" and not rect.is_empty and rect.width > (pad_x * 2.0):
            sig_check = pymupdf.Rect(
                rect.x0 + pad_x,
                rect.y0 + pad_y,
                rect.x1 - pad_x,
                rect.y1 - pad_y,
            )
            if not sig_check.is_empty and sig_check.is_valid:
                blocker_bbox = text_index.text_bbox(sig_check)
                if blocker_bbox is not None:
                    clipped_y0 = blocker_bbox.y1 + sig_top_clearance
                    if clipped_y0 > rect.y0:
                        rect = pymupdf.Rect(rect.x0, clipped_y0, rect.x1, rect.y1)
        if rect.is_empty or rect.width < min_width:
            continue
        if sem_type == "signature" and rect.height < sig_min_height:
            continue
        if skip_non_empty and region_has_content(text_index, rect, pad_x, pad_y, placeholder_regex):
            continue

        if sem_type == "signature":
            sig_counter += 1
            candidates.append(
                FieldCandidate(
                    page_index=page.number,
                    kind="signature",
                    source="drawn_line",
                    semantic_type="signature",
                    name=sanitize_field_name(
                        sig_prefix, page_num, label, sig_counter, max_name_len
                    ),
                    label=label or str(style["default_signature_tooltip"]),
                    rect=rect,
                    multiline=False,
                    priority=get_priority_rank(cfg, "signature"),
                    confidence=0.92,
                )
            )
        else:
            line_counter += 1
            candidates.append(
                FieldCandidate(
                    page_index=page.number,
                    kind="drawn_line",
                    source="drawn_line",
                    semantic_type=sem_type,
                    name=sanitize_field_name(
                        dline_prefix, page_num, label, line_counter, max_name_len
                    ),
                    label=label,
                    rect=rect,
                    multiline=False,
                    priority=get_priority_rank(cfg, "drawn_line"),
                    confidence=0.85,
                )
            )

    return candidates


def _detect_drawn_boxes(
    page: pymupdf.Page,
    text_index: PageTextIndex,
    drawings: list[dict[str, Any]],
    bounds: pymupdf.Rect,
    cfg: dict[str, Any],
    active_kw: ActiveKeywords,
    table_bboxes: list[pymupdf.Rect],
    placeholder_regex: re.Pattern[str],
) -> list[FieldCandidate]:
    det = cfg["detection"]
    tables_cfg = cfg["tables"]
    style = cfg["field_style"]
    max_name_len = int(cfg["labels"]["max_field_name_length"])

    if not bool(det["detect_drawn_boxes"]):
        return []

    min_w = float(det["box_min_width"])
    min_h = float(det["box_min_height"])
    max_h = float(det["box_max_height"])
    max_cov = float(det["box_max_page_coverage"])
    stroke_max_rgb = float(det["box_stroke_max_rgb"])
    fill_min_rgb = float(det["box_fill_min_rgb"])
    max_stroke_w = float(det["box_max_stroke_width"])
    skip_non_empty = bool(det["skip_non_empty_boxes"])
    detect_signatures = bool(det["detect_signature_fields"])
    pad_x = float(style["cell_padding_x"])
    pad_y = float(style["cell_padding_y"])
    multiline_h = float(style["multiline_min_height"])
    box_prefix = str(style["box_field_prefix"])
    sig_prefix = str(style["signature_field_prefix"])
    min_free_h = float(tables_cfg["labeled_cell_min_free_height"])
    min_free_ratio = float(tables_cfg["labeled_cell_min_free_ratio"])
    text_gap = float(tables_cfg["labeled_cell_text_gap"])
    y_tol = float(det["draw_line_y_tolerance"])

    max_page_w = bounds.width * max_cov
    max_page_h = bounds.height * max_cov

    rects: list[pymupdf.Rect] = []
    for drawing in drawings:
        stroke_lum = color_luminance(drawing.get("color"))
        fill_min = color_min_channel(drawing.get("fill"))
        width = float(drawing.get("width") or 0.0)
        stroke_op = drawing.get("stroke_opacity")
        stroke_visible = stroke_op is None or float(stroke_op) > 0.0
        has_dark_stroke = (
            stroke_visible
            and stroke_lum is not None
            and stroke_lum <= stroke_max_rgb
            and 0.0 < width <= max_stroke_w
        )
        has_light_fill = fill_min is not None and fill_min >= fill_min_rgb
        if not has_dark_stroke and not (has_light_fill and stroke_lum is not None):
            continue

        items = drawing.get("items", [])
        closed_rect = extract_closed_rect_from_lines(items, y_tol)
        if closed_rect is not None:
            rects.append(closed_rect)
            continue

        for item in items:
            cmd = item[0]
            if cmd == "re":
                rects.append(pymupdf.Rect(item[1]).normalize())
            elif cmd == "qu":
                rects.append(pymupdf.Quad(item[1]).rect.normalize())

    candidates: list[FieldCandidate] = []
    seen_rects: set[tuple[float, float, float, float]] = set()
    page_num = page.number + 1
    box_counter = 0
    sig_counter = 0

    for raw_rect in rects:
        rect = raw_rect & bounds
        if rect.is_empty or not rect.is_valid:
            continue
        if rect.width < min_w or rect.height < min_h or rect.height > max_h:
            continue
        if rect.width > max_page_w or rect.height > max_page_h:
            continue
        key = (round(rect.x0, 1), round(rect.y0, 1), round(rect.x1, 1), round(rect.y1, 1))
        if key in seen_rects:
            continue
        seen_rects.add(key)

        center = pymupdf.Point((rect.x0 + rect.x1) / 2.0, (rect.y0 + rect.y1) / 2.0)
        if any(tb.contains(center) for tb in table_bboxes):
            continue

        has_text = region_has_content(text_index, rect, pad_x, pad_y, placeholder_regex)
        if has_text:
            text_bbox = compute_text_bbox(text_index, rect)
            if text_bbox is None:
                continue
            free_below_h = rect.y1 - text_bbox.y1 - text_gap - pad_y
            if free_below_h < min_free_h or (free_below_h / rect.height) < min_free_ratio:
                if skip_non_empty:
                    continue
                field_rect = pymupdf.Rect(
                    rect.x0 + pad_x,
                    rect.y0 + pad_y,
                    rect.x1 - pad_x,
                    rect.y1 - pad_y,
                )
                label, sem_type, _, _ = find_best_label_for_rect(
                    text_index, rect, bounds, cfg, active_kw
                )
            else:
                inner_label = text_index.extract_text(rect)
                field_rect = pymupdf.Rect(
                    rect.x0 + pad_x,
                    text_bbox.y1 + text_gap,
                    rect.x1 - pad_x,
                    rect.y1 - pad_y,
                )
                label = inner_label
                sem_type = classify_label(label, active_kw, detect_signatures)
        else:
            field_rect = pymupdf.Rect(
                rect.x0 + pad_x,
                rect.y0 + pad_y,
                rect.x1 - pad_x,
                rect.y1 - pad_y,
            )
            label, sem_type, _, _ = find_best_label_for_rect(
                text_index, rect, bounds, cfg, active_kw
            )

        if field_rect.is_empty or not field_rect.is_valid:
            continue

        if sem_type == "signature":
            sig_counter += 1
            candidates.append(
                FieldCandidate(
                    page_index=page.number,
                    kind="signature",
                    source="box",
                    semantic_type="signature",
                    name=sanitize_field_name(
                        sig_prefix, page_num, label, sig_counter, max_name_len
                    ),
                    label=label or str(style["default_signature_tooltip"]),
                    rect=field_rect,
                    multiline=False,
                    priority=get_priority_rank(cfg, "signature"),
                    confidence=0.92,
                )
            )
        else:
            box_counter += 1
            is_multiline = (field_rect.height >= multiline_h) or (sem_type == "notes")
            candidates.append(
                FieldCandidate(
                    page_index=page.number,
                    kind="box",
                    source="box",
                    semantic_type=sem_type,
                    name=sanitize_field_name(
                        box_prefix, page_num, label, box_counter, max_name_len
                    ),
                    label=label,
                    rect=field_rect,
                    multiline=is_multiline,
                    priority=get_priority_rank(cfg, "box"),
                    confidence=0.87,
                )
            )

    return candidates


def detect_lines_and_boxes(
    page: pymupdf.Page,
    text_index: PageTextIndex,
    drawings: list[dict[str, Any]],
    bounds: pymupdf.Rect,
    cfg: dict[str, Any],
    active_kw: ActiveKeywords,
    table_bboxes: list[pymupdf.Rect],
) -> tuple[list[FieldCandidate], list[FieldCandidate], list[FieldCandidate]]:
    placeholder_regex = re.compile(str(cfg["detection"]["text_placeholder_chars_regex"]))
    underlines = _detect_underlines(
        page, text_index, bounds, cfg, active_kw, table_bboxes, placeholder_regex
    )
    drawn_lines = _detect_drawn_lines(
        page, text_index, drawings, bounds, cfg, active_kw, table_bboxes, placeholder_regex
    )
    boxes = _detect_drawn_boxes(
        page, text_index, drawings, bounds, cfg, active_kw, table_bboxes, placeholder_regex
    )
    return underlines, drawn_lines, boxes
