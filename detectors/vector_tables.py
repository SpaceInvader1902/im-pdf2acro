import re
from typing import Any

import pymupdf

from detectors.scan_cv import scan_region_has_ink
from detectors.semantics import (
    ActiveKeywords,
    classify_label,
    compute_text_bbox,
    find_best_label_for_rect,
    get_priority_rank,
    matches_any,
    region_has_content,
    sanitize_field_name,
)
from models import FieldCandidate, PageTextIndex, ScanGeometryResult


def _bbox_overlap_ratio(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    inter = a & b
    if inter.is_empty or not inter.is_valid:
        return 0.0
    min_area = min(a.width * a.height, b.width * b.height)
    if min_area <= 0.0:
        return 0.0
    return (inter.width * inter.height) / min_area


def _cell_text(
    text_index: PageTextIndex,
    bbox: Any,
    bounds: pymupdf.Rect,
) -> str:
    if bbox is None:
        return ""
    rect = pymupdf.Rect(bbox) & bounds
    if rect.is_empty or not rect.is_valid:
        return ""
    return text_index.extract_text(rect)


def _is_key_value_row(
    texts: list[str],
    placeholder_regex: re.Pattern[str],
) -> bool:
    cleaned = [placeholder_regex.sub("", t) for t in texts]
    count = len(cleaned)
    if count < 2:
        return False
    if count == 2 and bool(cleaned[0]) and not bool(cleaned[1]):
        return True
    for idx in range(count - 1):
        if texts[idx].rstrip().endswith(":") and not cleaned[idx + 1]:
            return True
    if count >= 4 and count % 2 == 0:
        pairs_match = all(
            bool(cleaned[i]) and not bool(cleaned[i + 1]) for i in range(0, count, 2)
        )
        if pairs_match:
            return True
    return False


def _free_rect_in_labeled_cell(
    text_index: PageTextIndex,
    raw_rect: pymupdf.Rect,
    cfg: dict[str, Any],
) -> pymupdf.Rect | None:
    tables_cfg = cfg["tables"]
    style = cfg["field_style"]
    pad_x = float(style["cell_padding_x"])
    pad_y = float(style["cell_padding_y"])
    min_free_h = float(tables_cfg["labeled_cell_min_free_height"])
    min_free_ratio = float(tables_cfg["labeled_cell_min_free_ratio"])
    min_free_w = (float(tables_cfg["labeled_cell_min_free_width"]) if bool(tables_cfg["labeled_cell_allow_right_space"]) else float("inf"))
    min_right_ratio = (float(tables_cfg["labeled_cell_min_right_ratio"]) if bool(tables_cfg["labeled_cell_allow_right_space"]) else float("inf"))
    gap = float(tables_cfg["labeled_cell_text_gap"])

    text_bbox = compute_text_bbox(text_index, raw_rect)
    if text_bbox is None:
        return None

    free_below_h = raw_rect.y1 - text_bbox.y1 - gap - pad_y
    if (
        raw_rect.height > 0.0
        and free_below_h >= min_free_h
        and (free_below_h / raw_rect.height) >= min_free_ratio
    ):
        cand = pymupdf.Rect(
            raw_rect.x0 + pad_x,
            text_bbox.y1 + gap,
            raw_rect.x1 - pad_x,
            raw_rect.y1 - pad_y,
        )
        if not cand.is_empty and cand.is_valid:
            return cand

    free_right_w = raw_rect.x1 - text_bbox.x1 - gap - pad_x
    if (
        raw_rect.width > 0.0
        and free_right_w >= min_free_w
        and (free_right_w / raw_rect.width) >= min_right_ratio
    ):
        cand = pymupdf.Rect(
            text_bbox.x1 + gap,
            raw_rect.y0 + pad_y,
            raw_rect.x1 - pad_x,
            raw_rect.y1 - pad_y,
        )
        if not cand.is_empty and cand.is_valid:
            return cand

    return None


def _collect_tables(
    page: pymupdf.Page,
    cfg: dict[str, Any],
    extra_lines: list[tuple[tuple[float, float], tuple[float, float]]] | None,
    force_lines_strategy: bool,
) -> tuple[list[Any], list[pymupdf.Rect]]:
    tables_cfg = cfg["tables"]
    overlap_thr = float(tables_cfg["strategy_overlap_threshold"])

    base_kwargs: dict[str, Any] = {
        "use_layout": bool(tables_cfg["use_layout"]),
        "snap_tolerance": float(tables_cfg["snap_tolerance"]),
        "join_tolerance": float(tables_cfg["join_tolerance"]),
        "edge_min_length": float(tables_cfg["edge_min_length"]),
        "intersection_tolerance": float(tables_cfg["intersection_tolerance"]),
        "min_words_vertical": int(tables_cfg["min_words_vertical"]),
        "min_words_horizontal": int(tables_cfg["min_words_horizontal"]),
    }
    if extra_lines:
        base_kwargs["add_lines"] = extra_lines

    if force_lines_strategy:
        strategies = [["lines", "lines"]]
    else:
        strategies = [[str(pair[0]), str(pair[1])] for pair in tables_cfg["primary_strategies"]]

    collected: list[Any] = []
    collected_bboxes: list[pymupdf.Rect] = []
    fallback_cells: list[pymupdf.Rect] = []
    seen_fallback: set[tuple[float, float, float, float]] = set()
    enable_cell_fallback = bool(tables_cfg["enable_cell_fallback"])

    for v_strat, h_strat in strategies:
        finder = page.find_tables(
            vertical_strategy=v_strat,
            horizontal_strategy=h_strat,
            **base_kwargs,
        )
        if finder.tables:
            for table in finder.tables:
                tbox = pymupdf.Rect(table.bbox)
                if any(_bbox_overlap_ratio(tbox, prev) >= overlap_thr for prev in collected_bboxes):
                    continue
                collected.append(table)
                collected_bboxes.append(tbox)
        elif enable_cell_fallback:
            for bbox in getattr(finder, "cells", None) or []:
                if bbox is None:
                    continue
                rect = pymupdf.Rect(bbox).normalize()
                if rect.is_empty or not rect.is_valid:
                    continue
                key = (round(rect.x0, 1), round(rect.y0, 1), round(rect.x1, 1), round(rect.y1, 1))
                if key in seen_fallback:
                    continue
                seen_fallback.add(key)
                fallback_cells.append(rect)

    if (
        not collected
        and not force_lines_strategy
        and bool(tables_cfg["enable_text_strategy_fallback"])
    ):
        pair = [str(item) for item in tables_cfg["text_strategy_pair"]]
        finder = page.find_tables(
            vertical_strategy=pair[0],
            horizontal_strategy=pair[1],
            **base_kwargs,
        )
        for table in finder.tables:
            tbox = pymupdf.Rect(table.bbox)
            collected.append(table)
            collected_bboxes.append(tbox)

    if fallback_cells and collected_bboxes:
        fallback_cells = [
            cell
            for cell in fallback_cells
            if not any(_bbox_overlap_ratio(cell, tbox) >= overlap_thr for tbox in collected_bboxes)
        ]

    return collected, fallback_cells


def _build_fallback_cell_candidates(
    page: pymupdf.Page,
    text_index: PageTextIndex,
    bounds: pymupdf.Rect,
    cfg: dict[str, Any],
    active_kw: ActiveKeywords,
    raw_cells: list[pymupdf.Rect],
    seen_cells: set[tuple[float, float, float, float]],
    scan_result: ScanGeometryResult | None,
) -> tuple[list[FieldCandidate], list[pymupdf.Rect]]:
    tables_cfg = cfg["tables"]
    det = cfg["detection"]
    style = cfg["field_style"]
    max_name_len = int(cfg["labels"]["max_field_name_length"])

    min_w = float(tables_cfg["min_cell_width"])
    min_h = float(tables_cfg["min_cell_height"])
    min_fallback_cells = int(tables_cfg["min_fallback_cells"])
    skip_non_empty = bool(tables_cfg["skip_non_empty_cells"])
    skip_non_empty_scan = bool(tables_cfg["skip_non_empty_scan_cells"])
    detect_labeled_boxes = bool(tables_cfg["detect_labeled_box_cells"])
    detect_signatures = bool(det["detect_signature_fields"])
    pad_x = float(style["cell_padding_x"])
    pad_y = float(style["cell_padding_y"])
    multiline_h = float(style["multiline_min_height"])
    tbl_prefix = str(style["table_field_prefix"])
    sig_prefix = str(style["signature_field_prefix"])
    scan_cfg = cfg["scan_detection"]
    placeholder_regex = re.compile(str(det["text_placeholder_chars_regex"]))

    valid_rects: list[pymupdf.Rect] = []
    for cell_rect in raw_cells:
        raw_rect = cell_rect & bounds
        if raw_rect.is_empty or not raw_rect.is_valid:
            continue
        if raw_rect.width < min_w or raw_rect.height < min_h:
            continue
        cell_key = (
            round(raw_rect.x0, 1),
            round(raw_rect.y0, 1),
            round(raw_rect.x1, 1),
            round(raw_rect.y1, 1),
        )
        if cell_key in seen_cells:
            continue
        seen_cells.add(cell_key)
        valid_rects.append(raw_rect)

    if len(valid_rects) < min_fallback_cells:
        return [], []

    valid_rects.sort(key=lambda r: (round(r.y0, 1), round(r.x0, 1)))

    candidates: list[FieldCandidate] = []
    page_num = page.number + 1
    tbl_counter = 0
    sig_counter = 0

    for raw_rect in valid_rects:
        target_rect = pymupdf.Rect(
            raw_rect.x0 + pad_x,
            raw_rect.y0 + pad_y,
            raw_rect.x1 - pad_x,
            raw_rect.y1 - pad_y,
        )
        if target_rect.is_empty or not target_rect.is_valid:
            continue

        has_text = region_has_content(text_index, target_rect, 0.0, 0.0, placeholder_regex)
        if has_text:
            if detect_labeled_boxes:
                free_rect = _free_rect_in_labeled_cell(text_index, raw_rect, cfg)
                if free_rect is None:
                    continue
                target_rect = free_rect
                label = text_index.extract_text(raw_rect)
            elif skip_non_empty:
                continue
            else:
                label, _, _, _ = find_best_label_for_rect(
                    text_index, raw_rect, bounds, cfg, active_kw
                )
        else:
            if (
                skip_non_empty_scan
                and scan_result is not None
                and scan_result.binary_image is not None
                and scan_region_has_ink(scan_result, page, target_rect, scan_cfg)
            ):
                continue
            label, _, _, _ = find_best_label_for_rect(
                text_index, raw_rect, bounds, cfg, active_kw
            )

        sem_type = classify_label(label, active_kw, detect_signatures)
        if sem_type == "signature":
            sig_counter += 1
            candidates.append(
                FieldCandidate(
                    page_index=page.number,
                    kind="signature",
                    source="table_fallback",
                    semantic_type="signature",
                    name=sanitize_field_name(sig_prefix, page_num, label, sig_counter, max_name_len),
                    label=label or str(style["default_signature_tooltip"]),
                    rect=target_rect,
                    multiline=False,
                    priority=get_priority_rank(cfg, "signature"),
                    confidence=0.8,
                )
            )
            continue

        tbl_counter += 1
        is_multiline = (target_rect.height >= multiline_h) or (sem_type == "notes")
        candidates.append(
            FieldCandidate(
                page_index=page.number,
                kind="table",
                source="table_fallback",
                semantic_type=sem_type,
                name=sanitize_field_name(tbl_prefix, page_num, label, tbl_counter, max_name_len),
                label=label,
                rect=target_rect,
                multiline=is_multiline,
                priority=get_priority_rank(cfg, "table"),
                confidence=0.78,
            )
        )

    return candidates, valid_rects


def detect_table_cells(
    page: pymupdf.Page,
    text_index: PageTextIndex,
    bounds: pymupdf.Rect,
    cfg: dict[str, Any],
    active_kw: ActiveKeywords,
    extra_lines: list[tuple[tuple[float, float], tuple[float, float]]] | None = None,
    force_lines_strategy: bool = False,
    scan_result: ScanGeometryResult | None = None,
) -> tuple[list[FieldCandidate], list[pymupdf.Rect]]:
    tables_cfg = cfg["tables"]
    det = cfg["detection"]
    style = cfg["field_style"]

    if not bool(tables_cfg["detect_tables"]):
        return [], []

    tables, fallback_cells = _collect_tables(page, cfg, extra_lines, force_lines_strategy)
    if not tables and not fallback_cells:
        return [], []

    min_w = float(tables_cfg["min_cell_width"])
    min_h = float(tables_cfg["min_cell_height"])
    pad_x = float(style["cell_padding_x"])
    pad_y = float(style["cell_padding_y"])
    multiline_h = float(style["multiline_min_height"])
    tbl_prefix = str(style["table_field_prefix"])
    chk_prefix = str(style["checkbox_field_prefix"])
    sig_prefix = str(style["signature_field_prefix"])
    skip_header = bool(tables_cfg["skip_header_row"])
    detect_kv = bool(tables_cfg["detect_key_value_tables"])
    skip_non_empty = bool(tables_cfg["skip_non_empty_cells"])
    detect_labeled_boxes = bool(tables_cfg["detect_labeled_box_cells"])
    detect_status_checkboxes = bool(tables_cfg["detect_status_checkboxes"])
    status_checkbox_size = float(tables_cfg["status_checkbox_size"])
    detect_signatures = bool(det["detect_signature_fields"])
    placeholder_regex = re.compile(str(det["text_placeholder_chars_regex"]))

    candidates: list[FieldCandidate] = []
    table_bboxes: list[pymupdf.Rect] = []
    seen_cells: set[tuple[float, float, float, float]] = set()
    page_num = page.number + 1

    for t_idx, table in enumerate(tables, start=1):
        tbox = pymupdf.Rect(table.bbox) & bounds
        if not tbox.is_empty and tbox.is_valid:
            table_bboxes.append(tbox)

        if not table.rows:
            continue

        row0_texts = [
            _cell_text(text_index, bbox, bounds) for bbox in table.rows[0].cells
        ]
        header_joined = " ".join(part for part in row0_texts if part)
        if active_kw.exclude_header and matches_any(header_joined, active_kw.exclude_header):
            continue

        is_kv_first_row = detect_kv and _is_key_value_row(row0_texts, placeholder_regex)
        has_header_row = skip_header and table.row_count > 1 and not is_kv_first_row

        status_cols: set[int] = set()
        if detect_status_checkboxes and has_header_row:
            for c_idx, h_text in enumerate(row0_texts, start=1):
                if h_text and matches_any(h_text, active_kw.status_checkbox):
                    status_cols.add(c_idx)

        for r_idx, row in enumerate(table.rows, start=1):
            if has_header_row and r_idx == 1:
                continue

            row_texts = [
                _cell_text(text_index, bbox, bounds) for bbox in row.cells
            ]

            for c_idx, bbox in enumerate(row.cells, start=1):
                if bbox is None:
                    continue

                raw_rect = pymupdf.Rect(bbox) & bounds
                if raw_rect.is_empty or not raw_rect.is_valid:
                    continue

                cell_key = (
                    round(raw_rect.x0, 1),
                    round(raw_rect.y0, 1),
                    round(raw_rect.x1, 1),
                    round(raw_rect.y1, 1),
                )
                if cell_key in seen_cells:
                    continue
                seen_cells.add(cell_key)

                if raw_rect.width < min_w or raw_rect.height < min_h:
                    continue

                cell_text = row_texts[c_idx - 1]
                cleaned = placeholder_regex.sub("", cell_text)
                col_header = row0_texts[c_idx - 1] if (has_header_row and c_idx - 1 < len(row0_texts)) else ""
                left_label = row_texts[c_idx - 2] if c_idx >= 2 else ""

                if cleaned:
                    if detect_labeled_boxes:
                        free_rect = _free_rect_in_labeled_cell(text_index, raw_rect, cfg)
                        if free_rect is None:
                            continue
                        target_rect = free_rect
                        label = cell_text
                    elif skip_non_empty:
                        continue
                    else:
                        target_rect = pymupdf.Rect(
                            raw_rect.x0 + pad_x,
                            raw_rect.y0 + pad_y,
                            raw_rect.x1 - pad_x,
                            raw_rect.y1 - pad_y,
                        )
                        if target_rect.is_empty or not target_rect.is_valid:
                            continue
                        label = col_header or left_label
                else:
                    target_rect = pymupdf.Rect(
                        raw_rect.x0 + pad_x,
                        raw_rect.y0 + pad_y,
                        raw_rect.x1 - pad_x,
                        raw_rect.y1 - pad_y,
                    )
                    if target_rect.is_empty or not target_rect.is_valid:
                        continue
                    if col_header and left_label and not has_header_row:
                        label = f"{col_header} {left_label}".strip()
                    elif col_header:
                        label = col_header
                    else:
                        label = left_label

                if c_idx in status_cols and not cleaned:
                    box_size = min(status_checkbox_size, target_rect.width, target_rect.height)
                    cx = (target_rect.x0 + target_rect.x1) / 2.0
                    cy = (target_rect.y0 + target_rect.y1) / 2.0
                    half = box_size / 2.0
                    box_rect = pymupdf.Rect(cx - half, cy - half, cx + half, cy + half)
                    candidates.append(
                        FieldCandidate(
                            page_index=page.number,
                            kind="checkbox",
                            source="table",
                            semantic_type="checkbox",
                            name=f"{chk_prefix}_p{page_num}_t{t_idx}_r{r_idx}_c{c_idx}",
                            label=col_header,
                            rect=box_rect,
                            multiline=False,
                            priority=get_priority_rank(cfg, "checkbox"),
                            confidence=0.9,
                        )
                    )
                    continue

                sem_type = classify_label(label, active_kw, detect_signatures)
                if sem_type == "signature":
                    candidates.append(
                        FieldCandidate(
                            page_index=page.number,
                            kind="signature",
                            source="table",
                            semantic_type="signature",
                            name=f"{sig_prefix}_p{page_num}_t{t_idx}_r{r_idx}_c{c_idx}",
                            label=label or str(style["default_signature_tooltip"]),
                            rect=target_rect,
                            multiline=False,
                            priority=get_priority_rank(cfg, "signature"),
                            confidence=0.95,
                        )
                    )
                    continue

                is_multiline = (target_rect.height >= multiline_h) or (sem_type == "notes")
                candidates.append(
                    FieldCandidate(
                        page_index=page.number,
                        kind="table",
                        source="table",
                        semantic_type=sem_type,
                        name=f"{tbl_prefix}_p{page_num}_t{t_idx}_r{r_idx}_c{c_idx}",
                        label=label,
                        rect=target_rect,
                        multiline=is_multiline,
                        priority=get_priority_rank(cfg, "table"),
                        confidence=0.9,
                    )
                )

    if fallback_cells and bool(tables_cfg["enable_cell_fallback"]):
        fb_candidates, fb_bboxes = _build_fallback_cell_candidates(
            page,
            text_index,
            bounds,
            cfg,
            active_kw,
            fallback_cells,
            seen_cells,
            scan_result,
        )
        candidates.extend(fb_candidates)
        table_bboxes.extend(fb_bboxes)

    return candidates, table_bboxes
