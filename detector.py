import re
import time
from typing import Any

import pymupdf

from detectors.checkboxes import detect_checkboxes
from detectors.scan_cv import detect_scan_geometry, scan_region_has_ink
from detectors.semantics import (
    ActiveKeywords,
    build_active_keywords,
    build_page_text_index,
    find_best_label_for_rect,
    get_priority_rank,
    region_has_content,
    sanitize_field_name,
)
from detectors.vector_lines import detect_lines_and_boxes
from detectors.vector_tables import detect_table_cells
from keywords_loader import KeywordPack
from models import FieldCandidate, PageDetectionResult, PageTextIndex, ScanGeometryResult
from ocr import run_ocr_if_needed
from resolver import resolve_page_fields


def _build_scan_candidates(
    page: pymupdf.Page,
    text_index: PageTextIndex,
    bounds: pymupdf.Rect,
    cfg: dict[str, Any],
    active_kw: ActiveKeywords,
    scan_result: ScanGeometryResult,
    table_bboxes: list[pymupdf.Rect],
) -> list[FieldCandidate]:
    scan_cfg = cfg["scan_detection"]
    det = cfg["detection"]
    style = cfg["field_style"]
    max_name_len = int(cfg["labels"]["max_field_name_length"])

    field_h = float(scan_cfg["field_height_pt"])
    y_offset = float(scan_cfg["y_offset_pt"])
    sig_height = float(det["signature_field_height"])
    sig_min_height = float(det["signature_min_height"])
    sig_top_clearance = float(det["signature_top_clearance"])
    y_tol = float(det["draw_line_y_tolerance"])
    pad_x = float(style["cell_padding_x"])
    pad_y = float(style["cell_padding_y"])
    sline_prefix = str(style["scan_line_field_prefix"])
    sig_prefix = str(style["signature_field_prefix"])
    chk_prefix = str(style["checkbox_field_prefix"])
    placeholder_regex = re.compile(str(det["text_placeholder_chars_regex"]))

    expanded_tables = [
        pymupdf.Rect(tb.x0 - y_tol, tb.y0 - y_tol, tb.x1 + y_tol, tb.y1 + y_tol)
        for tb in table_bboxes
    ]

    candidates: list[FieldCandidate] = []
    page_num = page.number + 1
    line_counter = 0
    sig_counter = 0
    chk_counter = 0

    for h_rect in scan_result.standalone_h_lines:
        center = pymupdf.Point((h_rect.x0 + h_rect.x1) / 2.0, (h_rect.y0 + h_rect.y1) / 2.0)
        if any(tb.contains(center) for tb in expanded_tables):
            continue

        label, sem_type, label_dir, label_rect = find_best_label_for_rect(
            text_index, h_rect, bounds, cfg, active_kw
        )
        target_h = sig_height if sem_type == "signature" else field_h
        y_bottom = h_rect.y0 + y_offset
        y_start = y_bottom - target_h
        if sem_type == "signature" and label_dir == "above" and label_rect is not None:
            clamped = max(y_start, label_rect.y1 + sig_top_clearance)
            if (y_bottom - clamped) >= sig_min_height:
                y_start = clamped
        rect = pymupdf.Rect(h_rect.x0, y_start, h_rect.x1, y_bottom) & bounds
        if rect.is_empty or not rect.is_valid:
            continue

        if region_has_content(text_index, rect, pad_x, pad_y, placeholder_regex):
            continue
        if scan_region_has_ink(scan_result, page, rect, scan_cfg):
            continue

        if sem_type == "signature":
            sig_counter += 1
            candidates.append(
                FieldCandidate(
                    page_index=page.number,
                    kind="signature",
                    source="scan_line",
                    semantic_type="signature",
                    name=sanitize_field_name(sig_prefix, page_num, label, sig_counter, max_name_len),
                    label=label or str(style["default_signature_tooltip"]),
                    rect=rect,
                    multiline=False,
                    priority=get_priority_rank(cfg, "signature"),
                    confidence=0.82,
                )
            )
        else:
            line_counter += 1
            candidates.append(
                FieldCandidate(
                    page_index=page.number,
                    kind="scan_line",
                    source="scan_line",
                    semantic_type=sem_type,
                    name=sanitize_field_name(sline_prefix, page_num, label, line_counter, max_name_len),
                    label=label,
                    rect=rect,
                    multiline=False,
                    priority=get_priority_rank(cfg, "scan_line"),
                    confidence=0.75,
                )
            )

    chk_priority = get_priority_rank(cfg, "checkbox")
    for cb_rect in scan_result.checkbox_rects:
        chk_counter += 1
        candidates.append(
            FieldCandidate(
                page_index=page.number,
                kind="checkbox",
                source="scan_checkbox",
                semantic_type="checkbox",
                name=sanitize_field_name(chk_prefix, page_num, "", chk_counter, max_name_len),
                label="",
                rect=cb_rect,
                multiline=False,
                priority=chk_priority,
                confidence=0.82,
            )
        )

    return candidates


def detect_page_fields(
    page: pymupdf.Page,
    cfg: dict[str, Any],
    keyword_packs: list[KeywordPack],
) -> PageDetectionResult:
    bounds = pymupdf.Rect(0.0, 0.0, float(page.cropbox.width), float(page.cropbox.height))
    existing_rects = [pymupdf.Rect(w.rect) for w in (page.widgets() or [])]

    base_textpage = page.get_textpage(flags=pymupdf.TEXTFLAGS_TEXT)

    t0 = time.perf_counter()
    textpage, is_scan, used_ocr, ocr_warnings = run_ocr_if_needed(
        page, base_textpage, bounds, cfg
    )
    t_ocr = time.perf_counter()

    page_text = page.get_text("text", textpage=textpage)
    text_index = build_page_text_index(page, textpage)
    active_kw = build_active_keywords(keyword_packs, page_text, cfg)
    drawings = page.get_cdrawings()

    scan_result = detect_scan_geometry(page, bounds, cfg, is_scan)
    t_scan = time.perf_counter()

    warnings = list(ocr_warnings)
    used_scan_cv = False
    extra_lines: list[tuple[tuple[float, float], tuple[float, float]]] | None = None
    force_lines = False
    if scan_result is not None:
        warnings.extend(scan_result.warnings)
        used_scan_cv = scan_result.binary_image is not None
        min_grid = int(cfg["scan_detection"]["min_grid_lines_for_table"])
        if len(scan_result.grid_lines) >= min_grid:
            extra_lines = scan_result.grid_lines
            force_lines = True

    table_fields, table_bboxes = detect_table_cells(
        page, text_index, bounds, cfg, active_kw,
        extra_lines=extra_lines,
        force_lines_strategy=force_lines,
        scan_result=scan_result if used_scan_cv else None,
    )
    t_tables = time.perf_counter()

    underline_fields, drawn_line_fields, box_fields = detect_lines_and_boxes(
        page, text_index, drawings, bounds, cfg, active_kw, table_bboxes
    )
    scan_fields: list[FieldCandidate] = []
    if scan_result is not None and used_scan_cv:
        scan_fields = _build_scan_candidates(
            page, text_index, bounds, cfg, active_kw, scan_result, table_bboxes
        )
    t_lines = time.perf_counter()

    checkbox_fields = detect_checkboxes(page, text_index, drawings, bounds, cfg)
    t_chk = time.perf_counter()

    all_candidates = (
        table_fields
        + underline_fields
        + drawn_line_fields
        + box_fields
        + scan_fields
        + checkbox_fields
    )
    resolved = resolve_page_fields(all_candidates, existing_rects, bounds, cfg)
    t_resolve = time.perf_counter()

    return PageDetectionResult(
        fields=resolved,
        is_scan=is_scan,
        used_ocr=used_ocr,
        used_scan_cv=used_scan_cv,
        ocr_ms=(t_ocr - t0) * 1000.0,
        scan_cv_ms=(t_scan - t_ocr) * 1000.0,
        tables_ms=(t_tables - t_scan) * 1000.0,
        lines_ms=(t_lines - t_tables) * 1000.0,
        checkboxes_ms=(t_chk - t_lines) * 1000.0,
        resolve_ms=(t_resolve - t_chk) * 1000.0,
        warnings=warnings,
    )
