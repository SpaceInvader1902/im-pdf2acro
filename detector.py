import re
from dataclasses import dataclass
from typing import Any

import pymupdf


@dataclass(frozen=True)
class FieldCandidate:
    page_index: int
    kind: str
    name: str
    rect: pymupdf.Rect
    multiline: bool


def _is_excluded_table(
    page: pymupdf.Page,
    table: Any,
    keywords: list[str],
) -> bool:
    if not keywords or not table.rows:
        return False

    header_parts: list[str] = []
    for bbox in table.rows[0].cells:
        if bbox is None:
            continue
        header_parts.append(page.get_text("text", clip=pymupdf.Rect(bbox)).strip())

    header_text = " ".join(header_parts).lower()
    return any(keyword.lower() in header_text for keyword in keywords)


def _get_status_column_indices(
    page: pymupdf.Page,
    table: Any,
    keywords: list[str],
) -> set[int]:
    if not keywords or not table.rows:
        return set()

    lowered = [keyword.lower() for keyword in keywords]
    indices: set[int] = set()
    for c_idx, bbox in enumerate(table.rows[0].cells, start=1):
        if bbox is None:
            continue
        header_text = page.get_text("text", clip=pymupdf.Rect(bbox)).strip().lower()
        if any(keyword in header_text for keyword in lowered):
            indices.add(c_idx)
    return indices


def _is_dark_color(color: Any, max_rgb: float) -> bool:
    if not color:
        return False
    if len(color) == 4:
        return float(color[3]) >= (1.0 - max_rgb)
    return max(float(c) for c in color) <= max_rgb


def _region_has_content(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    pad_x: float,
    pad_y: float,
) -> bool:
    inset_x = pad_x if rect.width > (pad_x * 2.0) else 0.0
    inset_y = pad_y if rect.height > (pad_y * 2.0) else 0.0
    check_rect = pymupdf.Rect(
        rect.x0 + inset_x,
        rect.y0 + inset_y,
        rect.x1 - inset_x,
        rect.y1 - inset_y,
    )
    region_text = page.get_text("text", clip=check_rect)
    cleaned_text = re.sub(r"[_\s]+", "", region_text)
    return bool(cleaned_text)


def detect_table_cells(
    page: pymupdf.Page,
    cfg: dict[str, Any],
) -> tuple[list[FieldCandidate], list[pymupdf.Rect]]:
    det = cfg["detection"]
    style = cfg["field_style"]

    if not det["detect_tables"]:
        return [], []

    finder = page.find_tables(
        vertical_strategy=str(det["table_vertical_strategy"]),
        horizontal_strategy=str(det["table_horizontal_strategy"]),
    )

    candidates: list[FieldCandidate] = []
    table_bboxes: list[pymupdf.Rect] = []
    seen_cells: set[tuple[float, float, float, float]] = set()

    min_w = float(det["min_cell_width"])
    min_h = float(det["min_cell_height"])
    pad_x = float(style["cell_padding_x"])
    pad_y = float(style["cell_padding_y"])
    multiline_h = float(style["multiline_min_height"])
    prefix = str(style["table_field_prefix"])
    checkbox_prefix = str(style["checkbox_field_prefix"])
    skip_header = bool(det["skip_header_row"])
    skip_non_empty = bool(det["skip_non_empty_cells"])
    exclude_keywords = [str(k) for k in det["exclude_header_keywords"]]
    detect_status_checkboxes = bool(det["detect_status_checkboxes"])
    status_keywords = [str(k) for k in det["status_header_keywords"]]
    status_checkbox_size = float(det["status_checkbox_size"])

    page_num = page.number + 1

    for t_idx, table in enumerate(finder.tables, start=1):
        table_bboxes.append(pymupdf.Rect(table.bbox))

        if _is_excluded_table(page, table, exclude_keywords):
            continue

        status_cols = (
            _get_status_column_indices(page, table, status_keywords)
            if detect_status_checkboxes
            else set()
        )

        for r_idx, row in enumerate(table.rows, start=1):
            if skip_header and r_idx == 1:
                continue

            for c_idx, bbox in enumerate(row.cells, start=1):
                if bbox is None:
                    continue

                cell_key = (
                    round(bbox[0], 1),
                    round(bbox[1], 1),
                    round(bbox[2], 1),
                    round(bbox[3], 1),
                )
                if cell_key in seen_cells:
                    continue
                seen_cells.add(cell_key)

                raw_rect = pymupdf.Rect(bbox)
                if raw_rect.width < min_w or raw_rect.height < min_h:
                    continue

                if skip_non_empty:
                    cell_text = page.get_text("text", clip=raw_rect).strip()
                    if cell_text:
                        continue

                padded_rect = pymupdf.Rect(
                    raw_rect.x0 + pad_x,
                    raw_rect.y0 + pad_y,
                    raw_rect.x1 - pad_x,
                    raw_rect.y1 - pad_y,
                )
                if padded_rect.is_empty or not padded_rect.is_valid:
                    continue

                if c_idx in status_cols:
                    box_size = min(
                        status_checkbox_size,
                        padded_rect.width,
                        padded_rect.height,
                    )
                    cx = (padded_rect.x0 + padded_rect.x1) / 2.0
                    cy = (padded_rect.y0 + padded_rect.y1) / 2.0
                    half = box_size / 2.0
                    box_rect = pymupdf.Rect(
                        cx - half,
                        cy - half,
                        cx + half,
                        cy + half,
                    )
                    candidates.append(
                        FieldCandidate(
                            page_index=page.number,
                            kind="checkbox",
                            name=f"{checkbox_prefix}_p{page_num}_t{t_idx}_r{r_idx}_c{c_idx}",
                            rect=box_rect,
                            multiline=False,
                        )
                    )
                    continue

                candidates.append(
                    FieldCandidate(
                        page_index=page.number,
                        kind="table",
                        name=f"{prefix}_p{page_num}_t{t_idx}_r{r_idx}_c{c_idx}",
                        rect=padded_rect,
                        multiline=padded_rect.height >= multiline_h,
                    )
                )

    return candidates, table_bboxes


def detect_underlines(
    page: pymupdf.Page,
    cfg: dict[str, Any],
    table_bboxes: list[pymupdf.Rect],
) -> list[FieldCandidate]:
    det = cfg["detection"]
    style = cfg["field_style"]

    if not det["detect_underlines"]:
        return []

    pattern = re.compile(str(det["underline_pattern"]))
    field_height = float(det["underline_field_height"])
    y_offset = float(det["underline_y_offset"])
    min_width = float(det["underline_min_width"])
    skip_non_empty_lines = bool(det["skip_non_empty_underlines"])
    pad_x = float(style["cell_padding_x"])
    pad_y = float(style["cell_padding_y"])
    prefix = str(style["line_field_prefix"])

    raw = page.get_text("rawdict")
    candidates: list[FieldCandidate] = []
    page_num = page.number + 1
    counter = 0

    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue

        for line in block.get("lines", []):
            for span in line.get("spans", []):
                chars = span.get("chars", [])
                if not chars:
                    continue

                span_text = "".join(ch["c"] for ch in chars)
                for match in pattern.finditer(span_text):
                    segment = chars[match.start() : match.end()]
                    x0 = min(ch["bbox"][0] for ch in segment)
                    x1 = max(ch["bbox"][2] for ch in segment)
                    if (x1 - x0) < min_width:
                        continue

                    baseline_y = max(ch["bbox"][3] for ch in segment)
                    rect = pymupdf.Rect(
                        x0,
                        baseline_y - field_height + y_offset,
                        x1,
                        baseline_y + y_offset,
                    )
                    rect = rect & page.rect
                    if rect.is_empty or rect.width < min_width:
                        continue

                    center = pymupdf.Point(
                        (rect.x0 + rect.x1) / 2.0,
                        (rect.y0 + rect.y1) / 2.0,
                    )
                    if any(tb.contains(center) for tb in table_bboxes):
                        continue

                    if skip_non_empty_lines and _region_has_content(page, rect, pad_x, pad_y):
                        continue

                    counter += 1
                    candidates.append(
                        FieldCandidate(
                            page_index=page.number,
                            kind="underline",
                            name=f"{prefix}_p{page_num}_n{counter}",
                            rect=rect,
                            multiline=False,
                        )
                    )

    return candidates


def detect_checkboxes(
    page: pymupdf.Page,
    cfg: dict[str, Any],
) -> list[FieldCandidate]:
    det = cfg["detection"]
    style = cfg["field_style"]

    if not det["detect_checkboxes"]:
        return []

    target_chars = {str(ch) for ch in det["checkbox_chars"]}
    min_size = float(det["checkbox_min_size"])
    max_size = float(det["checkbox_max_size"])
    padding = float(det["checkbox_padding"])
    prefix = str(style["checkbox_field_prefix"])

    raw = page.get_text("rawdict")
    candidates: list[FieldCandidate] = []
    page_num = page.number + 1
    counter = 0

    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue

        for line in block.get("lines", []):
            for span in line.get("spans", []):
                for ch in span.get("chars", []):
                    if ch.get("c") not in target_chars:
                        continue
                    bx0, by0, bx1, by1 = ch["bbox"]
                    width = bx1 - bx0
                    height = by1 - by0
                    if width < min_size or width > max_size:
                        continue
                    if height < min_size or height > max_size:
                        continue

                    rect = pymupdf.Rect(
                        bx0 - padding,
                        by0 - padding,
                        bx1 + padding,
                        by1 + padding,
                    )
                    rect = rect & page.rect
                    if rect.is_empty or not rect.is_valid:
                        continue

                    counter += 1
                    candidates.append(
                        FieldCandidate(
                            page_index=page.number,
                            kind="checkbox",
                            name=f"{prefix}_p{page_num}_n{counter}",
                            rect=rect,
                            multiline=False,
                        )
                    )

    return candidates


def detect_drawn_lines(
    page: pymupdf.Page,
    cfg: dict[str, Any],
    table_bboxes: list[pymupdf.Rect],
    underline_fields: list[FieldCandidate],
) -> list[FieldCandidate]:
    det = cfg["detection"]
    style = cfg["field_style"]

    if not det["detect_drawn_lines"]:
        return []

    max_thickness = float(det["draw_line_max_thickness"])
    y_tol = float(det["draw_line_y_tolerance"])
    merge_tol = float(det["draw_line_merge_tolerance"])
    min_width = float(det["draw_line_min_width"])
    max_width = float(det["draw_line_max_width"])
    max_rgb = float(det["draw_line_max_rgb"])
    line_height = float(det["draw_line_field_height"])
    y_offset = float(det["draw_line_y_offset"])
    lookback_x = float(det["draw_line_label_lookback_x"])
    label_y_pad = float(det["draw_line_label_y_pad"])
    skip_non_empty = bool(det["skip_non_empty_drawn_lines"])
    detect_signatures = bool(det["detect_signature_fields"])
    sig_keywords = [str(k).lower() for k in det["signature_label_keywords"]]
    sig_height = float(det["signature_field_height"])
    pad_x = float(style["cell_padding_x"])
    pad_y = float(style["cell_padding_y"])
    dline_prefix = str(style["drawn_line_field_prefix"])
    sig_prefix = str(style["signature_field_prefix"])

    raw_segments: list[tuple[float, float, float, float]] = []
    for drawing in page.get_drawings():
        fill = drawing.get("fill")
        stroke = drawing.get("color")
        width = float(drawing.get("width") or 0.0)
        for item in drawing.get("items", []):
            cmd = item[0]
            if cmd == "re" and _is_dark_color(fill, max_rgb):
                r = pymupdf.Rect(item[1])
                if r.width > 0.0 and r.height <= max_thickness:
                    raw_segments.append((r.x0, r.x1, r.y0, r.y1))
            elif (
                cmd == "l"
                and _is_dark_color(stroke, max_rgb)
                and 0.0 < width <= max_thickness
            ):
                p1, p2 = item[1], item[2]
                if abs(p1.y - p2.y) <= max_thickness:
                    x0 = min(p1.x, p2.x)
                    x1 = max(p1.x, p2.x)
                    if x1 > x0:
                        y_top = min(p1.y, p2.y) - (width / 2.0)
                        y_bot = max(p1.y, p2.y) + (width / 2.0)
                        raw_segments.append((x0, x1, y_top, y_bot))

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
        cur_x0, cur_x1, cur_y0, cur_y1 = group[0]
        for seg_x0, seg_x1, seg_y0, seg_y1 in group[1:]:
            if seg_x0 <= cur_x1 + merge_tol:
                cur_x1 = max(cur_x1, seg_x1)
                cur_y0 = min(cur_y0, seg_y0)
                cur_y1 = max(cur_y1, seg_y1)
            else:
                merged_lines.append((cur_x0, cur_x1, cur_y0, cur_y1))
                cur_x0, cur_x1, cur_y0, cur_y1 = seg_x0, seg_x1, seg_y0, seg_y1
        merged_lines.append((cur_x0, cur_x1, cur_y0, cur_y1))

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

        label_rect = pymupdf.Rect(
            max(0.0, x0 - lookback_x),
            max(0.0, y_top - line_height),
            x0,
            min(page.rect.y1, y_bot + label_y_pad),
        )
        label_text = page.get_text("text", clip=label_rect).strip().lower()
        is_signature = detect_signatures and any(kw in label_text for kw in sig_keywords)

        target_height = sig_height if is_signature else line_height
        rect = pymupdf.Rect(
            x0,
            y_top - target_height + y_offset,
            x1,
            y_top + y_offset,
        )
        rect = rect & page.rect
        if rect.is_empty or rect.width < min_width:
            continue

        if any(rect.intersects(u.rect) for u in underline_fields):
            continue

        if skip_non_empty and _region_has_content(page, rect, pad_x, pad_y):
            continue

        if is_signature:
            sig_counter += 1
            candidates.append(
                FieldCandidate(
                    page_index=page.number,
                    kind="signature",
                    name=f"{sig_prefix}_p{page_num}_n{sig_counter}",
                    rect=rect,
                    multiline=False,
                )
            )
        else:
            line_counter += 1
            candidates.append(
                FieldCandidate(
                    page_index=page.number,
                    kind="drawn_line",
                    name=f"{dline_prefix}_p{page_num}_n{line_counter}",
                    rect=rect,
                    multiline=False,
                )
            )

    return candidates


def detect_page_fields(
    page: pymupdf.Page,
    cfg: dict[str, Any],
) -> list[FieldCandidate]:
    table_fields, table_bboxes = detect_table_cells(page, cfg)
    underline_fields = detect_underlines(page, cfg, table_bboxes)
    drawn_line_fields = detect_drawn_lines(page, cfg, table_bboxes, underline_fields)
    checkbox_fields = detect_checkboxes(page, cfg)
    all_fields = table_fields + underline_fields + drawn_line_fields + checkbox_fields
    all_fields.sort(key=lambda item: (round(item.rect.y0, 1), round(item.rect.x0, 1)))
    return all_fields