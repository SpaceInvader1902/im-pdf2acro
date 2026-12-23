from typing import Any

import pymupdf

from models import FieldCandidate


def add_text_field(
    page: pymupdf.Page,
    field: FieldCandidate,
    cfg: dict[str, Any],
) -> None:
    style = cfg["field_style"]

    widget = pymupdf.Widget()
    widget.field_name = field.name
    if field.label:
        widget.field_label = field.label
    widget.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
    widget.rect = field.rect
    widget.text_font = str(style["font_name"])
    widget.text_fontsize = float(style["font_size"])
    widget.border_width = float(style["border_width"])
    widget.border_color = None
    widget.text_color = tuple(float(c) for c in style["text_color"])
    widget.fill_color = (
        None
        if bool(style["transparent_fill"])
        else tuple(float(c) for c in style["fill_color"])
    )
    widget.field_flags = pymupdf.PDF_TX_FIELD_IS_MULTILINE if field.multiline else 0

    page.add_widget(widget)


def add_checkbox_field(
    page: pymupdf.Page,
    field: FieldCandidate,
    cfg: dict[str, Any],
) -> None:
    style = cfg["field_style"]

    widget = pymupdf.Widget()
    widget.field_name = field.name
    if field.label:
        widget.field_label = field.label
    widget.field_type = pymupdf.PDF_WIDGET_TYPE_CHECKBOX
    widget.rect = field.rect
    widget.text_font = str(style["checkbox_font_name"])
    widget.text_fontsize = float(style["checkbox_font_size"])
    widget.border_width = float(style["checkbox_border_width"])
    widget.border_color = tuple(float(c) for c in style["checkbox_border_color"])
    widget.text_color = tuple(float(c) for c in style["text_color"])
    widget.fill_color = (
        None
        if bool(style["checkbox_transparent_fill"])
        else tuple(float(c) for c in style["checkbox_fill_color"])
    )

    page.add_widget(widget)


def apply_fields(
    doc: pymupdf.Document,
    fields_by_page: dict[int, list[FieldCandidate]],
    cfg: dict[str, Any],
) -> int:
    count = 0
    for page_index, fields in fields_by_page.items():
        page = doc[page_index]
        for field in fields:
            if field.kind == "signature":
                continue
            if field.kind == "checkbox":
                add_checkbox_field(page, field, cfg)
            else:
                add_text_field(page, field, cfg)
            count += 1
    return count


def draw_debug_boxes(
    doc: pymupdf.Document,
    fields_by_page: dict[int, list[FieldCandidate]],
    cfg: dict[str, Any],
) -> None:
    debug_cfg = cfg["debug"]
    color_map = {
        "table": tuple(float(c) for c in debug_cfg["table_box_color"]),
        "underline": tuple(float(c) for c in debug_cfg["line_box_color"]),
        "drawn_line": tuple(float(c) for c in debug_cfg["drawn_line_box_color"]),
        "box": tuple(float(c) for c in debug_cfg["box_box_color"]),
        "scan_line": tuple(float(c) for c in debug_cfg["scan_line_box_color"]),
        "checkbox": tuple(float(c) for c in debug_cfg["checkbox_box_color"]),
        "signature": tuple(float(c) for c in debug_cfg["signature_box_color"]),
    }
    width = float(debug_cfg["box_line_width"])
    draw_labels = bool(debug_cfg["draw_labels"])
    label_font_size = float(debug_cfg["label_font_size"])

    for page_index, fields in fields_by_page.items():
        page = doc[page_index]
        for field in fields:
            color = color_map.get(field.kind, color_map["table"])
            page.draw_rect(field.rect, color=color, width=width)
            if draw_labels:
                tag = f"{field.source}:{field.semantic_type}"
                text_pt = pymupdf.Point(field.rect.x0, max(label_font_size, field.rect.y0 - 1.0))
                page.insert_text(text_pt, tag, fontsize=label_font_size, color=color)
