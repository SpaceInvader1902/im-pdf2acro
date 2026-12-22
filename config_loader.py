import sys
import tomllib
from pathlib import Path
from typing import Any

REQUIRED_SCHEMA: dict[str, tuple[str, ...]] = {
    "paths": (
        "default_output_suffix",
        "debug_output_suffix",
        "overwrite_output",
    ),
    "runtime": (
        "pause_on_exit",
    ),
    "gui": (
        "window_title",
        "window_width",
        "window_height",
        "default_debug_pdf",
        "default_overwrite_output",
        "default_initial_dir",
        "poll_interval_ms",
        "header_bg_color",
        "header_border_color",
        "icon_rel_path",
        "wordmark_rel_path",
        "app_user_model_id",
    ),
    "detection": (
        "detect_tables",
        "detect_underlines",
        "detect_checkboxes",
        "detect_drawn_lines",
        "detect_signature_fields",
        "detect_status_checkboxes",
        "table_vertical_strategy",
        "table_horizontal_strategy",
        "skip_header_row",
        "skip_non_empty_cells",
        "skip_non_empty_underlines",
        "skip_non_empty_drawn_lines",
        "exclude_header_keywords",
        "status_header_keywords",
        "status_checkbox_size",
        "min_cell_width",
        "min_cell_height",
        "underline_pattern",
        "underline_field_height",
        "underline_y_offset",
        "underline_min_width",
        "checkbox_chars",
        "checkbox_min_size",
        "checkbox_max_size",
        "checkbox_padding",
        "draw_line_max_thickness",
        "draw_line_y_tolerance",
        "draw_line_merge_tolerance",
        "draw_line_min_width",
        "draw_line_max_width",
        "draw_line_max_rgb",
        "draw_line_field_height",
        "draw_line_y_offset",
        "draw_line_label_lookback_x",
        "draw_line_label_y_pad",
        "signature_label_keywords",
        "signature_field_height",
    ),
    "field_style": (
        "font_name",
        "font_size",
        "multiline_min_height",
        "cell_padding_x",
        "cell_padding_y",
        "border_width",
        "text_color",
        "fill_color",
        "transparent_fill",
        "checkbox_font_name",
        "checkbox_font_size",
        "checkbox_border_width",
        "checkbox_border_color",
        "checkbox_fill_color",
        "checkbox_transparent_fill",
        "table_field_prefix",
        "line_field_prefix",
        "drawn_line_field_prefix",
        "checkbox_field_prefix",
        "signature_field_prefix",
    ),
    "debug": (
        "table_box_color",
        "line_box_color",
        "drawn_line_box_color",
        "checkbox_box_color",
        "signature_box_color",
        "box_line_width",
    ),
}


def get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.is_file():
        raise FileNotFoundError(f"Konfigurationsdatei nicht gefunden: {config_path}")

    with config_path.open("rb") as handle:
        data = tomllib.load(handle)

    for section, keys in REQUIRED_SCHEMA.items():
        if section not in data or not isinstance(data[section], dict):
            raise KeyError(f"Fehlender Konfigurationsbereich: [{section}]")
        for key in keys:
            if key not in data[section]:
                raise KeyError(f"Fehlender Konfigurationsschluessel: [{section}].{key}")

    return data