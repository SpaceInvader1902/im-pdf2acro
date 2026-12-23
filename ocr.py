import os
import re
from pathlib import Path
from typing import Any

import pymupdf


def count_native_chars(page: pymupdf.Page, textpage: pymupdf.TextPage) -> int:
    text = page.get_text("text", textpage=textpage)
    return len(re.sub(r"\s+", "", text))


def compute_image_coverage(
    page: pymupdf.Page,
    bounds: pymupdf.Rect,
) -> float:
    page_area = bounds.width * bounds.height
    if page_area <= 0.0:
        return 0.0

    covered = 0.0
    for info in page.get_image_info():
        bbox = info.get("bbox")
        if not bbox:
            continue
        clipped = pymupdf.Rect(bbox) & bounds
        if not clipped.is_empty and clipped.is_valid:
            covered += clipped.width * clipped.height
    return min(1.0, covered / page_area)


def is_scan_page(
    page: pymupdf.Page,
    textpage: pymupdf.TextPage,
    bounds: pymupdf.Rect,
    cfg: dict[str, Any],
) -> bool:
    ocr_cfg = cfg["ocr"]
    max_chars = int(ocr_cfg["scan_max_native_chars"])
    min_coverage = float(ocr_cfg["scan_min_image_coverage"])
    native_chars = count_native_chars(page, textpage)
    if native_chars > max_chars:
        return False
    return compute_image_coverage(page, bounds) >= min_coverage


def resolve_tessdata_dir(cfg: dict[str, Any]) -> str | None:
    configured = str(cfg["ocr"]["tessdata_dir"]).strip()
    if configured:
        path = Path(configured)
        if path.is_dir():
            return str(path)
        return None

    env_dir = os.getenv("TESSDATA_PREFIX", "").strip()
    if env_dir and Path(env_dir).is_dir():
        return env_dir

    if hasattr(pymupdf, "get_tessdata"):
        try:
            detected = pymupdf.get_tessdata()
        except Exception:
            detected = False
        if isinstance(detected, str) and Path(detected).is_dir():
            return detected

    return None


def filter_installed_languages(
    tessdata_dir: str,
    languages: str,
) -> tuple[str, list[str]]:
    base = Path(tessdata_dir)
    requested = [part.strip() for part in languages.split("+") if part.strip()]
    available: list[str] = []
    missing: list[str] = []
    for lang in requested:
        if (base / f"{lang}.traineddata").is_file():
            available.append(lang)
        else:
            missing.append(lang)
    return "+".join(available), missing


def run_ocr_if_needed(
    page: pymupdf.Page,
    base_textpage: pymupdf.TextPage,
    bounds: pymupdf.Rect,
    cfg: dict[str, Any],
) -> tuple[pymupdf.TextPage, bool, bool, list[str]]:
    ocr_cfg = cfg["ocr"]
    mode = str(ocr_cfg["enabled"]).strip().lower()
    detected_scan = is_scan_page(page, base_textpage, bounds, cfg)

    if mode in ("off", "false", "0"):
        return base_textpage, detected_scan, False, []

    if mode == "auto" and not detected_scan:
        return base_textpage, False, False, []

    warnings: list[str] = []
    tessdata_dir = resolve_tessdata_dir(cfg)
    if tessdata_dir is None:
        warnings.append(
            f"Seite {page.number + 1}: Scan erkannt, aber Tesseract tessdata wurde nicht gefunden."
        )
        return base_textpage, detected_scan, False, warnings

    requested_langs = str(ocr_cfg["languages"]).strip()
    active_langs, missing_langs = filter_installed_languages(tessdata_dir, requested_langs)
    if missing_langs:
        warnings.append(
            f"Seite {page.number + 1}: Fehlende OCR-Sprachdaten ({', '.join(missing_langs)}) in {tessdata_dir}."
        )
    if not active_langs:
        return base_textpage, detected_scan, False, warnings

    try:
        ocr_textpage = page.get_textpage_ocr(
            flags=pymupdf.TEXTFLAGS_TEXT,
            language=active_langs,
            dpi=int(ocr_cfg["dpi"]),
            full=bool(ocr_cfg["full_page_ocr"]),
            tessdata=tessdata_dir,
        )
        return ocr_textpage, detected_scan, True, warnings
    except Exception as exc:
        warnings.append(f"Seite {page.number + 1}: OCR fehlgeschlagen ({exc}).")
        return base_textpage, detected_scan, False, warnings
