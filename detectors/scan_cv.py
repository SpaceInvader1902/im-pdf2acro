from typing import Any

import pymupdf

from models import ScanGeometryResult


def detect_scan_geometry(
    page: pymupdf.Page,
    bounds: pymupdf.Rect,
    cfg: dict[str, Any],
    is_scan: bool,
) -> ScanGeometryResult | None:
    scan_cfg = cfg["scan_detection"]
    mode = str(scan_cfg["enabled"]).strip().lower()
    if mode in ("off", "false", "0"):
        return None
    if mode == "auto" and not is_scan:
        return None

    try:
        import cv2
        import numpy as np
    except ImportError:
        return ScanGeometryResult(
            grid_lines=[],
            standalone_h_lines=[],
            checkbox_rects=[],
            binary_image=None,
            dpi=int(scan_cfg["dpi"]),
            warnings=[
                f"Seite {page.number + 1}: OpenCV (opencv-python-headless) nicht installiert; A2-Scan-Geometrie uebersprungen."
            ],
        )

    dpi = int(scan_cfg["dpi"])
    block_size = max(3, int(scan_cfg["adaptive_block_size"]))
    if block_size % 2 == 0:
        block_size += 1
    adaptive_c = float(scan_cfg["adaptive_c"])
    h_div = max(1, int(scan_cfg["horizontal_kernel_divisor"]))
    v_div = max(1, int(scan_cfg["vertical_kernel_divisor"]))
    min_kernel = max(3, int(scan_cfg["min_kernel_size"]))
    dilate_iters = max(0, int(scan_cfg["line_dilate_iterations"]))
    min_len_pt = float(scan_cfg["min_line_length_pt"])
    max_len_pt = float(scan_cfg["max_line_length_pt"])
    max_thick_px = int(scan_cfg["max_line_thickness_px"])
    cb_min_pt = float(scan_cfg["checkbox_min_size_pt"])
    cb_max_pt = float(scan_cfg["checkbox_max_size_pt"])
    cb_max_aspect = float(scan_cfg["checkbox_max_aspect_ratio"])
    cb_min_rect = float(scan_cfg["checkbox_min_rectangularity"])
    cb_eps = float(scan_cfg["checkbox_approx_epsilon"])
    cb_max_ink = float(scan_cfg["checkbox_max_inner_ink_ratio"])
    cb_inset_px = max(1, int(scan_cfg["checkbox_border_inset_px"]))

    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        adaptive_c,
    )

    img_h, img_w = binary.shape
    h_kernel_len = max(min_kernel, img_w // h_div)
    v_kernel_len = max(min_kernel, img_h // v_div)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_kernel_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_kernel_len))

    h_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
    v_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
    if dilate_iters > 0:
        h_mask = cv2.dilate(h_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)), iterations=dilate_iters)
        v_mask = cv2.dilate(v_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=dilate_iters)

    scale = 72.0 / float(dpi)
    derot = page.derotation_matrix

    grid_lines: list[tuple[tuple[float, float], tuple[float, float]]] = []
    standalone_h_lines: list[pymupdf.Rect] = []

    h_contours, _ = cv2.findContours(h_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in h_contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if h > max_thick_px:
            continue
        p1 = pymupdf.Point(x * scale, (y + h / 2.0) * scale) * derot
        p2 = pymupdf.Point((x + w) * scale, (y + h / 2.0) * scale) * derot
        length = abs(p2.x - p1.x) + abs(p2.y - p1.y)
        if length < min_len_pt or length > max_len_pt:
            continue
        grid_lines.append(((p1.x, p1.y), (p2.x, p2.y)))
        if abs(p2.y - p1.y) <= abs(p2.x - p1.x):
            thick_pt = max(0.5, h * scale)
            rect = pymupdf.Rect(
                min(p1.x, p2.x),
                min(p1.y, p2.y) - thick_pt / 2.0,
                max(p1.x, p2.x),
                max(p1.y, p2.y) + thick_pt / 2.0,
            ) & bounds
            if not rect.is_empty and rect.is_valid:
                standalone_h_lines.append(rect)

    v_contours, _ = cv2.findContours(v_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in v_contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > max_thick_px:
            continue
        p1 = pymupdf.Point((x + w / 2.0) * scale, y * scale) * derot
        p2 = pymupdf.Point((x + w / 2.0) * scale, (y + h) * scale) * derot
        length = abs(p2.x - p1.x) + abs(p2.y - p1.y)
        if length < min_len_pt:
            continue
        grid_lines.append(((p1.x, p1.y), (p2.x, p2.y)))

    checkbox_rects: list[pymupdf.Rect] = []
    all_contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in all_contours:
        x, y, w, h = cv2.boundingRect(cnt)
        w_pt = w * scale
        h_pt = h * scale
        if not (cb_min_pt <= w_pt <= cb_max_pt and cb_min_pt <= h_pt <= cb_max_pt):
            continue
        aspect = max(w, h) / max(min(w, h), 1)
        if aspect > cb_max_aspect:
            continue
        bbox_area = float(w * h)
        if bbox_area <= 0.0:
            continue
        if (cv2.contourArea(cnt) / bbox_area) < cb_min_rect:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, cb_eps * peri, True)
        if len(approx) != 4:
            continue
        if w <= (cb_inset_px * 2) or h <= (cb_inset_px * 2):
            continue
        inner = binary[y + cb_inset_px : y + h - cb_inset_px, x + cb_inset_px : x + w - cb_inset_px]
        if inner.size == 0:
            continue
        ink_ratio = float(np.count_nonzero(inner)) / float(inner.size)
        if ink_ratio > cb_max_ink:
            continue
        rect = (pymupdf.Rect(x * scale, y * scale, (x + w) * scale, (y + h) * scale) * derot).normalize() & bounds
        if not rect.is_empty and rect.is_valid:
            checkbox_rects.append(rect)

    return ScanGeometryResult(
        grid_lines=grid_lines,
        standalone_h_lines=standalone_h_lines,
        checkbox_rects=checkbox_rects,
        binary_image=binary,
        dpi=dpi,
        warnings=[],
    )


def scan_region_has_ink(
    scan_result: ScanGeometryResult,
    page: pymupdf.Page,
    pdf_rect: pymupdf.Rect,
    scan_cfg: dict[str, Any],
) -> bool:
    if scan_result.binary_image is None:
        return False
    import cv2
    import numpy as np

    threshold_ratio = float(scan_cfg["non_empty_ink_ratio"])
    inset_px = max(0, int(scan_cfg["non_empty_inset_px"]))
    min_components = max(1, int(scan_cfg["non_empty_min_components"]))
    min_area_px = max(1, int(scan_cfg["non_empty_min_component_area_px"]))
    border_span_ratio = float(scan_cfg["non_empty_border_span_ratio"])
    max_line_thick_px = int(scan_cfg["max_line_thickness_px"])

    scale = float(scan_result.dpi) / 72.0
    vis_rect = (pdf_rect * page.rotation_matrix).normalize()
    img_h, img_w = scan_result.binary_image.shape
    x0 = max(0, int(vis_rect.x0 * scale))
    y0 = max(0, int(vis_rect.y0 * scale))
    x1 = min(img_w, int(vis_rect.x1 * scale))
    y1 = min(img_h, int(vis_rect.y1 * scale))
    if inset_px > 0 and (x1 - x0) > (inset_px * 2) and (y1 - y0) > (inset_px * 2):
        x0 += inset_px
        y0 += inset_px
        x1 -= inset_px
        y1 -= inset_px
    if x1 <= x0 or y1 <= y0:
        return False

    roi = scan_result.binary_image[y0:y1, x0:x1]
    if roi.size == 0:
        return False

    nonzero = int(np.count_nonzero(roi))
    if nonzero == 0:
        return False
    if (float(nonzero) / float(roi.size)) >= threshold_ratio:
        return True

    roi_h, roi_w = roi.shape
    max_h_span = roi_w * border_span_ratio
    max_v_span = roi_h * border_span_ratio
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)
    valid_components = 0
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        comp_w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        comp_h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        is_h_border = comp_w >= max_h_span and comp_h <= max_line_thick_px
        is_v_border = comp_h >= max_v_span and comp_w <= max_line_thick_px
        if is_h_border or is_v_border:
            continue
        valid_components += 1
        if valid_components >= min_components:
            return True
    return False
