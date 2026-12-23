from dataclasses import dataclass
from typing import Any

import pymupdf


@dataclass(frozen=True)
class FieldCandidate:
    page_index: int
    kind: str
    source: str
    semantic_type: str
    name: str
    label: str
    rect: pymupdf.Rect
    multiline: bool
    priority: int
    confidence: float


@dataclass(frozen=True)
class ScanGeometryResult:
    grid_lines: list[tuple[tuple[float, float], tuple[float, float]]]
    standalone_h_lines: list[pymupdf.Rect]
    checkbox_rects: list[pymupdf.Rect]
    binary_image: Any
    dpi: int
    warnings: list[str]


@dataclass(frozen=True)
class PageDetectionResult:
    fields: list[FieldCandidate]
    is_scan: bool
    used_ocr: bool
    used_scan_cv: bool
    ocr_ms: float
    scan_cv_ms: float
    tables_ms: float
    lines_ms: float
    checkboxes_ms: float
    resolve_ms: float
    warnings: list[str]


@dataclass(frozen=True)
class TextLineEntry:
    x0: float
    y0: float
    x1: float
    y1: float
    chars: tuple[tuple[str, float, float, float, float], ...]


@dataclass(frozen=True)
class PageTextIndex:
    rawdict: dict[str, Any]
    lines: tuple[TextLineEntry, ...]

    def extract_text(self, rect: pymupdf.Rect) -> str:
        if rect.is_empty or not rect.is_valid:
            return ""
        rx0, ry0, rx1, ry1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
        out_lines: list[str] = []
        for line in self.lines:
            if line.x1 < rx0 or line.x0 > rx1 or line.y1 < ry0 or line.y0 > ry1:
                continue
            buf: list[str] = []
            for ch, bx0, by0, bx1, by1 in line.chars:
                cx = (bx0 + bx1) * 0.5
                cy = (by0 + by1) * 0.5
                if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
                    buf.append(ch)
            if buf:
                joined = "".join(buf).strip()
                if joined:
                    out_lines.append(joined)
        return "\n".join(out_lines)

    def extract_lines(self, rect: pymupdf.Rect) -> list[tuple[str, pymupdf.Rect]]:
        if rect.is_empty or not rect.is_valid:
            return []
        rx0, ry0, rx1, ry1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
        results: list[tuple[str, pymupdf.Rect]] = []
        for line in self.lines:
            if line.x1 < rx0 or line.x0 > rx1 or line.y1 < ry0 or line.y0 > ry1:
                continue
            buf: list[str] = []
            lx0: float | None = None
            ly0: float | None = None
            lx1: float | None = None
            ly1: float | None = None
            for ch, bx0, by0, bx1, by1 in line.chars:
                cx = (bx0 + bx1) * 0.5
                cy = (by0 + by1) * 0.5
                if not (rx0 <= cx <= rx1 and ry0 <= cy <= ry1):
                    continue
                buf.append(ch)
                if ch.strip():
                    if lx0 is None or bx0 < lx0:
                        lx0 = bx0
                    if ly0 is None or by0 < ly0:
                        ly0 = by0
                    if lx1 is None or bx1 > lx1:
                        lx1 = bx1
                    if ly1 is None or by1 > ly1:
                        ly1 = by1
            if lx0 is None or ly0 is None or lx1 is None or ly1 is None:
                continue
            joined = "".join(buf).strip()
            if joined:
                results.append((joined, pymupdf.Rect(lx0, ly0, lx1, ly1)))
        return results

    def text_bbox(self, rect: pymupdf.Rect) -> pymupdf.Rect | None:
        if rect.is_empty or not rect.is_valid:
            return None
        rx0, ry0, rx1, ry1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
        ux0: float | None = None
        uy0: float | None = None
        ux1: float | None = None
        uy1: float | None = None
        for line in self.lines:
            if line.x1 < rx0 or line.x0 > rx1 or line.y1 < ry0 or line.y0 > ry1:
                continue
            for ch, bx0, by0, bx1, by1 in line.chars:
                if not ch.strip():
                    continue
                cx = (bx0 + bx1) * 0.5
                cy = (by0 + by1) * 0.5
                if not (rx0 <= cx <= rx1 and ry0 <= cy <= ry1):
                    continue
                if ux0 is None or bx0 < ux0:
                    ux0 = bx0
                if uy0 is None or by0 < uy0:
                    uy0 = by0
                if ux1 is None or bx1 > ux1:
                    ux1 = bx1
                if uy1 is None or by1 > uy1:
                    uy1 = by1
        if ux0 is None or uy0 is None or ux1 is None or uy1 is None:
            return None
        return pymupdf.Rect(ux0, uy0, ux1, uy1)
