import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import pymupdf

from keywords_loader import KeywordPack
from models import PageTextIndex, TextLineEntry


@dataclass(frozen=True)
class ActiveKeywords:
    signature: tuple[str, ...]
    date: tuple[str, ...]
    location: tuple[str, ...]
    printed_name: tuple[str, ...]
    multiline_notes: tuple[str, ...]
    status_checkbox: tuple[str, ...]
    exclude_header: tuple[str, ...]
    detected_languages: tuple[str, ...]


@lru_cache(maxsize=512)
def _compile_keyword_pattern(keyword: str) -> re.Pattern[str] | None:
    if any(ch.isspace() for ch in keyword) or "/" in keyword or "'" in keyword or "." in keyword:
        return None
    return re.compile(rf"(?<!\w){re.escape(keyword)}(?!\w)", re.UNICODE)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def matches_any(text: str, keywords: tuple[str, ...] | list[str]) -> bool:
    if not text or not keywords:
        return False
    norm = normalize_text(text)
    if not norm:
        return False
    for kw in keywords:
        pattern = _compile_keyword_pattern(kw)
        if pattern is None:
            if kw in norm:
                return True
        elif pattern.search(norm) is not None:
            return True
    return False


def _merge_unique(groups: list[tuple[str, ...]]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for group in groups:
        for item in group:
            if item not in seen:
                seen.add(item)
                result.append(item)
    return tuple(result)


def build_active_keywords(
    packs: list[KeywordPack],
    page_text: str,
    cfg: dict[str, Any],
) -> ActiveKeywords:
    labels_cfg = cfg["labels"]
    auto_detect = bool(labels_cfg["auto_detect_language"])
    norm_page = normalize_text(page_text)

    scores: dict[str, int] = {}
    for pack in packs:
        score = 0
        for marker in pack.markers:
            pattern = _compile_keyword_pattern(marker)
            if pattern is None:
                if marker in norm_page:
                    score += 1
            elif pattern.search(norm_page) is not None:
                score += 1
        scores[pack.language] = score

    detected = tuple(
        sorted(
            (lang for lang, sc in scores.items() if sc > 0),
            key=lambda lang: scores[lang],
            reverse=True,
        )
    )

    sig_groups = [p.signature for p in packs]
    for pack in packs:
        if not pack.signature_ambiguous:
            continue
        if len(packs) == 1:
            sig_groups.append(pack.signature_ambiguous)
            continue
        if not auto_detect:
            continue
        pack_score = scores.get(pack.language, 0)
        if pack_score <= 0:
            continue
        allowed_words: list[str] = []
        for word in pack.signature_ambiguous:
            blocker_score = max(
                (scores.get(other.language, 0) for other in packs if word in other.non_signature_words),
                default=0,
            )
            if pack_score > blocker_score:
                allowed_words.append(word)
        if allowed_words:
            sig_groups.append(tuple(allowed_words))

    extra_exclude = tuple(
        str(k).strip().lower() for k in cfg["detection"]["exclude_header_keywords"] if str(k).strip()
    )

    return ActiveKeywords(
        signature=_merge_unique(sig_groups),
        date=_merge_unique([p.date for p in packs]),
        location=_merge_unique([p.location for p in packs]),
        printed_name=_merge_unique([p.printed_name for p in packs]),
        multiline_notes=_merge_unique([p.multiline_notes for p in packs]),
        status_checkbox=_merge_unique([p.status_checkbox for p in packs]),
        exclude_header=_merge_unique([p.exclude_header for p in packs] + [extra_exclude]),
        detected_languages=detected,
    )


def classify_label(
    label_text: str,
    active_kw: ActiveKeywords,
    detect_signatures: bool,
) -> str:
    norm = normalize_text(label_text)
    if not norm:
        return "text"
    if detect_signatures and matches_any(norm, active_kw.signature):
        return "signature"
    has_date = matches_any(norm, active_kw.date)
    has_loc = matches_any(norm, active_kw.location)
    if has_loc and has_date:
        return "location_date"
    if has_date:
        return "date"
    if matches_any(norm, active_kw.printed_name):
        return "printed_name"
    if matches_any(norm, active_kw.multiline_notes):
        return "notes"
    if has_loc:
        return "location"
    return "text"


def build_page_text_index(
    page: pymupdf.Page,
    textpage: pymupdf.TextPage,
) -> PageTextIndex:
    rawdict = page.get_text("rawdict", textpage=textpage)
    lines: list[TextLineEntry] = []
    for block in rawdict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            char_entries: list[tuple[str, float, float, float, float]] = []
            lx0: float | None = None
            ly0: float | None = None
            lx1: float | None = None
            ly1: float | None = None
            for span in line.get("spans", []):
                for ch in span.get("chars", []):
                    bbox = ch.get("bbox")
                    if not bbox:
                        continue
                    bx0, by0, bx1, by1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                    char_entries.append((str(ch.get("c", "")), bx0, by0, bx1, by1))
                    if lx0 is None or bx0 < lx0:
                        lx0 = bx0
                    if ly0 is None or by0 < ly0:
                        ly0 = by0
                    if lx1 is None or bx1 > lx1:
                        lx1 = bx1
                    if ly1 is None or by1 > ly1:
                        ly1 = by1
            if not char_entries or lx0 is None or ly0 is None or lx1 is None or ly1 is None:
                continue
            lines.append(TextLineEntry(lx0, ly0, lx1, ly1, tuple(char_entries)))
    return PageTextIndex(rawdict=rawdict, lines=tuple(lines))


def _extract_lines_in_rect(
    text_index: PageTextIndex,
    clip_rect: pymupdf.Rect,
) -> list[tuple[str, pymupdf.Rect]]:
    lines: list[tuple[str, pymupdf.Rect]] = []
    for text, bbox in text_index.extract_lines(clip_rect):
        cleaned = re.sub(r"[_\.…]+", " ", text)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            continue
        lines.append((cleaned, bbox))
    return lines


def find_best_label_for_rect(
    text_index: PageTextIndex,
    target_rect: pymupdf.Rect,
    bounds: pymupdf.Rect,
    cfg: dict[str, Any],
    active_kw: ActiveKeywords,
) -> tuple[str, str, str, pymupdf.Rect | None]:
    labels_cfg = cfg["labels"]
    detect_signatures = bool(cfg["detection"]["detect_signature_fields"])

    lookback_left_x = float(labels_cfg["lookback_left_x"])
    left_y_pad = float(labels_cfg["lookback_left_y_pad"])
    look_below_y = float(labels_cfg["look_below_y"])
    below_x_pad = float(labels_cfg["look_below_x_pad"])
    look_above_y = float(labels_cfg["look_above_y"])
    above_x_pad = float(labels_cfg["look_above_x_pad"])

    left_rect = (
        pymupdf.Rect(
            target_rect.x0 - lookback_left_x,
            target_rect.y0 - left_y_pad,
            target_rect.x0,
            target_rect.y1 + left_y_pad,
        )
        & bounds
    )
    below_rect = (
        pymupdf.Rect(
            target_rect.x0 - below_x_pad,
            target_rect.y1,
            target_rect.x1 + below_x_pad,
            target_rect.y1 + look_below_y,
        )
        & bounds
    )
    above_rect = (
        pymupdf.Rect(
            target_rect.x0 - above_x_pad,
            target_rect.y0 - look_above_y,
            target_rect.x1 + above_x_pad,
            target_rect.y0,
        )
        & bounds
    )

    candidates: list[tuple[int, float, str, str, str, pymupdf.Rect]] = []

    left_lines = _extract_lines_in_rect(text_index, left_rect)
    if left_lines:
        left_lines.sort(key=lambda item: item[1].x1, reverse=True)
        txt, lrect = left_lines[0]
        sem = classify_label(txt, active_kw, detect_signatures)
        dist = max(0.0, target_rect.x0 - lrect.x1)
        score = 100 if sem != "text" else 40
        if txt.endswith(":"):
            score += 15
        candidates.append((score, -dist, txt, sem, "left", lrect))

    below_lines = _extract_lines_in_rect(text_index, below_rect)
    if below_lines:
        below_lines.sort(key=lambda item: item[1].y0)
        txt, brect = below_lines[0]
        sem = classify_label(txt, active_kw, detect_signatures)
        dist = max(0.0, brect.y0 - target_rect.y1)
        score = 110 if sem != "text" else 25
        candidates.append((score, -dist, txt, sem, "below", brect))

    above_lines = _extract_lines_in_rect(text_index, above_rect)
    if above_lines:
        above_lines.sort(key=lambda item: item[1].y1, reverse=True)
        txt, arect = above_lines[0]
        sem = classify_label(txt, active_kw, detect_signatures)
        dist = max(0.0, target_rect.y0 - arect.y1)
        score = 95 if sem != "text" else 30
        candidates.append((score, -dist, txt, sem, "above", arect))

    if not candidates:
        return "", "text", "none", None

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, best_text, best_sem, best_dir, best_rect = candidates[0]
    return best_text, best_sem, best_dir, best_rect


def region_has_content(
    text_index: PageTextIndex,
    rect: pymupdf.Rect,
    pad_x: float,
    pad_y: float,
    placeholder_regex: re.Pattern[str],
) -> bool:
    inset_x = pad_x if rect.width > (pad_x * 2.0) else 0.0
    inset_y = pad_y if rect.height > (pad_y * 2.0) else 0.0
    check_rect = pymupdf.Rect(
        rect.x0 + inset_x,
        rect.y0 + inset_y,
        rect.x1 - inset_x,
        rect.y1 - inset_y,
    )
    if check_rect.is_empty or not check_rect.is_valid:
        return False
    region_text = text_index.extract_text(check_rect)
    cleaned = placeholder_regex.sub("", region_text)
    return bool(cleaned)


def compute_text_bbox(
    text_index: PageTextIndex,
    rect: pymupdf.Rect,
) -> pymupdf.Rect | None:
    return text_index.text_bbox(rect)


def sanitize_field_name(
    prefix: str,
    page_num: int,
    label: str,
    counter: int,
    max_len: int,
) -> str:
    clean_prefix = re.sub(r"[^a-zA-Z0-9_]+", "_", prefix).strip("_") or "fld"
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", label.lower()).strip("_")
    base = f"{clean_prefix}_p{page_num}_{counter}"
    if slug:
        candidate = f"{base}_{slug}"
    else:
        candidate = base
    return candidate[:max_len].rstrip("_")


def get_priority_rank(cfg: dict[str, Any], key: str) -> int:
    order = [str(item) for item in cfg["resolver"]["priority_order"]]
    try:
        return order.index(key)
    except ValueError:
        return len(order)


def color_luminance(color: Any) -> float | None:
    if not color:
        return None
    length = len(color)
    if length == 1:
        return float(color[0])
    if length == 3:
        r, g, b = float(color[0]), float(color[1]), float(color[2])
        return max(r, g, b)
    if length == 4:
        c, m, y, k = float(color[0]), float(color[1]), float(color[2]), float(color[3])
        r = (1.0 - c) * (1.0 - k)
        g = (1.0 - m) * (1.0 - k)
        b = (1.0 - y) * (1.0 - k)
        return max(r, g, b)
    return None


def color_min_channel(color: Any) -> float | None:
    if not color:
        return None
    length = len(color)
    if length == 1:
        return float(color[0])
    if length == 3:
        return min(float(color[0]), float(color[1]), float(color[2]))
    if length == 4:
        c, m, y, k = float(color[0]), float(color[1]), float(color[2]), float(color[3])
        r = (1.0 - c) * (1.0 - k)
        g = (1.0 - m) * (1.0 - k)
        b = (1.0 - y) * (1.0 - k)
        return min(r, g, b)
    return None


def extract_closed_rect_from_lines(
    items: list[Any],
    tolerance: float,
) -> pymupdf.Rect | None:
    if len(items) != 4:
        return None
    xs: list[float] = []
    ys: list[float] = []
    h_ys: list[float] = []
    v_xs: list[float] = []
    for item in items:
        if item[0] != "l":
            return None
        p1, p2 = item[1], item[2]
        x1, y1 = float(p1[0]), float(p1[1])
        x2, y2 = float(p2[0]), float(p2[1])
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        if dy <= tolerance and dx > tolerance:
            h_ys.append((y1 + y2) / 2.0)
        elif dx <= tolerance and dy > tolerance:
            v_xs.append((x1 + x2) / 2.0)
        else:
            return None
        xs.extend((x1, x2))
        ys.extend((y1, y2))

    if len(h_ys) != 2 or len(v_xs) != 2:
        return None
    rect = pymupdf.Rect(min(xs), min(ys), max(xs), max(ys))
    if rect.width <= tolerance or rect.height <= tolerance:
        return None
    return rect
