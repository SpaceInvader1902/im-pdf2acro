import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

from detector import FieldCandidate, detect_page_fields
from form_builder import apply_fields, draw_debug_boxes
from signature_builder import SignatureFieldSpecInput, append_signature_fields


@dataclass(frozen=True)
class ProcessResult:
    source_path: Path
    target_path: Path | None
    debug_path: Path | None
    page_count: int
    total_fields: int
    counts: dict[str, int]
    fields_by_page: dict[int, list[FieldCandidate]]
    open_ms: float
    detect_ms: float
    build_ms: float
    save_ms: float
    sig_ms: float
    total_ms: float
    pages_per_sec: float


def resolve_input_files(input_paths: list[Path], cfg: dict[str, Any]) -> list[Path]:
    out_suffix = str(cfg["paths"]["default_output_suffix"])
    dbg_suffix = str(cfg["paths"]["debug_output_suffix"])

    files: list[Path] = []
    for input_path in input_paths:
        if input_path.is_file():
            files.append(input_path)
            continue

        if not input_path.is_dir():
            raise FileNotFoundError(f"Eingabepfad nicht gefunden: {input_path}")

        for candidate in sorted(input_path.glob("*.pdf")):
            if candidate.stem.endswith(out_suffix) or candidate.stem.endswith(dbg_suffix):
                continue
            files.append(candidate)

    return files


def resolve_target_path(
    pdf_path: Path,
    output_arg: Path | None,
    suffix: str,
    is_batch: bool,
) -> Path:
    default_name = f"{pdf_path.stem}{suffix}{pdf_path.suffix}"
    if output_arg is None:
        return pdf_path.with_name(default_name)

    if is_batch or output_arg.is_dir():
        output_arg.mkdir(parents=True, exist_ok=True)
        return output_arg / default_name

    output_arg.parent.mkdir(parents=True, exist_ok=True)
    return output_arg


def check_overwrite(target_path: Path, overwrite: bool) -> None:
    if target_path.exists() and not overwrite:
        raise FileExistsError(
            f"Zieldatei existiert bereits (Ueberschreiben deaktiviert): {target_path}"
        )


def process_pdf(
    pdf_path: Path,
    cfg: dict[str, Any],
    output_arg: Path | None,
    is_batch: bool,
    dry_run: bool,
    debug_pdf: bool,
    overwrite_override: bool | None = None,
) -> ProcessResult:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Eingabe-PDF nicht gefunden: {pdf_path}")

    overwrite = (
        bool(cfg["paths"]["overwrite_output"])
        if overwrite_override is None
        else bool(overwrite_override)
    )
    out_suffix = str(cfg["paths"]["default_output_suffix"])
    dbg_suffix = str(cfg["paths"]["debug_output_suffix"])

    target_path: Path | None = None
    debug_path: Path | None = None
    if not dry_run:
        target_path = resolve_target_path(pdf_path, output_arg, out_suffix, is_batch)
        if target_path.resolve() == pdf_path.resolve():
            raise ValueError("Zielpfad darf nicht mit der Eingabe-PDF identisch sein.")
        check_overwrite(target_path, overwrite)
        if debug_pdf:
            debug_path = target_path.with_name(
                f"{pdf_path.stem}{dbg_suffix}{pdf_path.suffix}"
            )
            if debug_path.resolve() == pdf_path.resolve():
                raise ValueError("Debug-Zielpfad darf nicht mit der Eingabe-PDF identisch sein.")
            check_overwrite(debug_path, overwrite)

    t_start = time.perf_counter()
    doc = pymupdf.open(pdf_path)
    t_open = time.perf_counter()

    fields_by_page: dict[int, list[FieldCandidate]] = {}
    page_heights: dict[int, float] = {}
    counts = {
        "table": 0,
        "underline": 0,
        "drawn_line": 0,
        "checkbox": 0,
        "signature": 0,
    }

    for page in doc:
        page_heights[page.number] = float(page.mediabox_size[1])
        page_fields = detect_page_fields(page, cfg)
        fields_by_page[page.number] = page_fields
        for item in page_fields:
            counts[item.kind] = counts.get(item.kind, 0) + 1

    t_detect = time.perf_counter()
    page_count = len(doc)

    if dry_run or target_path is None:
        doc.close()
        total_s = max(t_detect - t_start, 1e-6)
        return ProcessResult(
            source_path=pdf_path,
            target_path=None,
            debug_path=None,
            page_count=page_count,
            total_fields=sum(counts.values()),
            counts=counts,
            fields_by_page=fields_by_page,
            open_ms=(t_open - t_start) * 1000.0,
            detect_ms=(t_detect - t_open) * 1000.0,
            build_ms=0.0,
            save_ms=0.0,
            sig_ms=0.0,
            total_ms=(t_detect - t_start) * 1000.0,
            pages_per_sec=page_count / total_s,
        )

    written_widgets = apply_fields(doc, fields_by_page, cfg)
    t_build = time.perf_counter()

    doc.save(target_path, garbage=4, deflate=True)
    doc.close()
    t_save = time.perf_counter()

    sig_specs: list[SignatureFieldSpecInput] = []
    for page_index, fields in fields_by_page.items():
        bottom_y = page_heights[page_index]
        for item in fields:
            if item.kind != "signature":
                continue
            r = item.rect
            sig_specs.append(
                SignatureFieldSpecInput(
                    page_index=page_index,
                    name=item.name,
                    box=(r.x0, bottom_y - r.y1, r.x1, bottom_y - r.y0),
                )
            )

    written_sigs = append_signature_fields(target_path, sig_specs)
    t_sig = time.perf_counter()

    if debug_path is not None:
        dbg_doc = pymupdf.open(pdf_path)
        draw_debug_boxes(dbg_doc, fields_by_page, cfg)
        dbg_doc.save(debug_path, garbage=4, deflate=True)
        dbg_doc.close()

    total_s = max(t_sig - t_start, 1e-6)
    return ProcessResult(
        source_path=pdf_path,
        target_path=target_path,
        debug_path=debug_path,
        page_count=page_count,
        total_fields=written_widgets + written_sigs,
        counts=counts,
        fields_by_page=fields_by_page,
        open_ms=(t_open - t_start) * 1000.0,
        detect_ms=(t_detect - t_open) * 1000.0,
        build_ms=(t_build - t_detect) * 1000.0,
        save_ms=(t_save - t_build) * 1000.0,
        sig_ms=(t_sig - t_save) * 1000.0,
        total_ms=(t_sig - t_start) * 1000.0,
        pages_per_sec=page_count / total_s,
    )