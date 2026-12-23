import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pymupdf

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from config_loader import load_config
from processor import process_pdf, resolve_input_files


def _check_hygiene(
    pdf_path: Path,
    fields_by_page: dict[int, list[Any]],
) -> dict[str, int]:
    overlaps = 0
    duplicates = 0
    out_of_bounds = 0
    seen_names: set[str] = set()

    doc = pymupdf.open(pdf_path)
    try:
        for page_index, fields in fields_by_page.items():
            bounds = pymupdf.Rect(
                0.0,
                0.0,
                float(doc[page_index].cropbox.width),
                float(doc[page_index].cropbox.height),
            )
            for i, f1 in enumerate(fields):
                if f1.name in seen_names:
                    duplicates += 1
                seen_names.add(f1.name)
                if not bounds.contains(f1.rect):
                    clipped = f1.rect & bounds
                    if clipped.is_empty or abs(clipped.get_area() - f1.rect.get_area()) > 0.5:
                        out_of_bounds += 1
                for f2 in fields[i + 1 :]:
                    inter = f1.rect & f2.rect
                    if not inter.is_empty and inter.get_area() > 1.0:
                        overlaps += 1
    finally:
        doc.close()

    return {
        "overlaps": overlaps,
        "duplicate_names": duplicates,
        "out_of_bounds": out_of_bounds,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "config.toml")
    parser.add_argument("--json", dest="json_out", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    files = resolve_input_files(args.paths, cfg)
    if not files:
        print("Keine PDF-Dateien gefunden.")
        return 1

    rows: list[dict[str, Any]] = []
    has_hygiene_error = False
    base_dir = args.config.resolve().parent

    for pdf_path in files:
        res = process_pdf(
            pdf_path=pdf_path,
            cfg=cfg,
            output_arg=None,
            is_batch=False,
            dry_run=True,
            debug_pdf=False,
            base_dir=base_dir,
        )
        hygiene = _check_hygiene(pdf_path, res.fields_by_page)
        if any(hygiene.values()):
            has_hygiene_error = True

        semantic_counts: dict[str, int] = {}
        for fields in res.fields_by_page.values():
            for fld in fields:
                semantic_counts[fld.semantic_type] = semantic_counts.get(fld.semantic_type, 0) + 1

        row = {
            "file": pdf_path.name,
            "pages": res.page_count,
            "total_fields": res.total_fields,
            "counts": res.counts,
            "semantic_counts": semantic_counts,
            "scan_pages": res.scan_pages,
            "ocr_pages": res.ocr_pages,
            "timings_ms": {
                "open": round(res.open_ms, 2),
                "ocr": round(res.ocr_ms, 2),
                "scan_cv": round(res.scan_cv_ms, 2),
                "tables": round(res.tables_ms, 2),
                "lines": round(res.lines_ms, 2),
                "checkboxes": round(res.checkboxes_ms, 2),
                "resolve": round(res.resolve_ms, 2),
                "total": round(res.total_ms, 2),
            },
            "pages_per_sec": round(res.pages_per_sec, 2),
            "hygiene": hygiene,
            "warnings": res.warnings,
        }
        rows.append(row)

        print(
            f"{pdf_path.name}: pages={res.page_count} fields={res.total_fields} "
            f"counts={res.counts} sem={semantic_counts} "
            f"total={res.total_ms:.1f}ms ({res.pages_per_sec:.1f} p/s) "
            f"hygiene={hygiene}"
        )
        if res.warnings:
            print("  warnings:", " | ".join(dict.fromkeys(res.warnings)))

    if args.json_out is not None:
        args.json_out.write_text(
            json.dumps(rows, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return 1 if has_hygiene_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
