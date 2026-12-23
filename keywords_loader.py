import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config_loader import get_app_dir

REQUIRED_LIST_KEYS: tuple[str, ...] = (
    "markers",
    "non_signature_words",
    "signature",
    "signature_ambiguous",
    "date",
    "location",
    "printed_name",
    "multiline_notes",
    "status_checkbox",
    "exclude_header",
)


@dataclass(frozen=True)
class KeywordPack:
    language: str
    markers: tuple[str, ...]
    non_signature_words: tuple[str, ...]
    signature: tuple[str, ...]
    signature_ambiguous: tuple[str, ...]
    date: tuple[str, ...]
    location: tuple[str, ...]
    printed_name: tuple[str, ...]
    multiline_notes: tuple[str, ...]
    status_checkbox: tuple[str, ...]
    exclude_header: tuple[str, ...]


def _normalize_tuple(values: list[Any]) -> tuple[str, ...]:
    seen: set[str] = set()
    items: list[str] = []
    for raw in values:
        text = str(raw).strip().lower()
        if text and text not in seen:
            seen.add(text)
            items.append(text)
    return tuple(items)


def load_keyword_packs(
    cfg: dict[str, Any],
    base_dir: Path | None = None,
) -> list[KeywordPack]:
    labels_cfg = cfg["labels"]
    root_dir = base_dir if base_dir is not None else get_app_dir()
    kw_dir = Path(str(labels_cfg["keywords_dir"]))
    if not kw_dir.is_absolute():
        kw_dir = root_dir / kw_dir

    if not kw_dir.is_dir():
        raise FileNotFoundError(f"Keyword-Ordner nicht gefunden: {kw_dir}")

    enabled_raw = [str(lang).strip().lower() for lang in labels_cfg["enabled_languages"]]
    enabled_set = {lang for lang in enabled_raw if lang}

    packs: list[KeywordPack] = []
    for path in sorted(kw_dir.glob("*.toml")):
        with path.open("rb") as handle:
            raw = tomllib.load(handle)

        lang = str(raw.get("language", path.stem)).strip().lower()
        if enabled_set and lang not in enabled_set:
            continue

        for key in REQUIRED_LIST_KEYS:
            if key not in raw or not isinstance(raw[key], list):
                raise KeyError(f"Fehlender Keyword-Schluessel '{key}' in {path}")

        packs.append(
            KeywordPack(
                language=lang,
                markers=_normalize_tuple(raw["markers"]),
                non_signature_words=_normalize_tuple(raw["non_signature_words"]),
                signature=_normalize_tuple(raw["signature"]),
                signature_ambiguous=_normalize_tuple(raw["signature_ambiguous"]),
                date=_normalize_tuple(raw["date"]),
                location=_normalize_tuple(raw["location"]),
                printed_name=_normalize_tuple(raw["printed_name"]),
                multiline_notes=_normalize_tuple(raw["multiline_notes"]),
                status_checkbox=_normalize_tuple(raw["status_checkbox"]),
                exclude_header=_normalize_tuple(raw["exclude_header"]),
            )
        )

    return packs
