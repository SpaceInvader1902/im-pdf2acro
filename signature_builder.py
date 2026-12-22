from dataclasses import dataclass
from pathlib import Path

from pyhanko.pdf_utils.incremental_writer import IncrementalPdfFileWriter
from pyhanko.sign.fields import SigFieldSpec, append_signature_field


@dataclass(frozen=True)
class SignatureFieldSpecInput:
    page_index: int
    name: str
    box: tuple[float, float, float, float]


def append_signature_fields(
    pdf_path: Path,
    specs: list[SignatureFieldSpecInput],
) -> int:
    if not specs:
        return 0

    with pdf_path.open("rb+") as handle:
        writer = IncrementalPdfFileWriter(handle)
        for spec in specs:
            safe_name = spec.name.replace(".", "_")
            append_signature_field(
                writer,
                SigFieldSpec(
                    sig_field_name=safe_name,
                    on_page=spec.page_index,
                    box=spec.box,
                ),
            )
        writer.write_in_place()

    return len(specs)