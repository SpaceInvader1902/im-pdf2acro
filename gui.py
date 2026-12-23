import ctypes
import os
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

from config_loader import get_app_dir, load_config
from processor import ProcessResult, process_pdf


def _show_fatal_error(title: str, message: str) -> None:
    root = tk.Tk()
    root.withdraw()
    messagebox.showerror(title, message)
    root.destroy()


def _set_windows_app_id(app_id: str) -> None:
    if os.name != "nt" or not app_id:
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:
        pass


def _format_summary(result: ProcessResult) -> str:
    c = result.counts
    text = (
        f"Fertig: {result.page_count} Seiten, {result.total_fields} Felder "
        f"(Tabellen={c['table']}, Boxen={c['box']}, Unterstriche={c['underline']}, "
        f"Linien={c['drawn_line']}, Scan-Linien={c['scan_line']}, "
        f"Checkboxen={c['checkbox']}, Signaturen={c['signature']}) | "
        f"Scans={result.scan_pages}, OCR={result.ocr_pages} | "
        f"open={result.open_ms:.1f}ms, detect={result.detect_ms:.1f}ms, "
        f"build={result.build_ms:.1f}ms, save={result.save_ms:.1f}ms, "
        f"sig={result.sig_ms:.1f}ms, total={result.total_ms:.1f}ms "
        f"({result.pages_per_sec:.1f} Seiten/s)"
    )
    if result.warnings:
        unique_warnings = list(dict.fromkeys(result.warnings))
        text += "\nHinweise: " + " | ".join(unique_warnings)
    return text


class Pdf2AcroApp:
    def __init__(self, root: tk.Tk, cfg: dict[str, Any], app_dir: Path) -> None:
        self.root = root
        self.cfg = cfg
        self.app_dir = app_dir
        self.gui_cfg = cfg["gui"]
        self.result_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.last_output_dir: Path | None = None
        self.is_running = False
        self.wordmark_img: tk.PhotoImage | None = None

        width = int(self.gui_cfg["window_width"])
        height = int(self.gui_cfg["window_height"])
        self.poll_ms = int(self.gui_cfg["poll_interval_ms"])

        self.root.title(str(self.gui_cfg["window_title"]))
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(width, height)

        self._apply_window_icon()

        self.input_var = tk.StringVar(value="")
        self.output_var = tk.StringVar(value="")
        self.debug_var = tk.BooleanVar(value=bool(self.gui_cfg["default_debug_pdf"]))
        self.overwrite_var = tk.BooleanVar(
            value=bool(self.gui_cfg["default_overwrite_output"])
        )
        self.status_var = tk.StringVar(value="Bereit.")

        self._build_ui(width)

    def _apply_window_icon(self) -> None:
        icon_path = self.app_dir / str(self.gui_cfg["icon_rel_path"])
        if not icon_path.is_file():
            return
        try:
            self.root.iconbitmap(default=str(icon_path))
        except Exception:
            pass

    def _build_header(self) -> None:
        header_bg = str(self.gui_cfg["header_bg_color"])
        border_color = str(self.gui_cfg["header_border_color"])

        header = tk.Frame(self.root, bg=header_bg, padx=16, pady=12)
        header.pack(fill=tk.X)

        wordmark_path = self.app_dir / str(self.gui_cfg["wordmark_rel_path"])
        if wordmark_path.is_file():
            try:
                self.wordmark_img = tk.PhotoImage(file=str(wordmark_path))
                tk.Label(
                    header,
                    image=self.wordmark_img,
                    bg=header_bg,
                    bd=0,
                    highlightthickness=0,
                ).pack(side=tk.LEFT)
            except Exception:
                self.wordmark_img = None

        if self.wordmark_img is None:
            tk.Label(
                header,
                text=str(self.gui_cfg["window_title"]),
                bg=header_bg,
                font=("Segoe UI", 16, "bold"),
            ).pack(side=tk.LEFT)

        tk.Frame(self.root, height=1, bg=border_color).pack(fill=tk.X)

    def _build_ui(self, width: int) -> None:
        self._build_header()

        frame = ttk.Frame(self.root, padding=16)
        frame.pack(fill=tk.BOTH, expand=True)
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="Eingabe-PDF:").grid(row=0, column=0, sticky="w", pady=(0, 8))
        ttk.Entry(frame, textvariable=self.input_var).grid(
            row=0, column=1, sticky="ew", padx=8, pady=(0, 8)
        )
        self.browse_in_btn = ttk.Button(
            frame, text="Durchsuchen...", command=self._on_browse_input
        )
        self.browse_in_btn.grid(row=0, column=2, sticky="ew", pady=(0, 8))

        ttk.Label(frame, text="Export-PDF:").grid(row=1, column=0, sticky="w", pady=(0, 12))
        ttk.Entry(frame, textvariable=self.output_var).grid(
            row=1, column=1, sticky="ew", padx=8, pady=(0, 12)
        )
        self.browse_out_btn = ttk.Button(
            frame, text="Speichern unter...", command=self._on_browse_output
        )
        self.browse_out_btn.grid(row=1, column=2, sticky="ew", pady=(0, 12))

        options_frame = ttk.Frame(frame)
        options_frame.grid(row=2, column=0, columnspan=3, sticky="w", pady=(0, 14))
        ttk.Checkbutton(
            options_frame, text="Debug-PDF erzeugen", variable=self.debug_var
        ).pack(side=tk.LEFT, padx=(0, 20))
        ttk.Checkbutton(
            options_frame,
            text="Bestehende Datei ueberschreiben",
            variable=self.overwrite_var,
        ).pack(side=tk.LEFT)

        actions_frame = ttk.Frame(frame)
        actions_frame.grid(row=3, column=0, columnspan=3, sticky="w", pady=(0, 12))
        self.start_btn = ttk.Button(
            actions_frame, text="Start", command=self._on_start
        )
        self.start_btn.pack(side=tk.LEFT, padx=(0, 10))
        self.open_btn = ttk.Button(
            actions_frame,
            text="Zielordner oeffnen",
            command=self._on_open_folder,
            state=tk.DISABLED,
        )
        self.open_btn.pack(side=tk.LEFT)

        self.progress = ttk.Progressbar(frame, mode="indeterminate")
        self.progress.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(0, 10))

        ttk.Label(
            frame,
            textvariable=self.status_var,
            wraplength=max(width - 40, 320),
            justify=tk.LEFT,
        ).grid(row=5, column=0, columnspan=3, sticky="nw")

    def _get_initial_dir(self, preferred: Path | None) -> str:
        if preferred is not None and preferred.exists():
            return str(preferred)
        configured = str(self.gui_cfg["default_initial_dir"]).strip()
        if configured and Path(configured).exists():
            return configured
        return str(Path.home())

    def _on_browse_input(self) -> None:
        raw_current = self.input_var.get().strip().strip('"')
        preferred = Path(raw_current).parent if raw_current else None
        chosen = filedialog.askopenfilename(
            title="Eingabe-PDF auswaehlen",
            initialdir=self._get_initial_dir(preferred),
            filetypes=[("PDF-Dateien", "*.pdf"), ("Alle Dateien", "*.*")],
        )
        if not chosen:
            return
        src = Path(chosen)
        suffix = str(self.cfg["paths"]["default_output_suffix"])
        self.input_var.set(str(src))
        self.output_var.set(str(src.with_name(f"{src.stem}{suffix}{src.suffix}")))

    def _on_browse_output(self) -> None:
        raw_out = self.output_var.get().strip().strip('"')
        raw_in = self.input_var.get().strip().strip('"')
        preferred: Path | None = None
        initial_file = ""
        if raw_out:
            out_path = Path(raw_out)
            preferred = out_path.parent
            initial_file = out_path.name
        elif raw_in:
            in_path = Path(raw_in)
            suffix = str(self.cfg["paths"]["default_output_suffix"])
            preferred = in_path.parent
            initial_file = f"{in_path.stem}{suffix}{in_path.suffix}"

        chosen = filedialog.asksaveasfilename(
            title="Export-PDF waehlen",
            initialdir=self._get_initial_dir(preferred),
            initialfile=initial_file,
            defaultextension=".pdf",
            filetypes=[("PDF-Dateien", "*.pdf"), ("Alle Dateien", "*.*")],
        )
        if not chosen:
            return
        self.output_var.set(str(Path(chosen)))

    def _set_busy(self, busy: bool) -> None:
        self.is_running = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.start_btn.configure(state=state)
        self.browse_in_btn.configure(state=state)
        self.browse_out_btn.configure(state=state)
        if busy:
            self.open_btn.configure(state=tk.DISABLED)
            self.progress.start(12)
        else:
            self.progress.stop()
            if self.last_output_dir is not None and self.last_output_dir.exists():
                self.open_btn.configure(state=tk.NORMAL)

    def _on_start(self) -> None:
        if self.is_running:
            return

        raw_in = self.input_var.get().strip().strip('"')
        raw_out = self.output_var.get().strip().strip('"')
        if not raw_in:
            messagebox.showwarning("Eingabe fehlt", "Bitte waehle zuerst eine Eingabe-PDF.")
            return
        if not raw_out:
            messagebox.showwarning("Exportpfad fehlt", "Bitte waehle einen Exportpfad.")
            return

        src = Path(raw_in)
        dst = Path(raw_out)
        if not src.is_file():
            messagebox.showerror("Datei nicht gefunden", f"Eingabe-PDF nicht gefunden:\n{src}")
            return
        if dst.resolve() == src.resolve():
            messagebox.showwarning(
                "Ungueltiger Exportpfad",
                "Export-PDF darf nicht mit der Eingabe-PDF identisch sein.",
            )
            return

        debug_pdf = bool(self.debug_var.get())
        overwrite = bool(self.overwrite_var.get())

        self._set_busy(True)
        self.status_var.set("Verarbeite PDF...")

        worker = threading.Thread(
            target=self._run_worker,
            args=(src, dst, debug_pdf, overwrite),
            daemon=True,
        )
        worker.start()
        self.root.after(self.poll_ms, self._poll_queue)

    def _run_worker(
        self,
        src: Path,
        dst: Path,
        debug_pdf: bool,
        overwrite: bool,
    ) -> None:
        try:
            result = process_pdf(
                pdf_path=src,
                cfg=self.cfg,
                output_arg=dst,
                is_batch=False,
                dry_run=False,
                debug_pdf=debug_pdf,
                overwrite_override=overwrite,
                base_dir=self.app_dir,
            )
            self.result_queue.put(("ok", result))
        except Exception as exc:
            self.result_queue.put(("error", str(exc)))

    def _poll_queue(self) -> None:
        try:
            status, payload = self.result_queue.get_nowait()
        except queue.Empty:
            if self.is_running:
                self.root.after(self.poll_ms, self._poll_queue)
            return

        if status == "ok":
            result: ProcessResult = payload
            if result.target_path is not None:
                self.last_output_dir = result.target_path.parent
            summary = _format_summary(result)
            self.status_var.set(summary)
            self._set_busy(False)
            extra = (
                f"\nDebug-PDF: {result.debug_path}"
                if result.debug_path is not None
                else ""
            )
            messagebox.showinfo(
                "Fertig",
                f"Gespeichert unter:\n{result.target_path}{extra}\n\n{summary}",
            )
        else:
            err_msg = str(payload)
            self.status_var.set(f"Fehler: {err_msg}")
            self._set_busy(False)
            messagebox.showerror("Fehler", err_msg)

    def _on_open_folder(self) -> None:
        if self.last_output_dir is not None and self.last_output_dir.exists():
            os.startfile(str(self.last_output_dir))


def main() -> int:
    app_dir = get_app_dir()
    try:
        cfg = load_config(app_dir / "config.toml")
    except Exception as exc:
        _show_fatal_error("im-pdf2acro - Konfigurationsfehler", str(exc))
        return 1

    _set_windows_app_id(str(cfg["gui"]["app_user_model_id"]))
    root = tk.Tk()
    Pdf2AcroApp(root, cfg, app_dir)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
