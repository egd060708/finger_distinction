from __future__ import annotations

import sys
import site
import threading
import traceback
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

if site.ENABLE_USER_SITE and site.USER_SITE in sys.path:
    sys.path.remove(site.USER_SITE)

from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fingerprint_recognition.workflow import (
    ProcessedFingerprint,
    collect_dataset_images,
    compare_fingerprints,
    process_image,
)


class ImagePanel(ttk.Frame):
    def __init__(self, master, title: str):
        super().__init__(master)
        self.title_var = tk.StringVar(value=title)
        self.image_ref: ImageTk.PhotoImage | None = None
        self.current_image = None

        ttk.Label(self, textvariable=self.title_var, anchor="center").pack(fill="x", padx=6, pady=(6, 2))
        self.canvas = tk.Label(self, bg="#111111", anchor="center")
        self.canvas.pack(fill="both", expand=True, padx=6, pady=6)
        self.canvas.bind("<Configure>", lambda _event: self.refresh())

    def set_image(self, image, title: str | None = None) -> None:
        self.current_image = image
        if title is not None:
            self.title_var.set(title)
        self.refresh()

    def refresh(self) -> None:
        if self.current_image is None:
            return
        width = max(self.canvas.winfo_width(), 240)
        height = max(self.canvas.winfo_height(), 240)
        image = Image.fromarray(self.current_image)
        image.thumbnail((width - 16, height - 16), Image.Resampling.LANCZOS)
        self.image_ref = ImageTk.PhotoImage(image)
        self.canvas.configure(image=self.image_ref)


class FingerprintGui(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Traditional Fingerprint Recognition")
        self.geometry("1180x760")
        self.minsize(980, 640)

        self.output_dir = ROOT / "outputs" / "gui" / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dataset_dir = tk.StringVar(value=str(ROOT / "datasets" / "FVC2004" / "DB1_B"))
        self.image_a_path = tk.StringVar(value="")
        self.image_b_path = tk.StringVar(value="")
        self.stage_name = tk.StringVar(value="10 Minutiae")
        self.threshold = tk.DoubleVar(value=0.30)
        self.match_mode = tk.StringVar(value="balanced")
        self.match_view = tk.StringVar(value="Decision Summary")
        self.status = tk.StringVar(value="Ready")

        self.processed_a: ProcessedFingerprint | None = None
        self.processed_b: ProcessedFingerprint | None = None
        self.processing_targets: dict[str, Path] = {}
        self.double_click_slot = "A"
        self.match_image = None
        self.match_debug_image = None
        self.dataset_images: list[Path] = []

        self._build_layout()
        self.load_dataset()

    def _build_layout(self) -> None:
        root = ttk.Frame(self)
        root.pack(fill="both", expand=True)

        controls = ttk.Frame(root, width=300)
        controls.pack(side="left", fill="y", padx=8, pady=8)
        controls.pack_propagate(False)

        ttk.Label(controls, text="Dataset").pack(anchor="w")
        dataset_row = ttk.Frame(controls)
        dataset_row.pack(fill="x", pady=(2, 8))
        ttk.Entry(dataset_row, textvariable=self.dataset_dir).pack(side="left", fill="x", expand=True)
        ttk.Button(dataset_row, text="Browse", command=self.browse_dataset).pack(side="left", padx=(6, 0))
        ttk.Button(controls, text="Refresh Image List", command=self.load_dataset).pack(fill="x", pady=(0, 8))

        self.image_list = tk.Listbox(controls, height=12, exportselection=False)
        self.image_list.pack(fill="both", expand=False, pady=(0, 8))
        self.image_list.bind("<Double-Button-1>", lambda _event: self.use_selected(self.next_slot()))

        row = ttk.Frame(controls)
        row.pack(fill="x", pady=(0, 8))
        ttk.Button(row, text="Load A", command=lambda: self.use_selected("A")).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Load B", command=lambda: self.use_selected("B")).pack(side="left", fill="x", expand=True, padx=(6, 0))

        ttk.Separator(controls).pack(fill="x", pady=8)
        ttk.Label(controls, text="Image A").pack(anchor="w")
        ttk.Entry(controls, textvariable=self.image_a_path).pack(fill="x", pady=(2, 4))
        ttk.Button(controls, text="Browse A", command=lambda: self.browse_image("A")).pack(fill="x", pady=(0, 8))

        ttk.Label(controls, text="Image B").pack(anchor="w")
        ttk.Entry(controls, textvariable=self.image_b_path).pack(fill="x", pady=(2, 4))
        ttk.Button(controls, text="Browse B", command=lambda: self.browse_image("B")).pack(fill="x", pady=(0, 8))

        ttk.Separator(controls).pack(fill="x", pady=8)
        ttk.Label(controls, text="Stage").pack(anchor="w")
        self.stage_combo = ttk.Combobox(
            controls,
            textvariable=self.stage_name,
            state="readonly",
            values=[
                "01 Original",
                "02 Original Mask",
                "03 Core Aligned ROI",
                "04 Aligned Mask",
                "05 Normalized + CLAHE",
                "06 Orientation Field",
                "07 Gabor Enhanced",
                "08 Binary Ridges",
                "09 Skeleton",
                "10 Minutiae",
            ],
        )
        self.stage_combo.pack(fill="x", pady=(2, 8))
        self.stage_combo.bind("<<ComboboxSelected>>", lambda _event: self.refresh_stage_views())

        threshold_row = ttk.Frame(controls)
        threshold_row.pack(fill="x", pady=(0, 8))
        ttk.Label(threshold_row, text="Threshold").pack(side="left")
        ttk.Spinbox(threshold_row, from_=0.0, to=1.0, increment=0.01, textvariable=self.threshold, width=8).pack(side="right")

        mode_row = ttk.Frame(controls)
        mode_row.pack(fill="x", pady=(0, 8))
        ttk.Label(mode_row, text="Mode").pack(side="left")
        ttk.Combobox(
            mode_row,
            textvariable=self.match_mode,
            state="readonly",
            values=["balanced", "strict"],
            width=10,
        ).pack(side="right")

        ttk.Button(controls, text="Match A and B", command=self.match_slots).pack(fill="x", pady=(0, 8))
        ttk.Label(controls, text="Match View").pack(anchor="w")
        ttk.Combobox(
            controls,
            textvariable=self.match_view,
            state="readonly",
            values=["Decision Summary", "Minutiae Debug"],
        ).pack(fill="x", pady=(2, 8))
        self.match_view.trace_add("write", lambda *_args: self.refresh_match_view())
        ttk.Button(controls, text="Open Output Folder", command=self.open_output_folder).pack(fill="x")

        ttk.Label(controls, textvariable=self.status, foreground="#1f5f9f", wraplength=280).pack(fill="x", pady=(12, 0))

        content = ttk.Frame(root)
        content.pack(side="left", fill="both", expand=True, padx=(0, 8), pady=8)
        self.notebook = ttk.Notebook(content)
        self.notebook.pack(fill="both", expand=True)

        compare_tab = ttk.Frame(self.notebook)
        self.notebook.add(compare_tab, text="Stages")
        compare_tab.columnconfigure(0, weight=1)
        compare_tab.columnconfigure(1, weight=1)
        compare_tab.rowconfigure(0, weight=1)
        self.panel_a = ImagePanel(compare_tab, "Image A")
        self.panel_b = ImagePanel(compare_tab, "Image B")
        self.panel_a.grid(row=0, column=0, sticky="nsew")
        self.panel_b.grid(row=0, column=1, sticky="nsew")

        match_tab = ttk.Frame(self.notebook)
        self.notebook.add(match_tab, text="Match")
        match_tab.rowconfigure(0, weight=1)
        match_tab.columnconfigure(0, weight=1)
        self.match_panel = ImagePanel(match_tab, "Match Result")
        self.match_panel.grid(row=0, column=0, sticky="nsew")

    def browse_dataset(self) -> None:
        path = filedialog.askdirectory(initialdir=self.dataset_dir.get() or str(ROOT))
        if path:
            self.dataset_dir.set(path)
            self.load_dataset()

    def load_dataset(self) -> None:
        dataset = Path(self.dataset_dir.get())
        if not dataset.exists():
            self.status.set(f"Dataset does not exist: {dataset}")
            return
        self.dataset_images = collect_dataset_images(dataset)
        self.image_list.delete(0, tk.END)
        for path in self.dataset_images:
            self.image_list.insert(tk.END, path.name)
        self.status.set(f"Loaded {len(self.dataset_images)} images from {dataset.name}")

    def browse_image(self, slot: str) -> None:
        path = filedialog.askopenfilename(
            initialdir=self.dataset_dir.get() or str(ROOT),
            filetypes=[("Fingerprint images", "*.tif *.tiff *.bmp *.png *.jpg *.jpeg"), ("All files", "*.*")],
        )
        if path:
            self._set_slot_path(slot, Path(path))

    def use_selected(self, slot: str) -> None:
        selection = self.image_list.curselection()
        if not selection:
            return
        self._set_slot_path(slot, self.dataset_images[selection[0]])

    def _set_slot_path(self, slot: str, path: Path) -> None:
        if slot == "A":
            self.image_a_path.set(str(path))
            self.processed_a = None
            self.panel_a.title_var.set(f"Image A: {path.name}")
        else:
            self.image_b_path.set(str(path))
            self.processed_b = None
            self.panel_b.title_var.set(f"Image B: {path.name}")
        self.status.set(f"Selected {slot}: {path.name}")
        self.process_slot(slot)

    def next_slot(self) -> str:
        if self.processed_a is None and not self.image_a_path.get():
            return "A"
        if self.processed_b is None and not self.image_b_path.get():
            return "B"
        slot = self.double_click_slot
        self.double_click_slot = "B" if slot == "A" else "A"
        return slot

    def process_slot(self, slot: str) -> None:
        path = Path(self.image_a_path.get() if slot == "A" else self.image_b_path.get())
        if not path.exists():
            messagebox.showwarning("Missing Image", f"Please select image {slot} first.")
            return
        self.processing_targets[slot] = path
        self.status.set(f"Processing image {slot}: {path.name}")
        self._run_background(lambda: process_image(path, output_dir=self.output_dir), lambda result: self._on_processed(slot, result))

    def _on_processed(self, slot: str, processed: ProcessedFingerprint) -> None:
        if self.processing_targets.get(slot) != processed.result.path:
            return
        if slot == "A":
            self.processed_a = processed
        else:
            self.processed_b = processed
        self.refresh_stage_views()
        self.status.set(f"Processed {slot}: {processed.result.path.name}, minutiae={len(processed.minutiae)}")

    def refresh_stage_views(self) -> None:
        stage = self.stage_name.get()
        if self.processed_a is not None and stage in self.processed_a.stages:
            self.panel_a.set_image(self.processed_a.stages[stage], f"A: {self.processed_a.result.path.name} / {stage}")
        if self.processed_b is not None and stage in self.processed_b.stages:
            self.panel_b.set_image(self.processed_b.stages[stage], f"B: {self.processed_b.result.path.name} / {stage}")

    def match_slots(self) -> None:
        if self.processed_a is None or self.processed_b is None:
            messagebox.showwarning("Images Not Ready", "Please select image A and image B, then wait until automatic processing finishes.")
            return
        self.status.set("Matching A and B")
        threshold = float(self.threshold.get())
        mode = self.match_mode.get()
        self._run_background(
            lambda: compare_fingerprints(
                self.processed_a,
                self.processed_b,
                threshold=threshold,
                mode=mode,
                output_dir=self.output_dir,
            ),
            self._on_matched,
        )

    def _on_matched(self, comparison) -> None:
        match = comparison.match
        title = (
            f"score={match.score:.3f}, pairs={len(match.matched_pairs)}, "
            f"accepted={match.accepted}, same_label={comparison.same_finger}"
        )
        self.match_image = comparison.image
        self.match_debug_image = comparison.debug_image
        self.refresh_match_view(title)
        self.notebook.select(1)
        self.status.set(
            "Matched: "
            f"score={match.score:.3f}, orient={comparison.orientation_score:.3f}, "
            f"minutiae={comparison.minutiae_score:.3f}, ridge={comparison.ridge_score:.3f}"
        )

    def refresh_match_view(self, title: str | None = None) -> None:
        if self.match_image is None:
            return
        if self.match_view.get() == "Minutiae Debug" and self.match_debug_image is not None:
            self.match_panel.set_image(self.match_debug_image, title or "Minutiae Debug")
        else:
            self.match_panel.set_image(self.match_image, title or "Decision Summary")

    def open_output_folder(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._open_in_file_manager(self.output_dir)

    @staticmethod
    def _open_in_file_manager(path: Path) -> None:
        """Open *path* in the OS file manager (cross-platform)."""
        try:
            import subprocess, sys

            if sys.platform == "win32":
                import os as _os

                _os.startfile(str(path))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:
            messagebox.showerror("Open Folder Failed", str(exc))

    def _run_background(self, work, done) -> None:
        def runner():
            try:
                result = work()
            except Exception as exc:
                details = traceback.format_exc()
                self.after(0, lambda: self._show_error(exc, details))
                return
            self.after(0, lambda: done(result))

        threading.Thread(target=runner, daemon=True).start()

    def _show_error(self, exc: Exception, details: str) -> None:
        self.status.set(f"Error: {exc}")
        messagebox.showerror("Processing Error", details)


def main() -> None:
    app = FingerprintGui()
    app.mainloop()


if __name__ == "__main__":
    main()
