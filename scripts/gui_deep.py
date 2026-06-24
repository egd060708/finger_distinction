#!/usr/bin/env python
"""GUI for deep-learning fingerprint recognition using a trained Siamese CNN.

Usage
-----
    python scripts/gui_deep.py                          # use default checkpoint
    python scripts/gui_deep.py --checkpoint models/rect_tiny/fingerprint_siamese_rect_tiny.pt

Notes
-----
On Windows you may need ``set KMP_DUPLICATE_LIB_OK=TRUE`` if you see an OpenMP
error caused by PyTorch + scikit-image sharing the same DLL.
"""

from __future__ import annotations

import os as _os
import sys as _sys

# Work around OpenMP DLL conflict on Windows (PyTorch ↔ scikit-image).
if _sys.platform == "win32":
    _os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk
from skimage import exposure

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch

from fingerprint_recognition.deep_model import SiameseVerifier
from fingerprint_recognition.deep_learning import deep_rect_roi, deep_soft_mask_roi
from fingerprint_recognition.pipeline import (
    PipelineConfig,
    align_core_roi,
    normalize_gray,
    read_grayscale,
    segment_foreground,
)
from fingerprint_recognition.workflow import _font as _load_font, collect_dataset_images

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_CHECKPOINT = ROOT / "models" / "normalized_tiny" / "fingerprint_siamese.pt"
DEFAULT_DATASET = ROOT / "datasets" / "FVC2004" / "DB1_B"
INPUT_SIZE = 224

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def preprocess_for_cnn(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    roi_mode: str = "rect",
    cfg: PipelineConfig | None = None,
) -> torch.Tensor:
    """Convert an aligned fingerprint image into a CNN-ready tensor.

    Parameters
    ----------
    image : np.ndarray
        Grayscale aligned fingerprint image (uint8).
    mask : np.ndarray or None
        Foreground mask (bool).  Required for *soft_mask* mode.
    roi_mode : str
        ``"rect"`` — deep rectangular ROI (default).
        ``"soft_mask"`` — deep soft-mask ROI.
        ``"normalized"`` — traditional CLAHE normalization.
    cfg : PipelineConfig or None
        Pipeline configuration (used for CLAHE params in normalized mode).

    Returns
    -------
    torch.Tensor
        Normalized image tensor of shape ``(1, 1, 224, 224)`` ready for the
        Siamese backbone.
    """
    cfg = cfg or PipelineConfig()
    aligned = image.astype(np.uint8)

    if roi_mode == "soft_mask" and mask is not None:
        roi = deep_soft_mask_roi(aligned, mask)
    elif roi_mode == "normalized":
        roi = normalize_gray(aligned, mask)
        roi = exposure.equalize_adapthist(
            roi,
            kernel_size=cfg.clahe_grid,
            clip_limit=cfg.clahe_clip / 100.0,
        )
        roi = (roi * 255).astype(np.uint8)
    else:
        roi = deep_rect_roi(aligned)

    # Resize to the fixed input size used during training
    pil = Image.fromarray(roi).convert("L")
    if pil.size != (INPUT_SIZE, INPUT_SIZE):
        pil = pil.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)

    arr = np.asarray(pil, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    tensor = torch.from_numpy(arr[None, None, :, :])  # (1, 1, H, W)
    return tensor


def scan_checkpoints(models_dir: Path | None = None) -> list[Path]:
    """Return a list of ``*.pt`` checkpoint files under *models_dir*."""
    if models_dir is None:
        models_dir = ROOT / "models"
    if not models_dir.exists():
        return []
    return sorted(p for p in models_dir.rglob("*.pt") if p.suffix == ".pt")


def checkpoint_summary(path: Path) -> str:
    """One-line summary of a checkpoint."""
    try:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        backbone = payload.get("backbone", "?")
        emb = payload.get("embedding_dim", "?")
        thr = payload.get("threshold", None)
        thr_str = f" thr={thr:.3f}" if thr is not None else ""
        return f"{backbone} / emb={emb}{thr_str}"
    except Exception:
        return "(unreadable)"


def load_model(checkpoint: Path, device: torch.device):
    """Load a SiameseVerifier from a training checkpoint."""
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except TypeError:
        # PyTorch < 2.0 doesn't support weights_only
        payload = torch.load(checkpoint, map_location="cpu")
    backbone = payload.get("backbone", "tiny")
    embedding_dim = int(payload.get("embedding_dim", 128))
    model = SiameseVerifier(backbone=backbone, embedding_dim=embedding_dim)
    model.load_state_dict(payload["model_state"])
    model.to(device)
    model.eval()
    threshold = float(payload.get("threshold", 0.5))
    return model, threshold, payload


# ---------------------------------------------------------------------------
# Image panel widget
# ---------------------------------------------------------------------------


class ImagePanel(ttk.Frame):
    """A labelled image display area that auto-scales to its container."""

    def __init__(self, master, title: str = ""):
        super().__init__(master)
        self.title_var = tk.StringVar(value=title)
        self.image_ref: ImageTk.PhotoImage | None = None
        self.current_image: np.ndarray | None = None

        ttk.Label(self, textvariable=self.title_var, anchor="center").pack(
            fill="x", padx=6, pady=(6, 2)
        )
        self.canvas = tk.Label(self, bg="#111111", anchor="center")
        self.canvas.pack(fill="both", expand=True, padx=6, pady=6)
        self.canvas.bind("<Configure>", lambda _event: self.refresh())

    def set_image(self, image: np.ndarray, title: str | None = None) -> None:
        self.current_image = image
        if title is not None:
            self.title_var.set(title)
        self.refresh()

    def clear(self) -> None:
        self.current_image = None
        self.image_ref = None
        self.canvas.configure(image="")

    def refresh(self) -> None:
        if self.current_image is None:
            return
        width = max(self.canvas.winfo_width(), 200)
        height = max(self.canvas.winfo_height(), 200)
        pil = Image.fromarray(self.current_image)
        pil.thumbnail((width - 16, height - 16), Image.Resampling.LANCZOS)
        self.image_ref = ImageTk.PhotoImage(pil)
        self.canvas.configure(image=self.image_ref)


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------


class DeepFingerprintGui(tk.Tk):
    def __init__(self, checkpoint: Path):
        super().__init__()
        self.title("Deep Fingerprint Recognition (Siamese CNN)")
        self.geometry("1280x800")
        self.minsize(1000, 640)

        # ---- paths & state ------------------------------------------------
        self.output_dir = ROOT / "outputs" / "gui_deep" / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dataset_dir = tk.StringVar(value=str(DEFAULT_DATASET))
        self.image_a_path = tk.StringVar(value="")
        self.image_b_path = tk.StringVar(value="")
        self.checkpoint_path = tk.StringVar(value=str(checkpoint))
        self.roi_mode = tk.StringVar(value="normalized")
        self.threshold = tk.DoubleVar(value=0.50)
        self.status = tk.StringVar(value="Ready")
        self.dataset_images: list[Path] = []
        self.double_click_slot = "A"

        # ---- model state (loaded lazily) ----------------------------------
        self.model: SiameseVerifier | None = None
        self.model_threshold: float = 0.50
        self.model_meta: dict = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ---- preprocessing cache ------------------------------------------
        self.tensor_a: torch.Tensor | None = None
        self.tensor_b: torch.Tensor | None = None
        self.roi_a: np.ndarray | None = None
        self.roi_b: np.ndarray | None = None
        self.raw_a: np.ndarray | None = None
        self.raw_b: np.ndarray | None = None

        self._build_layout()
        self.load_dataset()
        self.load_checkpoint()

    # ==================================================================
    # Layout
    # ==================================================================

    def _build_layout(self) -> None:
        root = ttk.Frame(self)
        root.pack(fill="both", expand=True)

        # -- left control panel -----------------------------------------
        controls = ttk.Frame(root, width=320)
        controls.pack(side="left", fill="y", padx=8, pady=8)
        controls.pack_propagate(False)

        # dataset
        ttk.Label(controls, text="Dataset Folder").pack(anchor="w")
        ds_row = ttk.Frame(controls)
        ds_row.pack(fill="x", pady=(2, 8))
        ttk.Entry(ds_row, textvariable=self.dataset_dir).pack(
            side="left", fill="x", expand=True
        )
        ttk.Button(ds_row, text="Browse", command=self.browse_dataset).pack(
            side="left", padx=(6, 0)
        )
        ttk.Button(controls, text="Refresh Image List", command=self.load_dataset).pack(
            fill="x", pady=(0, 8)
        )

        self.image_list = tk.Listbox(controls, height=8, exportselection=False)
        self.image_list.pack(fill="both", expand=False, pady=(0, 8))
        self.image_list.bind(
            "<Double-Button-1>", lambda _event: self.use_selected(self._next_slot())
        )

        row = ttk.Frame(controls)
        row.pack(fill="x", pady=(0, 8))
        ttk.Button(row, text="Load → A", command=lambda: self.use_selected("A")).pack(
            side="left", fill="x", expand=True
        )
        ttk.Button(row, text="Load → B", command=lambda: self.use_selected("B")).pack(
            side="left", fill="x", expand=True, padx=(6, 0)
        )

        ttk.Separator(controls).pack(fill="x", pady=4)

        # image A
        ttk.Label(controls, text="Image A").pack(anchor="w")
        ttk.Entry(controls, textvariable=self.image_a_path).pack(fill="x", pady=(2, 2))
        row_a = ttk.Frame(controls)
        row_a.pack(fill="x", pady=(0, 8))
        ttk.Button(row_a, text="Browse A", command=lambda: self.browse_image("A")).pack(
            side="left", fill="x", expand=True
        )
        ttk.Button(row_a, text="Clear A", command=lambda: self.clear_slot("A")).pack(
            side="left", padx=(4, 0)
        )

        # image B
        ttk.Label(controls, text="Image B").pack(anchor="w")
        ttk.Entry(controls, textvariable=self.image_b_path).pack(fill="x", pady=(2, 2))
        row_b = ttk.Frame(controls)
        row_b.pack(fill="x", pady=(0, 12))
        ttk.Button(row_b, text="Browse B", command=lambda: self.browse_image("B")).pack(
            side="left", fill="x", expand=True
        )
        ttk.Button(row_b, text="Clear B", command=lambda: self.clear_slot("B")).pack(
            side="left", padx=(4, 0)
        )

        ttk.Separator(controls).pack(fill="x", pady=4)

        # ROI mode & threshold
        ttk.Label(controls, text="ROI preprocessing").pack(anchor="w")
        roi_combo = ttk.Combobox(
            controls,
            textvariable=self.roi_mode,
            state="readonly",
            values=["rect", "soft_mask", "normalized"],
        )
        roi_combo.pack(fill="x", pady=(2, 8))
        roi_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_roi_mode_changed())

        thr_row = ttk.Frame(controls)
        thr_row.pack(fill="x", pady=(0, 8))
        ttk.Label(thr_row, text="Threshold").pack(side="left")
        ttk.Spinbox(
            thr_row,
            from_=0.0,
            to=1.0,
            increment=0.01,
            textvariable=self.threshold,
            width=8,
        ).pack(side="right")
        ttk.Button(thr_row, text="Use model default", command=self._use_model_threshold).pack(
            side="right", padx=(4, 0)
        )

        ttk.Button(controls, text="▶ Match A ↔ B", command=self.match_slots).pack(
            fill="x", pady=(8, 8)
        )

        ttk.Button(
            controls, text="Open Output Folder", command=self.open_output_folder
        ).pack(fill="x")

        ttk.Label(
            controls,
            textvariable=self.status,
            foreground="#1f5f9f",
            wraplength=290,
        ).pack(fill="x", pady=(12, 0))

        # -- right content area -----------------------------------------
        content = ttk.Frame(root)
        content.pack(side="left", fill="both", expand=True, padx=(0, 8), pady=8)
        self.notebook = ttk.Notebook(content)
        self.notebook.pack(fill="both", expand=True)

        # tab 1: pairwise view
        compare_tab = ttk.Frame(self.notebook)
        self.notebook.add(compare_tab, text="Images & ROI")
        compare_tab.columnconfigure(0, weight=1)
        compare_tab.columnconfigure(1, weight=1)
        compare_tab.rowconfigure(0, weight=1)
        compare_tab.rowconfigure(1, weight=1)

        self.panel_a = ImagePanel(compare_tab, "Image A")
        self.panel_b = ImagePanel(compare_tab, "Image B")
        self.panel_roi_a = ImagePanel(compare_tab, "ROI A (CNN input)")
        self.panel_roi_b = ImagePanel(compare_tab, "ROI B (CNN input)")
        self.panel_a.grid(row=0, column=0, sticky="nsew")
        self.panel_b.grid(row=0, column=1, sticky="nsew")
        self.panel_roi_a.grid(row=1, column=0, sticky="nsew")
        self.panel_roi_b.grid(row=1, column=1, sticky="nsew")

        # tab 2: match result
        match_tab = ttk.Frame(self.notebook)
        self.notebook.add(match_tab, text="Match Result")
        match_tab.rowconfigure(0, weight=1)
        match_tab.columnconfigure(0, weight=1)
        self.match_panel = ImagePanel(match_tab, "Match Result")
        self.match_panel.grid(row=0, column=0, sticky="nsew")

    # ==================================================================
    # Checkpoint management
    # ==================================================================

    def load_checkpoint(self) -> None:
        path = Path(self.checkpoint_path.get())
        if not path.exists():
            self.status.set("Checkpoint not found.")
            return

        # Auto-detect ROI mode from checkpoint path / parent directory name
        self._auto_detect_roi_mode(path)

        try:
            self.status.set(f"Loading model: {path.name} ...")
            self.model, self.model_threshold, self.model_meta = load_model(path, self.device)
            self._use_model_threshold()
            summary = checkpoint_summary(path)
            self.status.set(
                f"Model ready — {summary}, device={self.device}, thr={self.model_threshold:.3f}"
            )
        except Exception as exc:
            self.model = None
            self.status.set(f"Model load error: {exc}")
            messagebox.showerror("Model Error", traceback.format_exc())

    def _auto_detect_roi_mode(self, path: Path) -> None:
        """Infer the ROI preprocessing mode from the checkpoint path.

        Matches directory or filename keywords: *rect*, *soft_mask*, *normalized*.
        """
        parent = path.parent.name.lower()
        fname = path.stem.lower()
        combined = f"{parent}_{fname}"
        if "soft_mask" in combined or "softmask" in combined:
            self.roi_mode.set("soft_mask")
        elif "normalized" in combined:
            self.roi_mode.set("normalized")
        else:
            self.roi_mode.set("rect")

    def _find_checkpoint_for_roi(self, mode: str) -> Path | None:
        """Find the checkpoint that corresponds to *mode* (``rect``, ``soft_mask``,
        ``normalized``).  Returns ``None`` when no match is found."""
        for ckpt in scan_checkpoints():
            parent = ckpt.parent.name.lower()
            fname = ckpt.stem.lower()
            combined = f"{parent}_{fname}"
            if mode == "normalized" and "normalized" in combined:
                return ckpt
            if mode == "soft_mask" and ("soft_mask" in combined or "softmask" in combined):
                return ckpt
            if mode == "rect" and "rect" in combined and "soft" not in combined:
                return ckpt
        return None

    def _on_roi_mode_changed(self) -> None:
        """When the user picks a different ROI mode, switch to the matching model."""
        mode = self.roi_mode.get()
        ckpt = self._find_checkpoint_for_roi(mode)
        if ckpt is not None and Path(self.checkpoint_path.get()) != ckpt:
            self.checkpoint_path.set(str(ckpt))
            self.load_checkpoint()
            # Re-preprocess any already-loaded images with the new mode
            if self.tensor_a is not None and self.image_a_path.get():
                self._preprocess_slot("A")
            if self.tensor_b is not None and self.image_b_path.get():
                self._preprocess_slot("B")

    def _use_model_threshold(self) -> None:
        self.threshold.set(round(self.model_threshold, 4))

    # ==================================================================
    # Dataset & image selection
    # ==================================================================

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
        for p in self.dataset_images:
            self.image_list.insert(tk.END, p.name)
        self.status.set(f"Loaded {len(self.dataset_images)} images from {dataset.name}")

    def browse_image(self, slot: str) -> None:
        path = filedialog.askopenfilename(
            initialdir=self.dataset_dir.get() or str(ROOT),
            filetypes=[
                ("Fingerprint images", "*.tif *.tiff *.bmp *.png *.jpg *.jpeg"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self._set_slot_path(slot, Path(path))

    def use_selected(self, slot: str) -> None:
        selection = self.image_list.curselection()
        if not selection:
            return
        self._set_slot_path(slot, self.dataset_images[selection[0]])

    def _next_slot(self) -> str:
        if not self.image_a_path.get():
            return "A"
        if not self.image_b_path.get():
            return "B"
        slot = self.double_click_slot
        self.double_click_slot = "B" if slot == "A" else "A"
        return slot

    def _set_slot_path(self, slot: str, path: Path) -> None:
        if slot == "A":
            self.image_a_path.set(str(path))
            self.tensor_a = None
            self.roi_a = None
            self.raw_a = None
        else:
            self.image_b_path.set(str(path))
            self.tensor_b = None
            self.roi_b = None
            self.raw_b = None
        self.status.set(f"Selected {slot}: {path.name}")
        self._preprocess_slot(slot)

    def clear_slot(self, slot: str) -> None:
        if slot == "A":
            self.image_a_path.set("")
            self.tensor_a = None
            self.roi_a = None
            self.raw_a = None
            self.panel_a.clear()
            self.panel_roi_a.clear()
        else:
            self.image_b_path.set("")
            self.tensor_b = None
            self.roi_b = None
            self.raw_b = None
            self.panel_b.clear()
            self.panel_roi_b.clear()

    # ==================================================================
    # Preprocessing
    # ==================================================================

    def _preprocess_slot(self, slot: str) -> None:
        """Run the traditional pipeline for alignment, then prepare CNN tensor."""
        path = Path(self.image_a_path.get() if slot == "A" else self.image_b_path.get())
        if not path.exists():
            messagebox.showwarning("Missing Image", f"Please select image {slot} first.")
            return
        self.status.set(f"Preprocessing image {slot}: {path.name}")
        roi_mode = self.roi_mode.get()
        self._run_background(
            lambda: _preprocess_image(path, roi_mode),
            lambda result: self._on_preprocessed(slot, result),
        )

    def _on_preprocessed(self, slot: str, result: tuple) -> None:
        tensor, roi_img, raw_img = result
        if slot == "A":
            self.tensor_a = tensor
            self.roi_a = roi_img
            self.raw_a = raw_img
            self.panel_a.set_image(raw_img, f"A: {Path(self.image_a_path.get()).name}")
            self.panel_roi_a.set_image(roi_img, f"ROI A (CNN input, {INPUT_SIZE}×{INPUT_SIZE})")
        else:
            self.tensor_b = tensor
            self.roi_b = roi_img
            self.raw_b = raw_img
            self.panel_b.set_image(raw_img, f"B: {Path(self.image_b_path.get()).name}")
            self.panel_roi_b.set_image(roi_img, f"ROI B (CNN input, {INPUT_SIZE}×{INPUT_SIZE})")
        self.status.set(f"Preprocessed {slot}: {Path(self.image_path(slot)).name}")

    def image_path(self, slot: str) -> str:
        return self.image_a_path.get() if slot == "A" else self.image_b_path.get()

    # ==================================================================
    # Matching
    # ==================================================================

    def match_slots(self) -> None:
        if self.model is None:
            messagebox.showwarning("No Model", "Please load a model checkpoint first.")
            return
        if self.tensor_a is None or self.tensor_b is None:
            messagebox.showwarning(
                "Images Not Ready", "Please select and wait for both images to preprocess."
            )
            return

        threshold = float(self.threshold.get())
        tensor_a = self.tensor_a
        tensor_b = self.tensor_b
        model = self.model
        device = self.device

        self.status.set(f"Matching with Siamese CNN (threshold={threshold:.3f}) ...")

        def _infer():
            with torch.no_grad():
                a = tensor_a.to(device)
                b = tensor_b.to(device)
                logit = model(a, b)
                prob = float(torch.sigmoid(logit).cpu().item())
            return prob

        self._run_background(_infer, lambda prob: self._on_matched(prob, threshold))

    def _on_matched(self, prob: float, threshold: float) -> None:
        accepted = prob >= threshold
        decision = "MATCH — Same Finger" if accepted else "NO MATCH — Different Finger"
        self.status.set(
            f"Score={prob:.4f}  threshold={threshold:.3f}  →  {decision}"
        )

        # Build result image
        result_img = self._draw_result(prob, threshold, accepted)
        self.match_panel.set_image(result_img, f"Score={prob:.4f} — {decision}")
        self.notebook.select(1)

        # Save output
        self.output_dir.mkdir(parents=True, exist_ok=True)
        name_a = Path(self.image_a_path.get()).stem
        name_b = Path(self.image_b_path.get()).stem
        out_path = self.output_dir / f"{name_a}__{name_b}_deep_match.png"
        Image.fromarray(result_img).save(out_path)

    def _draw_result(self, prob: float, threshold: float, accepted: bool) -> np.ndarray:
        """Compose a side-by-side result image with score bars."""
        width, height = 900, 500
        canvas = Image.new("RGB", (width, height), (250, 250, 250))
        draw = ImageDraw.Draw(canvas)

        # fonts (cross-platform via workflow._font)
        title_font = _load_font(26, bold=True)
        meta_font = _load_font(17, bold=False)
        body_font = _load_font(15, bold=False)

        # title
        title_color = (28, 126, 66) if accepted else (176, 55, 55)
        title_text = "✓ MATCH — Same Finger" if accepted else "✗ NO MATCH — Different Finger"
        draw.text((28, 20), title_text, fill=title_color, font=title_font)

        draw.text(
            (28, 60),
            f"Siamese CNN score: {prob:.4f}    threshold: {threshold:.3f}",
            fill=(50, 50, 50),
            font=meta_font,
        )

        # ROI images side by side
        if self.roi_a is not None and self.roi_b is not None:
            pil_a = Image.fromarray(self.roi_a).resize((260, 260), Image.Resampling.LANCZOS)
            pil_b = Image.fromarray(self.roi_b).resize((260, 260), Image.Resampling.LANCZOS)
            canvas.paste(pil_a, (40, 110))
            canvas.paste(pil_b, (340, 110))
            draw.text((40, 380), f"A: {Path(self.image_a_path.get()).name}", fill=(40, 40, 40), font=body_font)
            draw.text((340, 380), f"B: {Path(self.image_b_path.get()).name}", fill=(40, 40, 40), font=body_font)

        # score bar
        bar_x, bar_y = 640, 130
        bar_w, bar_h = 220, 26
        draw.text((bar_x, bar_y - 22), "Similarity", fill=(50, 50, 50), font=body_font)
        draw.rounded_rectangle(
            (bar_x, bar_y, bar_x + bar_w, bar_y + bar_h),
            radius=8,
            fill=(220, 225, 230),
        )
        score_w = int(bar_w * float(np.clip(prob, 0.0, 1.0)))
        bar_color = (45, 160, 80) if accepted else (200, 90, 90)
        draw.rounded_rectangle(
            (bar_x, bar_y, bar_x + score_w, bar_y + bar_h),
            radius=8,
            fill=bar_color,
        )
        # threshold marker
        thr_x = bar_x + int(bar_w * threshold)
        draw.line((thr_x, bar_y - 6, thr_x, bar_y + bar_h + 6), fill=(220, 60, 60), width=2)
        draw.text((thr_x - 30, bar_y + bar_h + 10), f"thr={threshold:.2f}", fill=(200, 60, 60), font=body_font)

        # info text
        info_lines = [
            f"Model: {self.model_meta.get('backbone', '?')}",
            f"Embedding: {self.model_meta.get('embedding_dim', '?')}d",
            f"Score: {prob:.6f}",
            f"Decision: {'ACCEPT' if accepted else 'REJECT'}",
        ]
        for i, line in enumerate(info_lines):
            draw.text((bar_x, bar_y + 70 + i * 26), line, fill=(60, 60, 60), font=body_font)

        return np.array(canvas)

    # ==================================================================
    # Utilities
    # ==================================================================

    def open_output_folder(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._open_in_file_manager(self.output_dir)

    @staticmethod
    def _open_in_file_manager(path: Path) -> None:
        """Open *path* in the OS file manager (cross-platform)."""
        try:
            import subprocess, sys
            if sys.platform == "win32":
                import os
                os.startfile(str(path))  # type: ignore[attr-defined]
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


# ---------------------------------------------------------------------------
# Standalone preprocessing (runs in background thread)
# ---------------------------------------------------------------------------


def _preprocess_image(
    path: Path,
    roi_mode: str = "rect",
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Pipeline: read → align → ROI → CNN tensor.

    Returns (tensor, roi_image, raw_image).
    """
    cfg = PipelineConfig()
    raw = read_grayscale(path)
    mask = segment_foreground(raw, cfg)
    aligned, aligned_mask = align_core_roi(raw, mask, cfg)

    tensor = preprocess_for_cnn(aligned, aligned_mask, roi_mode=roi_mode, cfg=cfg)

    # Build a displayable ROI image (normalize to 0-255 for viewing)
    roi_arr = (tensor.squeeze().cpu().numpy() + 1.0) / 2.0  # [-1,1] → [0,1]
    roi_img = (roi_arr * 255).astype(np.uint8)

    return tensor, roi_img, aligned


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="GUI for deep-learning fingerprint verification."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to a trained Siamese checkpoint (.pt).",
    )
    args = parser.parse_args()
    app = DeepFingerprintGui(checkpoint=args.checkpoint)
    app.mainloop()


if __name__ == "__main__":
    main()
