from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .features import Minutia, draw_minutiae
from .pipeline import FingerprintResult


def imwrite(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


def orientation_overlay(result: FingerprintResult, stride: int = 24) -> np.ndarray:
    image = Image.fromarray(result.aligned).convert("RGB")
    draw = ImageDraw.Draw(image)
    for y in range(stride // 2, result.aligned.shape[0], stride):
        for x in range(stride // 2, result.aligned.shape[1], stride):
            if not result.mask[y, x]:
                continue
            theta = result.orientation[y, x]
            dx = int(np.cos(theta) * stride * 0.35)
            dy = int(np.sin(theta) * stride * 0.35)
            draw.line((x - dx, y - dy, x + dx, y + dy), fill=(255, 220, 30), width=1)
    return np.array(image)


def save_stages(result: FingerprintResult, minutiae: list[Minutia], output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    stem = result.path.stem
    imwrite(output_dir / "stages" / f"{stem}_01_original.png", result.original)
    imwrite(output_dir / "stages" / f"{stem}_02_original_mask.png", result.original_mask.astype(np.uint8) * 255)
    imwrite(output_dir / "stages" / f"{stem}_03_core_aligned_roi.png", result.aligned)
    imwrite(output_dir / "stages" / f"{stem}_04_aligned_mask.png", result.mask.astype(np.uint8) * 255)
    imwrite(output_dir / "stages" / f"{stem}_05_normalized_clahe.png", result.normalized)
    imwrite(output_dir / "stages" / f"{stem}_06_orientation.png", orientation_overlay(result))
    imwrite(output_dir / "stages" / f"{stem}_07_gabor_enhanced.png", result.enhanced)
    imwrite(output_dir / "stages" / f"{stem}_08_binary.png", result.binary)
    imwrite(output_dir / "stages" / f"{stem}_09_skeleton.png", result.skeleton)
    imwrite(output_dir / "minutiae" / f"{stem}_10_minutiae.png", draw_minutiae(result.aligned, minutiae))
