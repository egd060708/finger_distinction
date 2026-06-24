from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw, ImageFont

from .features import Minutia, draw_minutiae, extract_minutiae
from .io_utils import imwrite, orientation_overlay, save_stages
from .matching import MatchResult, draw_match, match_minutiae
from .pipeline import FingerprintResult, PipelineConfig, process_fingerprint


@dataclass
class ProcessedFingerprint:
    result: FingerprintResult
    minutiae: list[Minutia]
    stages: dict[str, np.ndarray]


@dataclass
class PairComparison:
    match: MatchResult
    image: np.ndarray
    debug_image: np.ndarray
    same_finger: bool
    minutiae_score: float
    orientation_score: float
    ridge_score: float
    mode: str


def fvc_identity(path: str | Path) -> tuple[str, int]:
    path = Path(path)
    match = re.match(r"(?P<finger>\d+)_(?P<impression>\d+)", path.stem)
    if not match:
        return f"{path.parent.name}/{path.stem}", 0
    return f"{path.parent.name}/{match.group('finger')}", int(match.group("impression"))


def build_stage_images(result: FingerprintResult, minutiae: list[Minutia]) -> dict[str, np.ndarray]:
    return {
        "01 Original": result.original,
        "02 Original Mask": result.original_mask.astype(np.uint8) * 255,
        "03 Core Aligned ROI": result.aligned,
        "04 Aligned Mask": result.mask.astype(np.uint8) * 255,
        "05 Normalized + CLAHE": result.normalized,
        "06 Orientation Field": orientation_overlay(result),
        "07 Gabor Enhanced": result.enhanced,
        "08 Binary Ridges": result.binary,
        "09 Skeleton": result.skeleton,
        "10 Minutiae": draw_minutiae(result.aligned, minutiae),
    }


def process_image(
    path: str | Path,
    cfg: PipelineConfig | None = None,
    output_dir: str | Path | None = None,
) -> ProcessedFingerprint:
    result = process_fingerprint(path, cfg or PipelineConfig())
    minutiae = extract_minutiae(result.skeleton, result.mask)
    if output_dir is not None:
        save_stages(result, minutiae, output_dir)
    return ProcessedFingerprint(result=result, minutiae=minutiae, stages=build_stage_images(result, minutiae))


def compare_fingerprints(
    left: ProcessedFingerprint,
    right: ProcessedFingerprint,
    threshold: float = 0.30,
    mode: str = "balanced",
    output_dir: str | Path | None = None,
) -> PairComparison:
    orient = orientation_similarity(left, right)
    ridge = ridge_correlation(left, right)
    if orient < 0.50:
        base_match = MatchResult(0.0, [], 0.0, 0.0, threshold)
    else:
        base_match = match_minutiae(left.minutiae, right.minutiae, accept_threshold=threshold)
    score = hybrid_score_from_signals(base_match.score, orient, ridge, mode=mode)
    match = MatchResult(
        score=score,
        matched_pairs=base_match.matched_pairs,
        dx=base_match.dx,
        dy=base_match.dy,
        threshold=threshold,
    )
    debug_image = draw_match(left.result.aligned, right.result.aligned, left.minutiae, right.minutiae, match)
    image = draw_decision_summary(left, right, match, base_match.score, orient, ridge, mode)
    same = fvc_identity(left.result.path)[0] == fvc_identity(right.result.path)[0]
    if output_dir is not None:
        output_dir = Path(output_dir)
        name = f"{left.result.path.stem}__{right.result.path.stem}_match.png"
        imwrite(output_dir / "matches" / name, image)
        imwrite(output_dir / "matches" / f"{left.result.path.stem}__{right.result.path.stem}_debug_minutiae.png", debug_image)
    return PairComparison(
        match=match,
        image=image,
        debug_image=debug_image,
        same_finger=same,
        minutiae_score=base_match.score,
        orientation_score=orient,
        ridge_score=ridge,
        mode=mode,
    )


def _to_rgb_panel(image: np.ndarray, size: tuple[int, int]) -> Image.Image:
    panel = Image.fromarray(image).convert("RGB")
    panel.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (245, 245, 245))
    canvas.paste(panel, ((size[0] - panel.width) // 2, (size[1] - panel.height) // 2))
    return canvas


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Load a TrueType font that works on Windows, Linux, and macOS.

    Falls back to PIL's built-in bitmap font when nothing is found.
    """
    import platform

    candidates: list[str] = []

    if platform.system() == "Windows":
        candidates.extend([
            "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
            "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        ])
    elif platform.system() == "Darwin":
        candidates.extend([
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
        ])
    else:  # Linux & others
        candidates.extend([
            # Noto CJK (covers Chinese + Latin)
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            # DejaVu (widely installed)
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            # Liberation
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            # Ubuntu
            "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf" if bold else "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
        ])

    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _bar(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    width: int,
    label: str,
    value: float,
    color: tuple[int, int, int],
    label_font: ImageFont.ImageFont,
) -> None:
    x, y = xy
    value = float(np.clip(value, 0.0, 1.0))
    draw.text((x, y), f"{label}: {value:.3f}", fill=(30, 30, 30), font=label_font)
    y2 = y + 34
    draw.rounded_rectangle((x, y2, x + width, y2 + 20), radius=6, fill=(222, 226, 230))
    draw.rounded_rectangle((x, y2, x + int(width * value), y2 + 20), radius=6, fill=color)


def draw_decision_summary(
    left: ProcessedFingerprint,
    right: ProcessedFingerprint,
    match: MatchResult,
    minutiae_score: float,
    orientation_score: float,
    ridge_score: float,
    mode: str,
) -> np.ndarray:
    width, height = 1120, 720
    canvas = Image.new("RGB", (width, height), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    title_font = _font(28, bold=True)
    meta_font = _font(18)
    section_font = _font(22, bold=True)
    label_font = _font(17, bold=True)
    body_font = _font(17)
    title_color = (28, 126, 66) if match.accepted else (176, 55, 55)
    title = "ACCEPTED: same finger" if match.accepted else "REJECTED: different finger"
    draw.text((32, 24), title, fill=title_color, font=title_font)
    draw.text((32, 66), f"mode={mode}  final score={match.score:.3f}  threshold={match.threshold:.3f}", fill=(30, 30, 30), font=meta_font)

    left_panel = _to_rgb_panel(left.result.aligned, (330, 330))
    right_panel = _to_rgb_panel(right.result.aligned, (330, 330))
    canvas.paste(left_panel, (32, 116))
    canvas.paste(right_panel, (398, 116))
    draw.text((32, 456), f"A: {left.result.path.name}", fill=(40, 40, 40), font=body_font)
    draw.text((398, 456), f"B: {right.result.path.name}", fill=(40, 40, 40), font=body_font)

    orient_norm = float(np.clip((orientation_score - 0.62) / 0.24, 0.0, 1.0))
    ridge_norm = float(np.clip((ridge_score + 0.03) / 0.18, 0.0, 1.0))
    x = 768
    draw.text((x, 118), "Main evidence", fill=(20, 20, 20), font=section_font)
    _bar(draw, (x, 162), 300, "Final hybrid score", match.score, (45, 125, 210), label_font)
    _bar(draw, (x, 240), 300, "Orientation field", orient_norm, (35, 150, 95), label_font)
    _bar(draw, (x, 318), 300, "Minutiae geometry", minutiae_score, (220, 135, 40), label_font)
    _bar(draw, (x, 396), 300, "Ridge correlation", ridge_norm, (130, 95, 190), label_font)
    draw.text((x, 482), f"Matched minutiae pairs: {len(match.matched_pairs)}", fill=(40, 40, 40), font=body_font)

    explanation = [
        "Decision uses the normalized ROI rather than raw image position.",
        "Orientation field is the strongest global cue.",
        "Minutiae geometry is used as local evidence.",
        "Ridge correlation is a small auxiliary cue.",
    ]
    y = 540
    for line in explanation:
        draw.text((32, y), line, fill=(65, 65, 65), font=body_font)
        y += 34
    return np.array(canvas)


def orientation_similarity(left: ProcessedFingerprint, right: ProcessedFingerprint) -> float:
    mask = left.result.mask & right.result.mask
    if int(mask.sum()) < 100:
        return 0.0
    diff = 2.0 * (left.result.orientation - right.result.orientation)
    return float(((np.cos(diff) + 1.0) * 0.5)[mask].mean())


def ridge_correlation(left: ProcessedFingerprint, right: ProcessedFingerprint) -> float:
    mask = left.result.mask & right.result.mask
    if int(mask.sum()) < 100:
        return 0.0
    a = ndi.gaussian_filter((left.result.binary > 0).astype(np.float32), sigma=2.0)
    b = ndi.gaussian_filter((right.result.binary > 0).astype(np.float32), sigma=2.0)
    av = a[mask]
    bv = b[mask]
    av = (av - av.mean()) / (av.std() + 1e-6)
    bv = (bv - bv.mean()) / (bv.std() + 1e-6)
    return float((av * bv).mean())


def hybrid_score(left: ProcessedFingerprint, right: ProcessedFingerprint, minutiae_score: float, mode: str = "balanced") -> float:
    orient = orientation_similarity(left, right)
    ridge = ridge_correlation(left, right)
    return hybrid_score_from_signals(minutiae_score, orient, ridge, mode=mode)


def hybrid_score_from_signals(minutiae_score: float, orient: float, ridge: float, mode: str = "balanced") -> float:
    orient_norm = float(np.clip((orient - 0.62) / 0.24, 0.0, 1.0))
    ridge_norm = float(np.clip((ridge + 0.03) / 0.18, 0.0, 1.0))

    if mode == "strict":
        return float(0.50 * minutiae_score * orient_norm + 0.10 * orient_norm + 0.05 * ridge_norm)

    # Orientation is used as a gate: a high minutiae score with inconsistent
    # ridge flow is likely an accidental local match.
    gated_minutiae = minutiae_score * (0.45 + 0.55 * orient_norm)
    return float(0.56 * gated_minutiae + 0.36 * orient_norm + 0.08 * ridge_norm)


def collect_dataset_images(dataset: str | Path, max_fingers: int | None = None, impressions: list[int] | None = None) -> list[Path]:
    dataset = Path(dataset)
    wanted = set(impressions) if impressions else None
    grouped: dict[str, list[Path]] = {}
    image_paths = []
    for pattern in ("*.tif", "*.tiff", "*.bmp", "*.png", "*.jpg", "*.jpeg"):
        image_paths.extend(dataset.glob(pattern))
    for path in sorted(image_paths):
        finger, impression = fvc_identity(path)
        if wanted is None or impression in wanted:
            grouped.setdefault(finger, []).append(path)

    selected: list[Path] = []
    fingers = sorted(grouped)
    if max_fingers is not None:
        fingers = fingers[:max_fingers]
    for finger in fingers:
        selected.extend(sorted(grouped[finger], key=lambda p: fvc_identity(p)[1]))
    return selected
