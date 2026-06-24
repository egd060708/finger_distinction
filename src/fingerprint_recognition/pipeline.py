from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from PIL import Image
from skimage import exposure, filters, morphology, transform


@dataclass
class PipelineConfig:
    block_size: int = 16
    roi_size: tuple[int, int] = (320, 320)
    roi_margin: int = 24
    clahe_clip: float = 2.0
    clahe_grid: tuple[int, int] = (8, 8)
    gabor_ksize: int = 21
    gabor_sigma: float = 4.0
    gabor_lambda: float = 10.0
    gabor_gamma: float = 0.5
    min_object_size: int = 48
    min_hole_size: int = 48


@dataclass
class FingerprintResult:
    path: Path
    original: np.ndarray
    original_mask: np.ndarray
    aligned: np.ndarray
    normalized: np.ndarray
    mask: np.ndarray
    orientation: np.ndarray
    enhanced: np.ndarray
    binary: np.ndarray
    skeleton: np.ndarray


def read_grayscale(path: str | Path) -> np.ndarray:
    path = Path(path)
    try:
        image = Image.open(path).convert("L")
    except OSError as exc:
        raise ValueError(f"Unable to read image: {path}")
    return np.array(image)


def normalize_gray(image: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    image_f = image.astype(np.float32)
    region = image_f[mask] if mask is not None and np.any(mask) else image_f.reshape(-1)
    mean = float(region.mean())
    std = float(region.std()) or 1.0
    normalized = (image_f - mean) / std
    normalized = np.clip(normalized, -3.0, 3.0)
    normalized = ((normalized + 3.0) / 6.0 * 255.0).astype(np.uint8)
    if mask is not None:
        normalized = normalized.copy()
        normalized[~mask] = 0
    return normalized


def segment_foreground(image: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    block = cfg.block_size
    rows = int(np.ceil(image.shape[0] / block))
    cols = int(np.ceil(image.shape[1] / block))
    padded = np.pad(
        image,
        ((0, rows * block - image.shape[0]), (0, cols * block - image.shape[1])),
        mode="edge",
    )
    var_map = np.zeros((rows, cols), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            patch = padded[r * block : (r + 1) * block, c * block : (c + 1) * block]
            var_map[r, c] = patch.astype(np.float32).var()

    positive = var_map[var_map > 0]
    if positive.size == 0:
        small_mask = np.ones_like(var_map, dtype=bool)
    else:
        try:
            threshold = filters.threshold_otsu(positive)
        except ValueError:
            threshold = float(positive.mean())
        threshold = max(threshold * 0.55, float(np.percentile(positive, 30)))
        small_mask = var_map >= threshold

    mask = transform.resize(
        small_mask.astype(np.uint8),
        image.shape,
        order=0,
        preserve_range=True,
        anti_aliasing=False,
    ).astype(bool)
    mask = morphology.binary_closing(mask, morphology.disk(7))
    mask = morphology.binary_opening(mask, morphology.disk(3))
    mask = morphology.remove_small_holes(mask, area_threshold=512)
    mask = morphology.remove_small_objects(mask, min_size=512)
    labels, count = ndi.label(mask)
    if count > 1:
        sizes = np.array(ndi.sum(mask, labels, index=np.arange(1, count + 1)))
        keep = np.zeros_like(mask, dtype=bool)
        for label_index, size in enumerate(sizes, start=1):
            if size >= max(256, sizes.max() * 0.08):
                keep |= labels == label_index
        mask = keep
    if not np.any(mask):
        mask = np.ones_like(image, dtype=bool)
    return mask


def _weighted_center(mask: np.ndarray, image: np.ndarray) -> tuple[float, float]:
    grad_y = ndi.sobel(image.astype(np.float32), axis=0)
    grad_x = ndi.sobel(image.astype(np.float32), axis=1)
    energy = ndi.gaussian_filter(np.hypot(grad_x, grad_y), sigma=3.0)
    weights = energy * mask.astype(np.float32)
    if float(weights.sum()) <= 1e-6:
        yy, xx = np.nonzero(mask)
        if len(xx) == 0:
            return image.shape[1] / 2.0, image.shape[0] / 2.0
        return float(np.mean(xx)), float(np.mean(yy))
    yy, xx = np.indices(image.shape)
    center_x = float((xx * weights).sum() / weights.sum())
    center_y = float((yy * weights).sum() / weights.sum())
    return center_x, center_y


def _principal_angle(mask: np.ndarray) -> float:
    yy, xx = np.nonzero(mask)
    if len(xx) < 10:
        return 0.0
    coords = np.column_stack([xx - np.mean(xx), yy - np.mean(yy)])
    cov = np.cov(coords, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]
    angle = float(np.arctan2(axis[1], axis[0]))
    # Rotate the main finger axis to vertical in the normalized ROI.
    return angle - np.pi / 2.0


def _sample_with_padding(image: np.ndarray, center_x: float, center_y: float, angle: float, size: tuple[int, int], fill: int = 0) -> np.ndarray:
    height, width = size
    yy, xx = np.indices((height, width), dtype=np.float32)
    x = xx - width / 2.0
    y = yy - height / 2.0
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    src_x = center_x + x * cos_a - y * sin_a
    src_y = center_y + x * sin_a + y * cos_a
    sampled = ndi.map_coordinates(image, [src_y, src_x], order=1, mode="constant", cval=fill)
    return np.clip(sampled, 0, 255).astype(image.dtype)


def align_core_roi(image: np.ndarray, mask: np.ndarray, cfg: PipelineConfig) -> tuple[np.ndarray, np.ndarray]:
    center_x, center_y = _weighted_center(mask, image)
    angle = _principal_angle(mask)
    rotated = _sample_with_padding(image, center_x, center_y, -angle, image.shape, fill=0)
    rotated_mask = _sample_with_padding((mask.astype(np.uint8) * 255), center_x, center_y, -angle, image.shape, fill=0) > 127

    yy, xx = np.nonzero(rotated_mask)
    if len(xx) == 0:
        return _sample_with_padding(image, center_x, center_y, -angle, cfg.roi_size, fill=0), np.ones(cfg.roi_size, dtype=bool)

    y1 = max(int(yy.min()) - cfg.roi_margin, 0)
    y2 = min(int(yy.max()) + cfg.roi_margin + 1, rotated.shape[0])
    x1 = max(int(xx.min()) - cfg.roi_margin, 0)
    x2 = min(int(xx.max()) + cfg.roi_margin + 1, rotated.shape[1])
    crop = rotated[y1:y2, x1:x2]
    crop_mask = rotated_mask[y1:y2, x1:x2]

    target_h, target_w = cfg.roi_size
    scale = min(target_w / crop.shape[1], target_h / crop.shape[0])
    resized_h = max(1, int(round(crop.shape[0] * scale)))
    resized_w = max(1, int(round(crop.shape[1] * scale)))
    resized = transform.resize(crop, (resized_h, resized_w), preserve_range=True, anti_aliasing=True).astype(np.uint8)
    resized_mask = transform.resize(
        crop_mask.astype(np.uint8),
        (resized_h, resized_w),
        order=0,
        preserve_range=True,
        anti_aliasing=False,
    ) > 0

    aligned = np.zeros(cfg.roi_size, dtype=np.uint8)
    aligned_mask = np.zeros(cfg.roi_size, dtype=bool)
    top = (target_h - resized_h) // 2
    left = (target_w - resized_w) // 2
    aligned[top : top + resized_h, left : left + resized_w] = resized
    aligned_mask[top : top + resized_h, left : left + resized_w] = resized_mask
    aligned_mask = morphology.binary_closing(aligned_mask, morphology.disk(5))
    aligned_mask = morphology.binary_opening(aligned_mask, morphology.disk(3))
    aligned_mask = morphology.remove_small_holes(aligned_mask, area_threshold=256)
    aligned_mask = morphology.remove_small_objects(aligned_mask, min_size=256)
    return aligned, aligned_mask


def estimate_orientation(image: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    image_f = image.astype(np.float32) / 255.0
    grad_x = ndi.sobel(image_f, axis=1)
    grad_y = ndi.sobel(image_f, axis=0)
    block = cfg.block_size
    kernel = np.ones((block, block), dtype=np.float32)
    v_x = ndi.convolve(2.0 * grad_x * grad_y, kernel, mode="nearest")
    v_y = ndi.convolve(grad_x * grad_x - grad_y * grad_y, kernel, mode="nearest")
    v_x = ndi.gaussian_filter(v_x, sigma=block / 2.0)
    v_y = ndi.gaussian_filter(v_y, sigma=block / 2.0)
    return 0.5 * np.arctan2(v_x, v_y) + np.pi / 2.0


def _gabor_kernel(size: int, sigma: float, theta: float, wavelength: float, gamma: float) -> np.ndarray:
    radius = size // 2
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    x_theta = x * np.cos(theta) + y * np.sin(theta)
    y_theta = -x * np.sin(theta) + y * np.cos(theta)
    envelope = np.exp(-(x_theta**2 + (gamma**2) * y_theta**2) / (2 * sigma**2))
    carrier = np.cos(2 * np.pi * x_theta / wavelength)
    kernel = envelope * carrier
    kernel -= kernel.mean()
    denom = np.sum(np.abs(kernel)) or 1.0
    return (kernel / denom).astype(np.float32)


def enhance_with_gabor(image: np.ndarray, orientation: np.ndarray, mask: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    block = cfg.block_size
    enhanced = np.zeros_like(image, dtype=np.float32)
    weight = np.zeros_like(image, dtype=np.float32)
    image_f = image.astype(np.float32)
    filtered_cache: dict[int, np.ndarray] = {}

    for y in range(0, image.shape[0], block):
        for x in range(0, image.shape[1], block):
            y2 = min(y + block, image.shape[0])
            x2 = min(x + block, image.shape[1])
            if np.mean(mask[y:y2, x:x2]) < 0.25:
                continue
            theta = float(np.median(orientation[y:y2, x:x2]))
            key = int(np.round(theta / np.pi * 16)) % 16
            if key not in filtered_cache:
                kernel_theta = key / 16.0 * np.pi
                kernel = _gabor_kernel(
                    cfg.gabor_ksize,
                    cfg.gabor_sigma,
                    kernel_theta,
                    cfg.gabor_lambda,
                    cfg.gabor_gamma,
                )
                filtered_cache[key] = ndi.convolve(image_f, kernel, mode="nearest")
            filtered = filtered_cache[key]
            enhanced[y:y2, x:x2] = filtered[y:y2, x:x2]
            weight[y:y2, x:x2] = 1.0

    enhanced[weight == 0] = image_f[weight == 0]
    enhanced = enhanced - enhanced.min()
    denom = enhanced.max() or 1.0
    enhanced = (enhanced / denom * 255).astype(np.uint8)
    enhanced[~mask] = 0
    return enhanced


def binarize(image: np.ndarray, mask: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    blurred = ndi.gaussian_filter(image.astype(np.float32), sigma=0.8)
    threshold = filters.threshold_local(blurred, block_size=31, offset=0)
    binary = blurred < threshold
    ridge_fraction = float(np.mean(binary[mask])) if np.any(mask) else float(np.mean(binary))
    if ridge_fraction < 0.22:
        binary = blurred < (threshold + 8)
    elif ridge_fraction > 0.52:
        binary = blurred < (threshold - 8)
    if np.mean(binary[mask]) > 0.55:
        binary = ~binary
    ridges = binary & mask
    ridges = morphology.remove_small_objects(ridges, min_size=cfg.min_object_size)
    ridges = morphology.remove_small_holes(ridges, area_threshold=cfg.min_hole_size)
    return ridges.astype(np.uint8) * 255


def thin(binary: np.ndarray) -> np.ndarray:
    skeleton = morphology.skeletonize(binary > 0)
    return skeleton.astype(np.uint8) * 255


def process_fingerprint(path: str | Path, cfg: PipelineConfig | None = None) -> FingerprintResult:
    cfg = cfg or PipelineConfig()
    original = read_grayscale(path)
    original_mask = segment_foreground(original, cfg)
    aligned, mask = align_core_roi(original, original_mask, cfg)
    normalized = normalize_gray(aligned, mask)
    normalized = exposure.equalize_adapthist(
        normalized,
        kernel_size=cfg.clahe_grid,
        clip_limit=cfg.clahe_clip / 100.0,
    )
    normalized = (normalized * 255).astype(np.uint8)
    normalized[~mask] = 0
    orientation = estimate_orientation(normalized, cfg)
    enhanced = enhance_with_gabor(normalized, orientation, mask, cfg)
    binary = binarize(normalized, mask, cfg)
    skeleton = thin(binary)
    return FingerprintResult(
        path=Path(path),
        original=original,
        original_mask=original_mask,
        aligned=aligned,
        normalized=normalized,
        mask=mask,
        orientation=orientation,
        enhanced=enhanced,
        binary=binary,
        skeleton=skeleton,
    )
