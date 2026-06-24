from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from skimage import morphology


@dataclass(frozen=True)
class Minutia:
    x: int
    y: int
    kind: str
    angle: float


NEIGHBOR_OFFSETS = [
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
]


def _crossing_number(neighbors: list[int]) -> int:
    transitions = 0
    for i, value in enumerate(neighbors):
        transitions += abs(value - neighbors[(i + 1) % len(neighbors)])
    return transitions // 2


def _minutia_angle(skeleton: np.ndarray, x: int, y: int) -> float:
    points = []
    for dx, dy in NEIGHBOR_OFFSETS:
        if skeleton[y + dy, x + dx]:
            points.append((dx, dy))
    if not points:
        return 0.0
    dx, dy = np.mean(points, axis=0)
    return float(np.arctan2(dy, dx))


def _distance_filter(minutiae: list[Minutia], min_distance: int) -> list[Minutia]:
    kept: list[Minutia] = []
    for item in sorted(minutiae, key=lambda m: 0 if m.kind == "bifurcation" else 1):
        if all((item.x - other.x) ** 2 + (item.y - other.y) ** 2 >= min_distance**2 for other in kept):
            kept.append(item)
    return kept


def extract_minutiae(
    skeleton_image: np.ndarray,
    mask: np.ndarray,
    border: int = 24,
    min_distance: int = 12,
) -> list[Minutia]:
    skeleton = skeleton_image > 0
    clean_mask = morphology.binary_erosion(mask, morphology.disk(border // 2))
    minutiae: list[Minutia] = []
    height, width = skeleton.shape

    for y in range(1, height - 1):
        for x in range(1, width - 1):
            if not skeleton[y, x] or not clean_mask[y, x]:
                continue
            neighbors = [int(skeleton[y + dy, x + dx]) for dx, dy in NEIGHBOR_OFFSETS]
            cn = _crossing_number(neighbors)
            if cn == 1:
                minutiae.append(Minutia(x=x, y=y, kind="ending", angle=_minutia_angle(skeleton, x, y)))
            elif cn == 3:
                minutiae.append(Minutia(x=x, y=y, kind="bifurcation", angle=_minutia_angle(skeleton, x, y)))

    return _distance_filter(minutiae, min_distance)


def draw_minutiae(base: np.ndarray, minutiae: list[Minutia]) -> np.ndarray:
    if base.ndim == 2:
        image = Image.fromarray(base).convert("RGB")
    else:
        image = Image.fromarray(base)
    draw = ImageDraw.Draw(image)
    for item in minutiae:
        color = (255, 80, 0) if item.kind == "ending" else (0, 220, 0)
        draw.ellipse((item.x - 4, item.y - 4, item.x + 4, item.y + 4), outline=color, width=1)
        end = (
            int(item.x + 10 * np.cos(item.angle)),
            int(item.y + 10 * np.sin(item.angle)),
        )
        draw.line((item.x, item.y, end[0], end[1]), fill=color, width=1)
    return np.array(image)
