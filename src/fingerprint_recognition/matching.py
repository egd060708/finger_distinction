from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from PIL import Image, ImageDraw
from skimage.measure import ransac
from skimage.transform import SimilarityTransform

from .features import Minutia


@dataclass
class MatchResult:
    score: float
    matched_pairs: list[tuple[int, int]]
    dx: float
    dy: float
    threshold: float

    @property
    def accepted(self) -> bool:
        return self.score >= self.threshold


def _angle_diff(a: float, b: float) -> float:
    diff = (a - b + np.pi) % (2 * np.pi) - np.pi
    return float(abs(diff))


def _kind_code(kind: str) -> float:
    return 1.0 if kind == "bifurcation" else -1.0


def _rotation_from_model(model: SimilarityTransform) -> float:
    matrix = model.params
    return float(np.arctan2(matrix[1, 0], matrix[0, 0]))


def _build_descriptors(
    minutiae: list[Minutia],
    neighbor_count: int = 8,
    radius: float = 90.0,
) -> np.ndarray:
    if not minutiae:
        return np.zeros((0, neighbor_count * 6 + 1), dtype=np.float32)

    coords = np.array([(m.x, m.y) for m in minutiae], dtype=np.float32)
    descriptors = []
    for index, item in enumerate(minutiae):
        delta = coords - coords[index]
        distances = np.linalg.norm(delta, axis=1)
        order = [i for i in np.argsort(distances) if i != index and distances[i] <= radius]
        features = [_kind_code(item.kind)]

        for neighbor_index in order[:neighbor_count]:
            neighbor = minutiae[neighbor_index]
            dx, dy = delta[neighbor_index]
            rel_pos_angle = np.arctan2(dy, dx) - item.angle
            rel_dir_angle = neighbor.angle - item.angle
            features.extend(
                [
                    min(float(distances[neighbor_index] / radius), 1.0),
                    float(np.sin(rel_pos_angle)),
                    float(np.cos(rel_pos_angle)),
                    _kind_code(neighbor.kind),
                    float(np.sin(rel_dir_angle)),
                    float(np.cos(rel_dir_angle)),
                ]
            )

        missing = neighbor_count - min(len(order), neighbor_count)
        for _ in range(missing):
            features.extend([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        descriptors.append(features)

    return np.array(descriptors, dtype=np.float32)


def _descriptor_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.sqrt(len(a)))


def _descriptor_candidates(
    minutiae_a: list[Minutia],
    minutiae_b: list[Minutia],
    max_distance: float = 0.85,
    ratio: float = 0.98,
) -> list[tuple[int, int, float]]:
    desc_a = _build_descriptors(minutiae_a)
    desc_b = _build_descriptors(minutiae_b)
    if len(desc_a) == 0 or len(desc_b) == 0:
        return []

    best_for_a: dict[int, tuple[int, float]] = {}
    for i, ma in enumerate(minutiae_a):
        distances = []
        for j, mb in enumerate(minutiae_b):
            if ma.kind != mb.kind:
                continue
            distances.append((j, _descriptor_distance(desc_a[i], desc_b[j])))
        if not distances:
            continue
        distances.sort(key=lambda item: item[1])
        best_j, best_d = distances[0]
        second_d = distances[1][1] if len(distances) > 1 else float("inf")
        if best_d <= max_distance and best_d <= second_d * ratio:
            best_for_a[i] = (best_j, best_d)

    best_for_b: dict[int, tuple[int, float]] = {}
    for j, mb in enumerate(minutiae_b):
        distances = []
        for i, ma in enumerate(minutiae_a):
            if ma.kind != mb.kind:
                continue
            distances.append((i, _descriptor_distance(desc_b[j], desc_a[i])))
        if not distances:
            continue
        distances.sort(key=lambda item: item[1])
        best_i, best_d = distances[0]
        second_d = distances[1][1] if len(distances) > 1 else float("inf")
        if best_d <= max_distance and best_d <= second_d * ratio:
            best_for_b[j] = (best_i, best_d)

    candidates = []
    for i, (j, distance) in best_for_a.items():
        reverse = best_for_b.get(j)
        if reverse is not None and reverse[0] == i:
            candidates.append((i, j, distance))
    candidates.sort(key=lambda item: item[2])
    return candidates


def match_minutiae(
    minutiae_a: list[Minutia],
    minutiae_b: list[Minutia],
    distance_threshold: float = 18.0,
    angle_threshold: float = np.pi / 3,
    accept_threshold: float = 0.30,
) -> MatchResult:
    if not minutiae_a or not minutiae_b:
        return MatchResult(0.0, [], 0.0, 0.0, accept_threshold)

    candidates = _descriptor_candidates(minutiae_a, minutiae_b)
    if not candidates:
        return MatchResult(0.0, [], 0.0, 0.0, accept_threshold)

    source = np.array([(minutiae_a[i].x, minutiae_a[i].y) for i, _, _ in candidates], dtype=np.float32)
    target = np.array([(minutiae_b[j].x, minutiae_b[j].y) for _, j, _ in candidates], dtype=np.float32)

    model: SimilarityTransform | None = None
    if len(candidates) >= 3:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                estimated, _ = ransac(
                    (source, target),
                    SimilarityTransform,
                    min_samples=3,
                    residual_threshold=distance_threshold,
                    max_trials=300,
                )
            if estimated is not None and np.all(np.isfinite(estimated.params)):
                model = estimated
        except (ValueError, np.linalg.LinAlgError):
            model = None

    if model is None:
        shift = np.median(target - source, axis=0)
        model = SimilarityTransform(translation=(float(shift[0]), float(shift[1])))

    rotation = _rotation_from_model(model)
    transformed = model(source)
    residuals = np.linalg.norm(transformed - target, axis=1)
    scored_pairs: list[tuple[float, int, int]] = []
    for candidate_index, residual in enumerate(residuals):
        if residual > distance_threshold:
            continue
        i, j, descriptor_distance = candidates[candidate_index]
        if minutiae_a[i].kind != minutiae_b[j].kind:
            continue
        if _angle_diff(minutiae_a[i].angle + rotation, minutiae_b[j].angle) > angle_threshold:
            continue
        scored_pairs.append((float(residual) + descriptor_distance * 10.0, i, j))

    verified: list[tuple[int, int]] = []
    used_a: set[int] = set()
    used_b: set[int] = set()
    for _, i, j in sorted(scored_pairs):
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        verified.append((i, j))

    descriptor_support = len(candidates)
    geometry_support = len(verified)
    denom = max(min(len(minutiae_a), len(minutiae_b)), 1)
    support_ratio = geometry_support / denom
    consistency = geometry_support / max(descriptor_support, 1)
    absolute_support = min(1.0, geometry_support / 8.0)
    score = 0.50 * support_ratio + 0.25 * consistency + 0.25 * absolute_support
    return MatchResult(
        float(score),
        verified,
        float(model.translation[0]),
        float(model.translation[1]),
        accept_threshold,
    )


def draw_match(
    image_a: np.ndarray,
    image_b: np.ndarray,
    minutiae_a: list[Minutia],
    minutiae_b: list[Minutia],
    result: MatchResult,
) -> np.ndarray:
    left = Image.fromarray(image_a).convert("RGB")
    right = Image.fromarray(image_b).convert("RGB")
    height = max(left.height, right.height)
    canvas = Image.new("RGB", (left.width + right.width, height), (0, 0, 0))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width, 0))
    draw = ImageDraw.Draw(canvas)

    for i, j in result.matched_pairs:
        ma = minutiae_a[i]
        mb = minutiae_b[j]
        p1 = (ma.x, ma.y)
        p2 = (mb.x + left.width, mb.y)
        draw.ellipse((p1[0] - 4, p1[1] - 4, p1[0] + 4, p1[1] + 4), outline=(255, 255, 0), width=1)
        draw.ellipse((p2[0] - 4, p2[1] - 4, p2[0] + 4, p2[1] + 4), outline=(255, 255, 0), width=1)
        draw.line((p1[0], p1[1], p2[0], p2[1]), fill=(0, 160, 255), width=1)

    label = f"score={result.score:.3f} matched={len(result.matched_pairs)} accepted={result.accepted}"
    draw.text((12, 8), label, fill=(40, 240, 40))
    return np.array(canvas)
