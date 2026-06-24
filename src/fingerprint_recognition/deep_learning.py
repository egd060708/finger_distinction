from __future__ import annotations

import csv
import itertools
import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from PIL import Image
from skimage import exposure, morphology

IMAGE_SUFFIXES = {".tif", ".tiff", ".bmp", ".png", ".jpg", ".jpeg"}


@dataclass(frozen=True)
class FingerprintSample:
    source_path: Path
    identity: str
    impression: int
    dataset: str


@dataclass(frozen=True)
class ManifestRow:
    split: str
    image_a: str
    image_b: str
    label: int
    identity_a: str
    identity_b: str
    dataset_a: str
    dataset_b: str


def parse_deep_identity(path: str | Path, dataset_root: str | Path) -> tuple[str, int, str]:
    """Return identity, impression index, and dataset name for known fingerprint layouts."""
    path = Path(path)
    dataset_root = Path(dataset_root)
    rel = path.relative_to(dataset_root)
    parts = rel.parts
    dataset = parts[0] if len(parts) > 1 else path.parent.name
    parent_key = "/".join(parts[:-1]) if len(parts) > 1 else path.parent.name
    numbers = re.findall(r"\d+", path.stem)

    if len(numbers) >= 3 and dataset in {"CrossMatch_Sample_DB", "UareU_sample_DB"}:
        identity_token = f"{numbers[0]}_{numbers[1]}"
        impression = int(numbers[2])
    elif len(numbers) >= 2:
        identity_token = numbers[0]
        impression = int(numbers[1])
    else:
        identity_token = path.stem
        impression = 0

    return f"{parent_key}/{identity_token}", impression, dataset


def discover_samples(dataset_root: str | Path) -> list[FingerprintSample]:
    root = Path(dataset_root)
    samples: list[FingerprintSample] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        identity, impression, dataset = parse_deep_identity(path, root)
        samples.append(FingerprintSample(path, identity, impression, dataset))
    return samples


def identity_groups(samples: list[FingerprintSample]) -> dict[str, list[FingerprintSample]]:
    grouped: dict[str, list[FingerprintSample]] = {}
    for sample in samples:
        grouped.setdefault(sample.identity, []).append(sample)
    return {
        identity: sorted(items, key=lambda s: (s.impression, s.source_path.name))
        for identity, items in grouped.items()
        if len(items) >= 2
    }


def split_identities(
    groups: dict[str, list[FingerprintSample]],
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict[str, list[str]]:
    identities = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(identities)
    train_end = int(len(identities) * train_ratio)
    val_end = train_end + int(len(identities) * val_ratio)
    return {
        "train": sorted(identities[:train_end]),
        "val": sorted(identities[train_end:val_end]),
        "test": sorted(identities[val_end:]),
    }


def save_image_array(image: np.ndarray, path: str | Path, size: int = 224) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pil = Image.fromarray(image).convert("L")
    if pil.size != (size, size):
        pil = pil.resize((size, size), Image.Resampling.BILINEAR)
    pil.save(path)


def deep_rect_roi(aligned: np.ndarray, clahe_clip: float = 2.0, clahe_grid: tuple[int, int] = (8, 8)) -> np.ndarray:
    """Make a CNN-friendly rectangular ROI without hard foreground masking."""
    image = _normalize_full_roi(aligned)
    image = exposure.equalize_adapthist(
        image,
        kernel_size=clahe_grid,
        clip_limit=clahe_clip / 100.0,
    )
    return (image * 255).astype(np.uint8)


def deep_soft_mask_roi(
    aligned: np.ndarray,
    mask: np.ndarray,
    clahe_clip: float = 2.0,
    clahe_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Make a soft foreground ROI that avoids jagged black mask boundaries."""
    smooth_mask = morphology.binary_closing(mask, morphology.disk(13))
    smooth_mask = morphology.binary_dilation(smooth_mask, morphology.disk(9))
    smooth_mask = morphology.remove_small_holes(smooth_mask, area_threshold=4096)
    smooth_mask = morphology.remove_small_objects(smooth_mask, min_size=1024)
    if not np.any(smooth_mask):
        return deep_rect_roi(aligned, clahe_clip=clahe_clip, clahe_grid=clahe_grid)

    image_f = aligned.astype(np.float32)
    foreground = image_f[smooth_mask]
    fill = float(np.median(foreground)) if foreground.size else float(np.median(image_f))
    blurred = ndi.gaussian_filter(image_f, sigma=7.0)
    background = 0.65 * blurred + 0.35 * fill
    soft = ndi.gaussian_filter(smooth_mask.astype(np.float32), sigma=5.0)
    soft = np.clip(soft, 0.0, 1.0)
    blended = image_f * soft + background * (1.0 - soft)
    return deep_rect_roi(np.clip(blended, 0, 255).astype(np.uint8), clahe_clip=clahe_clip, clahe_grid=clahe_grid)


def _normalize_full_roi(image: np.ndarray) -> np.ndarray:
    image_f = image.astype(np.float32)
    nonzero = image_f[image_f > 0]
    region = nonzero if nonzero.size > image_f.size * 0.05 else image_f.reshape(-1)
    mean = float(region.mean())
    std = float(region.std()) or 1.0
    normalized = np.clip((image_f - mean) / std, -3.0, 3.0)
    normalized = (normalized + 3.0) / 6.0
    return normalized.astype(np.float32)


def write_sample_manifest(rows: list[dict[str, str]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["source_path", "processed_path", "identity", "impression", "dataset"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_sample_manifest(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _processed_groups(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["identity"], []).append(row)
    return {k: sorted(v, key=lambda r: (int(r.get("impression") or 0), r["processed_path"])) for k, v in grouped.items() if len(v) >= 2}


def _sample_negatives(
    positive_count: int,
    identities: list[str],
    groups: dict[str, list[dict[str, str]]],
    rng: random.Random,
    negative_multiplier: float,
) -> list[tuple[dict[str, str], dict[str, str]]]:
    if len(identities) < 2 or positive_count <= 0:
        return []
    target = max(1, int(round(positive_count * negative_multiplier)))
    by_dataset: dict[str, list[str]] = {}
    for identity in identities:
        dataset = groups[identity][0]["dataset"]
        by_dataset.setdefault(dataset, []).append(identity)

    pairs: set[tuple[str, str]] = set()
    negatives: list[tuple[dict[str, str], dict[str, str]]] = []
    attempts = 0
    max_attempts = target * 50 + 1000
    while len(negatives) < target and attempts < max_attempts:
        attempts += 1
        if rng.random() < 0.75:
            candidates = [ids for ids in by_dataset.values() if len(ids) >= 2]
            pool = rng.choice(candidates) if candidates else identities
            id_a, id_b = rng.sample(pool, 2)
        else:
            id_a, id_b = rng.sample(identities, 2)
        row_a = rng.choice(groups[id_a])
        row_b = rng.choice(groups[id_b])
        key = tuple(sorted((row_a["processed_path"], row_b["processed_path"])))
        if key in pairs:
            continue
        pairs.add(key)
        negatives.append((row_a, row_b))
    return negatives


def build_pair_manifest(
    sample_manifest: str | Path,
    output_csv: str | Path,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    negative_multiplier: float = 2.0,
) -> dict[str, int]:
    rows = read_sample_manifest(sample_manifest)
    groups = _processed_groups(rows)
    splits = split_identities(
        {identity: [] for identity in groups},
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )
    rng = random.Random(seed)
    manifest_rows: list[ManifestRow] = []
    stats: dict[str, int] = {}

    for split, identities in splits.items():
        positives: list[tuple[dict[str, str], dict[str, str]]] = []
        for identity in identities:
            positives.extend(itertools.combinations(groups[identity], 2))
        negatives = _sample_negatives(len(positives), identities, groups, rng, negative_multiplier)

        for row_a, row_b in positives:
            manifest_rows.append(_pair_row(split, row_a, row_b, 1))
        for row_a, row_b in negatives:
            manifest_rows.append(_pair_row(split, row_a, row_b, 0))
        stats[f"{split}_positive"] = len(positives)
        stats[f"{split}_negative"] = len(negatives)
        stats[f"{split}_identities"] = len(identities)

    rng.shuffle(manifest_rows)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ManifestRow.__dataclass_fields__))
        writer.writeheader()
        for row in manifest_rows:
            writer.writerow(row.__dict__)
    return stats


def _pair_row(split: str, row_a: dict[str, str], row_b: dict[str, str], label: int) -> ManifestRow:
    return ManifestRow(
        split=split,
        image_a=row_a["processed_path"],
        image_b=row_b["processed_path"],
        label=label,
        identity_a=row_a["identity"],
        identity_b=row_b["identity"],
        dataset_a=row_a["dataset"],
        dataset_b=row_b["dataset"],
    )


def read_pair_manifest(path: str | Path, split: str | None = None) -> list[ManifestRow]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        rows = [
            ManifestRow(
                split=row["split"],
                image_a=row["image_a"],
                image_b=row["image_b"],
                label=int(row["label"]),
                identity_a=row["identity_a"],
                identity_b=row["identity_b"],
                dataset_a=row["dataset_a"],
                dataset_b=row["dataset_b"],
            )
            for row in csv.DictReader(handle)
        ]
    if split is not None:
        rows = [row for row in rows if row.split == split]
    return rows
