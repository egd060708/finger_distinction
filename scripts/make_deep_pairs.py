from __future__ import annotations

import argparse
import json
import site
import sys
from pathlib import Path

if site.USER_SITE in sys.path:
    sys.path.remove(site.USER_SITE)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fingerprint_recognition.deep_learning import build_pair_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build same/different pair manifests for Siamese training.")
    parser.add_argument("--samples", type=Path, default=ROOT / "data" / "manifests" / "deep_samples.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "manifests" / "deep_pairs.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--negative-multiplier", type=float, default=2.0)
    args = parser.parse_args()

    stats = build_pair_manifest(
        args.samples,
        args.output,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        negative_multiplier=args.negative_multiplier,
    )
    stats_path = args.output.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
