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

from fingerprint_recognition.deep_learning import deep_rect_roi, deep_soft_mask_roi, discover_samples, save_image_array, write_sample_manifest
from fingerprint_recognition.pipeline import PipelineConfig, process_fingerprint


def safe_name(value: str) -> str:
    return value.replace("\\", "_").replace("/", "_").replace(":", "_")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export normalized fingerprint ROI images for deep learning.")
    parser.add_argument("--datasets-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data" / "processed" / "deep")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifests" / "deep_samples.csv")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--stage", choices=["aligned", "normalized", "enhanced", "deep_rect", "deep_soft_mask"], default="normalized")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    samples = discover_samples(args.datasets_root)
    if args.max_images is not None:
        samples = samples[: args.max_images]

    cfg = PipelineConfig(roi_size=(320, 320))
    rows: list[dict[str, str]] = []
    failures: list[dict[str, str]] = []
    for index, sample in enumerate(samples, start=1):
        rel_identity = safe_name(sample.identity)
        out_name = f"{sample.source_path.stem}.png"
        out_path = args.output_root / rel_identity / out_name
        try:
            if not out_path.exists() or not args.skip_existing:
                result = process_fingerprint(sample.source_path, cfg)
                if args.stage == "deep_rect":
                    image = deep_rect_roi(result.aligned, clahe_clip=cfg.clahe_clip, clahe_grid=cfg.clahe_grid)
                elif args.stage == "deep_soft_mask":
                    image = deep_soft_mask_roi(result.aligned, result.mask, clahe_clip=cfg.clahe_clip, clahe_grid=cfg.clahe_grid)
                else:
                    image = getattr(result, args.stage)
                save_image_array(image, out_path, size=args.size)
            rows.append(
                {
                    "source_path": str(sample.source_path),
                    "processed_path": str(out_path),
                    "identity": sample.identity,
                    "impression": str(sample.impression),
                    "dataset": sample.dataset,
                }
            )
        except Exception as exc:  # keep batch export useful when one image is broken
            failures.append({"path": str(sample.source_path), "error": str(exc)})
        if index % 100 == 0 or index == len(samples):
            print(f"processed {index}/{len(samples)} images, failures={len(failures)}")

    write_sample_manifest(rows, args.manifest)
    report = {
        "datasets_root": str(args.datasets_root),
        "output_root": str(args.output_root),
        "manifest": str(args.manifest),
        "stage": args.stage,
        "size": args.size,
        "samples": len(rows),
        "failures": failures,
    }
    report_path = args.manifest.with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
