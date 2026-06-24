from __future__ import annotations

import argparse
import csv
import site
import sys
from pathlib import Path

if site.ENABLE_USER_SITE and site.USER_SITE in sys.path:
    sys.path.remove(site.USER_SITE)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fingerprint_recognition.workflow import compare_fingerprints, collect_dataset_images, fvc_identity, process_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate one flat fingerprint dataset folder.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "evaluation" / "dataset_summary.csv")
    parser.add_argument("--max-fingers", type=int, default=None)
    parser.add_argument("--impressions", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.30, 0.35, 0.40, 0.44, 0.48])
    parser.add_argument("--match-mode", choices=["balanced", "strict"], default="balanced")
    return parser.parse_args()


def metrics(rows: list[tuple[bool, float]], threshold: float) -> dict:
    tp = fp = tn = fn = 0
    for same, score in rows:
        pred = score >= threshold
        if pred and same:
            tp += 1
        elif pred and not same:
            fp += 1
        elif not pred and not same:
            tn += 1
        else:
            fn += 1
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    accuracy = (tp + tn) / max(len(rows), 1)
    balanced_accuracy = (recall + specificity) / 2
    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def main() -> None:
    args = parse_args()
    paths = collect_dataset_images(args.dataset, max_fingers=args.max_fingers, impressions=args.impressions)
    processed = {}
    for path in paths:
        processed[path] = process_image(path)
        print(f"processed {path.name}: minutiae={len(processed[path].minutiae)}")

    rows: list[tuple[bool, float]] = []
    for i, path_a in enumerate(paths):
        for path_b in paths[i + 1 :]:
            same = fvc_identity(path_a)[0] == fvc_identity(path_b)[0]
            score = compare_fingerprints(processed[path_a], processed[path_b], threshold=0.0, mode=args.match_mode).match.score
            rows.append((same, score))

    same_scores = [score for same, score in rows if same]
    diff_scores = [score for same, score in rows if not same]
    summaries = []
    for threshold in args.thresholds:
        item = metrics(rows, threshold)
        item.update(
            {
                "dataset": str(args.dataset),
                "images": len(paths),
                "pairs": len(rows),
                "same_mean": sum(same_scores) / max(len(same_scores), 1),
                "different_mean": sum(diff_scores) / max(len(diff_scores), 1),
            }
        )
        summaries.append(item)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "images",
        "pairs",
        "threshold",
        "same_mean",
        "different_mean",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "tp",
        "fp",
        "tn",
        "fn",
    ]
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
