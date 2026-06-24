from __future__ import annotations

import argparse
import csv
import site
import sys
from datetime import datetime
from pathlib import Path

if site.ENABLE_USER_SITE and site.USER_SITE in sys.path:
    sys.path.remove(site.USER_SITE)

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fingerprint_recognition.features import extract_minutiae
from fingerprint_recognition.io_utils import imwrite, save_stages
from fingerprint_recognition.pipeline import PipelineConfig, process_fingerprint
from fingerprint_recognition.workflow import ProcessedFingerprint, compare_fingerprints, collect_dataset_images, fvc_identity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run traditional fingerprint recognition pipeline.")
    parser.add_argument("--dataset", type=Path, help="Directory containing FVC-style .tif images.")
    parser.add_argument("--image-a", type=Path, help="First image for pair matching.")
    parser.add_argument("--image-b", type=Path, help="Second image for pair matching.")
    parser.add_argument("--output", type=Path, default=None, help="Output directory.")
    parser.add_argument("--max-fingers", type=int, default=3, help="Maximum finger identities to process in dataset mode.")
    parser.add_argument("--impressions", type=int, nargs="+", default=[1, 2, 3], help="Impression numbers used in dataset mode.")
    parser.add_argument("--accept-threshold", type=float, default=0.30, help="Hybrid match acceptance threshold.")
    parser.add_argument("--match-mode", choices=["balanced", "strict"], default="balanced", help="Hybrid score mode.")
    return parser.parse_args()


def process_many(paths: list[Path], output: Path, cfg: PipelineConfig):
    processed = {}
    for path in paths:
        result = process_fingerprint(path, cfg)
        minutiae = extract_minutiae(result.skeleton, result.mask)
        save_stages(result, minutiae, output)
        processed[path] = ProcessedFingerprint(result=result, minutiae=minutiae, stages={})
        print(f"processed {path.name}: minutiae={len(minutiae)}")
    return processed


def run_pair(image_a: Path, image_b: Path, output: Path, threshold: float, mode: str) -> None:
    cfg = PipelineConfig()
    processed = process_many([image_a, image_b], output, cfg)
    comparison = compare_fingerprints(processed[image_a], processed[image_b], threshold=threshold, mode=mode)
    match = comparison.match
    canvas = comparison.image
    name = f"{image_a.stem}__{image_b.stem}_match.png"
    imwrite(output / "matches" / name, canvas)
    imwrite(output / "matches" / f"{image_a.stem}__{image_b.stem}_debug_minutiae.png", comparison.debug_image)
    rows = [
        {
            "image_a": image_a.name,
            "image_b": image_b.name,
            "same_finger": fvc_identity(image_a)[0] == fvc_identity(image_b)[0],
            "score": f"{match.score:.4f}",
            "matched_pairs": len(match.matched_pairs),
            "accepted": match.accepted,
        }
    ]
    write_summary(
        output,
        rows,
    )
    write_metrics(output, rows, threshold)
    print(f"match {image_a.name} vs {image_b.name}: score={match.score:.4f}, accepted={match.accepted}")


def run_dataset(dataset: Path, output: Path, max_fingers: int, impressions: list[int], threshold: float, mode: str) -> None:
    cfg = PipelineConfig()
    paths = collect_dataset_images(dataset, max_fingers, impressions)
    if len(paths) < 2:
        raise ValueError(f"Need at least two images in dataset mode: {dataset}")
    processed = process_many(paths, output, cfg)
    rows = []
    for i, path_a in enumerate(paths):
        for path_b in paths[i + 1 :]:
            comparison = compare_fingerprints(processed[path_a], processed[path_b], threshold=threshold, mode=mode)
            match = comparison.match
            same = fvc_identity(path_a)[0] == fvc_identity(path_b)[0]
            rows.append(
                {
                    "image_a": path_a.name,
                    "image_b": path_b.name,
                    "same_finger": same,
                    "score": f"{match.score:.4f}",
                    "matched_pairs": len(match.matched_pairs),
                    "accepted": match.accepted,
                }
            )
            if same or len(rows) <= 8:
                canvas = comparison.image
                name = f"{path_a.stem}__{path_b.stem}_match.png"
                imwrite(output / "matches" / name, canvas)
                imwrite(output / "matches" / f"{path_a.stem}__{path_b.stem}_debug_minutiae.png", comparison.debug_image)
    write_summary(output, rows)
    write_metrics(output, rows, threshold)
    plot_score_distribution(output, rows, threshold)
    same_scores = [float(r["score"]) for r in rows if r["same_finger"]]
    diff_scores = [float(r["score"]) for r in rows if not r["same_finger"]]
    print(f"wrote {len(rows)} pair scores to {output / 'summary.csv'}")
    if same_scores:
        print(f"same-finger mean score: {sum(same_scores) / len(same_scores):.4f}")
    if diff_scores:
        print(f"different-finger mean score: {sum(diff_scores) / len(diff_scores):.4f}")


def write_summary(output: Path, rows: list[dict]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_a", "image_b", "same_finger", "score", "matched_pairs", "accepted"])
        writer.writeheader()
        writer.writerows(rows)


def write_metrics(output: Path, rows: list[dict], threshold: float) -> None:
    if not rows:
        return
    labels = [str(r["same_finger"]).lower() == "true" for r in rows]
    scores = [float(r["score"]) for r in rows]
    candidate_thresholds = sorted(set(scores + [threshold]))
    best = None
    for value in candidate_thresholds:
        preds = [score >= value for score in scores]
        tp = sum(p and y for p, y in zip(preds, labels))
        fp = sum(p and not y for p, y in zip(preds, labels))
        tn = sum((not p) and (not y) for p, y in zip(preds, labels))
        fn = sum((not p) and y for p, y in zip(preds, labels))
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        accuracy = (tp + tn) / max(len(rows), 1)
        item = (f1, accuracy, value, precision, recall, tp, fp, tn, fn)
        if best is None or item > best:
            best = item

    same_scores = [score for score, label in zip(scores, labels) if label]
    diff_scores = [score for score, label in zip(scores, labels) if not label]
    with (output / "metrics.txt").open("w", encoding="utf-8") as handle:
        handle.write("Traditional fingerprint matcher metrics\n")
        handle.write(f"pairs: {len(rows)}\n")
        handle.write(f"configured_threshold: {threshold:.4f}\n")
        if same_scores:
            handle.write(f"same_mean: {sum(same_scores) / len(same_scores):.4f}\n")
        if diff_scores:
            handle.write(f"different_mean: {sum(diff_scores) / len(diff_scores):.4f}\n")
        if best is not None:
            f1, accuracy, value, precision, recall, tp, fp, tn, fn = best
            handle.write(f"best_threshold_by_f1: {value:.4f}\n")
            handle.write(f"best_f1: {f1:.4f}\n")
            handle.write(f"best_accuracy: {accuracy:.4f}\n")
            handle.write(f"best_precision: {precision:.4f}\n")
            handle.write(f"best_recall: {recall:.4f}\n")
            handle.write(f"confusion_at_best: TP={tp}, FP={fp}, TN={tn}, FN={fn}\n")


def plot_score_distribution(output: Path, rows: list[dict], threshold: float) -> None:
    same_scores = [float(r["score"]) for r in rows if str(r["same_finger"]).lower() == "true"]
    diff_scores = [float(r["score"]) for r in rows if str(r["same_finger"]).lower() != "true"]
    if not same_scores or not diff_scores:
        return
    plt.figure(figsize=(7, 4))
    bins = 12
    plt.hist(diff_scores, bins=bins, alpha=0.65, label="different finger", color="#4c78a8")
    plt.hist(same_scores, bins=bins, alpha=0.65, label="same finger", color="#f58518")
    plt.axvline(threshold, color="#54a24b", linestyle="--", linewidth=1.5, label=f"threshold={threshold:.2f}")
    plt.xlabel("match score")
    plt.ylabel("pair count")
    plt.title("Traditional matcher score distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output / "score_distribution.png", dpi=160)
    plt.close()


def main() -> None:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = args.output or ROOT / "outputs" / "traditional" / timestamp
    output.mkdir(parents=True, exist_ok=True)

    if args.image_a and args.image_b:
        run_pair(args.image_a, args.image_b, output, args.accept_threshold, args.match_mode)
    elif args.dataset:
        run_dataset(args.dataset, output, args.max_fingers, args.impressions, args.accept_threshold, args.match_mode)
    else:
        raise SystemExit("Use either --dataset or --image-a/--image-b.")

    print(f"outputs: {output}")


if __name__ == "__main__":
    main()
