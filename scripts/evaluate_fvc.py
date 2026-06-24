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
    parser = argparse.ArgumentParser(description="Evaluate traditional matcher on FVC DB folders.")
    parser.add_argument("--root", type=Path, default=ROOT / "datasets", help="Dataset root containing FVC2000/FVC2002/FVC2004.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "evaluation" / "fvc_summary.csv")
    parser.add_argument("--max-fingers", type=int, default=5)
    parser.add_argument("--impressions", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--threshold", type=float, default=0.30)
    return parser.parse_args()


def evaluate_db(db_dir: Path, max_fingers: int, impressions: list[int], threshold: float) -> dict:
    paths = collect_dataset_images(db_dir, max_fingers=max_fingers, impressions=impressions)
    processed = {path: process_image(path) for path in paths}
    rows = []
    for i, path_a in enumerate(paths):
        for path_b in paths[i + 1 :]:
            same = fvc_identity(path_a)[0] == fvc_identity(path_b)[0]
            result = compare_fingerprints(processed[path_a], processed[path_b], threshold=threshold).match
            rows.append((same, result.score, result.accepted))

    if not rows:
        return {
            "db": str(db_dir),
            "pairs": 0,
            "same_mean": "",
            "different_mean": "",
            "accuracy": "",
            "precision": "",
            "recall": "",
            "f1": "",
        }

    tp = sum(pred and same for same, _, pred in rows)
    fp = sum(pred and not same for same, _, pred in rows)
    tn = sum((not pred) and (not same) for same, _, pred in rows)
    fn = sum((not pred) and same for same, _, pred in rows)
    same_scores = [score for same, score, _ in rows if same]
    diff_scores = [score for same, score, _ in rows if not same]
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    accuracy = (tp + tn) / len(rows)
    return {
        "db": str(db_dir.relative_to(ROOT)),
        "pairs": len(rows),
        "same_mean": f"{sum(same_scores) / len(same_scores):.4f}" if same_scores else "",
        "different_mean": f"{sum(diff_scores) / len(diff_scores):.4f}" if diff_scores else "",
        "accuracy": f"{accuracy:.4f}",
        "precision": f"{precision:.4f}",
        "recall": f"{recall:.4f}",
        "f1": f"{f1:.4f}",
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def main() -> None:
    args = parse_args()
    db_dirs = []
    for year in ["FVC2000", "FVC2002", "FVC2004"]:
        year_dir = args.root / year
        if year_dir.exists():
            db_dirs.extend(sorted(path for path in year_dir.iterdir() if path.is_dir()))

    summaries = []
    for db_dir in db_dirs:
        print(f"evaluating {db_dir}")
        summaries.append(evaluate_db(db_dir, args.max_fingers, args.impressions, args.threshold))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["db", "pairs", "same_mean", "different_mean", "accuracy", "precision", "recall", "f1", "tp", "fp", "tn", "fn"]
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
