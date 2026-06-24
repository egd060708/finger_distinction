from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_command(command: list[str]) -> subprocess.CompletedProcess[str]:
    print("\n> " + " ".join(command), flush=True)
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    result.check_returncode()
    return result


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deep ROI and Siamese experiments serially.")
    parser.add_argument("--stages", nargs="+", default=["deep_rect", "deep_soft_mask"], choices=["normalized", "deep_rect", "deep_soft_mask"])
    parser.add_argument("--backbones", nargs="+", default=["tiny", "resnet18"], choices=["tiny", "resnet18"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--resnet18-epochs", type=int, default=None)
    parser.add_argument("--tiny-batch-size", type=int, default=32)
    parser.add_argument("--resnet18-batch-size", type=int, default=8)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--negative-multiplier", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "deep_experiments")
    parser.add_argument("--skip-existing-roi", action="store_true")
    parser.add_argument("--skip-normalized-tiny", action="store_true")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = args.output_root / timestamp
    run_root.mkdir(parents=True, exist_ok=True)
    write_json(run_root / "config.json", vars(args) | {"output_root": str(args.output_root), "run_root": str(run_root)})

    summaries: list[dict[str, str | int | float]] = []
    for backbone in args.backbones:
        for stage in args.stages:
            if args.skip_normalized_tiny and stage == "normalized" and backbone == "tiny":
                print("\nSkipping normalized_tiny because --skip-normalized-tiny is set.", flush=True)
                continue
            experiment = f"{stage}_{backbone}"
            exp_root = run_root / experiment
            processed_root = exp_root / "processed"
            samples_csv = exp_root / "deep_samples.csv"
            pairs_csv = exp_root / "deep_pairs.csv"
            checkpoint = exp_root / f"fingerprint_siamese_{experiment}.pt"
            eval_json = exp_root / "eval_test.json"

            export_cmd = [
                sys.executable,
                "scripts/export_deep_dataset.py",
                "--stage",
                stage,
                "--size",
                str(args.size),
                "--output-root",
                str(processed_root),
                "--manifest",
                str(samples_csv),
            ]
            if args.max_images is not None:
                export_cmd.extend(["--max-images", str(args.max_images)])
            if args.skip_existing_roi:
                export_cmd.append("--skip-existing")
            run_command(export_cmd)

            run_command(
                [
                    sys.executable,
                    "scripts/make_deep_pairs.py",
                    "--samples",
                    str(samples_csv),
                    "--output",
                    str(pairs_csv),
                    "--negative-multiplier",
                    str(args.negative_multiplier),
                    "--seed",
                    str(args.seed),
                ]
            )

            epochs = args.resnet18_epochs if backbone == "resnet18" and args.resnet18_epochs is not None else args.epochs
            batch_size = args.resnet18_batch_size if backbone == "resnet18" else args.tiny_batch_size
            train_cmd = [
                sys.executable,
                "scripts/train_siamese.py",
                "--pairs",
                str(pairs_csv),
                "--output",
                str(checkpoint),
                "--backbone",
                backbone,
                "--epochs",
                str(epochs),
                "--batch-size",
                str(batch_size),
                "--seed",
                str(args.seed),
            ]
            if args.device is not None:
                train_cmd.extend(["--device", args.device])
            run_command(train_cmd)

            eval_cmd = [
                sys.executable,
                "scripts/evaluate_siamese.py",
                "--checkpoint",
                str(checkpoint),
                "--pairs",
                str(pairs_csv),
                "--split",
                "test",
            ]
            if args.device is not None:
                eval_cmd.extend(["--device", args.device])
            eval_result = run_command(eval_cmd)
            metrics = json.loads(eval_result.stdout)
            write_json(eval_json, metrics)

            report = load_json(checkpoint.with_suffix(".report.json"))
            row = {
                "experiment": experiment,
                "stage": stage,
                "backbone": backbone,
                "epochs": epochs,
                "batch_size": batch_size,
                "checkpoint": str(checkpoint),
                "threshold": metrics["threshold"],
                "accuracy": metrics["accuracy"],
                "same_accuracy": metrics["same_accuracy"],
                "different_accuracy": metrics["different_accuracy"],
                "precision": metrics["precision"],
                "f1": metrics["f1"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "tn": metrics["tn"],
                "fn": metrics["fn"],
                "best_val_same_accuracy": report["val_metrics"]["same_accuracy"],
                "best_val_different_accuracy": report["val_metrics"]["different_accuracy"],
            }
            summaries.append(row)
            write_summary(run_root, summaries)

    print(f"\nExperiment summary: {run_root / 'summary.csv'}")


def write_summary(run_root: Path, rows: list[dict[str, str | int | float]]) -> None:
    if not rows:
        return
    summary_csv = run_root / "summary.csv"
    summary_json = run_root / "summary.json"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(summary_json, {"experiments": rows})


if __name__ == "__main__":
    main()
