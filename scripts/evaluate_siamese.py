from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from torch.utils.data import DataLoader

from fingerprint_recognition.deep_model import PairDataset, SiameseVerifier, evaluate_scores, predict_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained Siamese fingerprint verifier.")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "fingerprint_siamese.pt")
    parser.add_argument("--pairs", type=Path, default=ROOT / "data" / "manifests" / "deep_pairs.csv")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu")
    threshold = float(args.threshold if args.threshold is not None else payload["threshold"])
    model = SiameseVerifier(backbone=payload["backbone"], embedding_dim=int(payload["embedding_dim"]))
    model.load_state_dict(payload["model_state"])
    device = torch.device(args.device)
    model.to(device)

    dataset = PairDataset(args.pairs, args.split, augment=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    labels, scores = predict_manifest(model, loader, device)
    metrics = evaluate_scores(labels, scores, threshold)
    report = {
        "split": args.split,
        "threshold": threshold,
        "accuracy": metrics.accuracy,
        "same_accuracy": metrics.same_accuracy,
        "different_accuracy": metrics.different_accuracy,
        "precision": metrics.precision,
        "f1": metrics.f1,
        "tp": metrics.tp,
        "fp": metrics.fp,
        "tn": metrics.tn,
        "fn": metrics.fn,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
