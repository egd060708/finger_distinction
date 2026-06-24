from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from torch import nn
from torch.utils.data import DataLoader

from fingerprint_recognition.deep_model import (
    PairDataset,
    SiameseVerifier,
    evaluate_scores,
    find_balanced_threshold,
    predict_manifest,
)


def metrics_to_dict(metrics) -> dict[str, float | int]:
    return {
        "threshold": metrics.threshold,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume training a Siamese CNN fingerprint verifier.")
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "models" / "soft_mask_tiny" / "fingerprint_siamese_soft_mask_tiny.pt")
    parser.add_argument("--pairs", type=Path,
                        default=ROOT / "data" / "manifests" / "deep_soft_mask_pairs.csv")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "models" / "soft_mask_tiny" / "fingerprint_siamese_soft_mask_tiny.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    backbone = ckpt["backbone"]
    embedding_dim = ckpt["embedding_dim"]
    print(f"Checkpoint: backbone={backbone}, embedding_dim={embedding_dim}")
    print(f"Previous val_metrics: accuracy={ckpt['val_metrics']['accuracy']:.4f}, "
          f"same={ckpt['val_metrics']['same_accuracy']:.4f}, "
          f"diff={ckpt['val_metrics']['different_accuracy']:.4f}")

    # Data
    train_ds = PairDataset(args.pairs, "train", augment=True)
    val_ds = PairDataset(args.pairs, "val", augment=False)
    test_ds = PairDataset(args.pairs, "test", augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers)
    print(f"Data: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    # Model
    model = SiameseVerifier(backbone=backbone, embedding_dim=embedding_dim).to(device)
    model.load_state_dict(ckpt["model_state"])
    print("Model loaded successfully.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    # Track best (start from previous best)
    best_score = min(ckpt["val_metrics"]["same_accuracy"],
                     ckpt["val_metrics"]["different_accuracy"])
    best_payload = {
        "model_state": {k: v.cpu().clone() for k, v in ckpt["model_state"].items()},
        "backbone": backbone,
        "embedding_dim": embedding_dim,
        "threshold": ckpt["threshold"],
        "val_metrics": ckpt["val_metrics"],
    }
    history: list[dict[str, float]] = []

    args.output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for image_a, image_b, label in train_loader:
            image_a = image_a.to(device)
            image_b = image_b.to(device)
            label = label.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(image_a, image_b)
            loss = loss_fn(logits, label)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * int(label.numel())

        val_labels, val_scores = predict_manifest(model, val_loader, device)
        val_metrics = find_balanced_threshold(val_labels, val_scores)
        train_loss = running_loss / max(1, len(train_ds))
        score = min(val_metrics.same_accuracy, val_metrics.different_accuracy)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_accuracy": val_metrics.accuracy,
                "val_same_accuracy": val_metrics.same_accuracy,
                "val_different_accuracy": val_metrics.different_accuracy,
                "val_threshold": val_metrics.threshold,
            }
        )
        print(
            f"epoch {epoch:03d} loss={train_loss:.4f} "
            f"val_acc={val_metrics.accuracy:.4f} "
            f"same={val_metrics.same_accuracy:.4f} diff={val_metrics.different_accuracy:.4f} "
            f"thr={val_metrics.threshold:.3f}"
        )
        if score > best_score:
            best_score = score
            best_payload = {
                "model_state": {k: v.cpu().clone() for k, v in model.state_dict().items()},
                "backbone": backbone,
                "embedding_dim": embedding_dim,
                "threshold": val_metrics.threshold,
                "val_metrics": metrics_to_dict(val_metrics),
            }
            torch.save(best_payload, args.output)
            print(f"  => saved best checkpoint (score={score:.4f})")

    if best_payload is None:
        raise RuntimeError("Training did not produce a checkpoint.")
    model.load_state_dict(best_payload["model_state"])
    test_labels, test_scores = predict_manifest(model, test_loader, device)
    test_metrics = evaluate_scores(test_labels, test_scores, float(best_payload["threshold"]))
    report = {
        "checkpoint": str(args.output),
        "backbone": backbone,
        "embedding_dim": embedding_dim,
        "threshold": float(best_payload["threshold"]),
        "val_metrics": best_payload["val_metrics"],
        "test_metrics": metrics_to_dict(test_metrics),
        "history": history,
    }
    report_path = args.output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"val_metrics": report["val_metrics"],
                      "test_metrics": report["test_metrics"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
