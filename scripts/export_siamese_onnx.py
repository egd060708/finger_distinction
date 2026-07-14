from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fingerprint_recognition.deep_model import SiameseVerifier


class SiameseProbability(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, image_a: torch.Tensor, image_b: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(image_a, image_b))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export fingerprint Siamese checkpoint to ONNX.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "models" / "normalized_tiny" / "fingerprint_siamese.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "models" / "normalized_tiny" / "fingerprint_siamese.onnx",
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--probability", action="store_true", help="Export sigmoid probability instead of raw logit.")
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu")
    model = SiameseVerifier(
        backbone=str(payload.get("backbone", "tiny")),
        embedding_dim=int(payload.get("embedding_dim", 128)),
    )
    model.load_state_dict(payload["model_state"])
    model.eval()

    export_model: torch.nn.Module = SiameseProbability(model) if args.probability else model
    export_model.eval()

    image_a = torch.randn(1, 1, 224, 224, dtype=torch.float32)
    image_b = torch.randn(1, 1, 224, 224, dtype=torch.float32)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        export_model,
        (image_a, image_b),
        args.output,
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["image_a", "image_b"],
        output_names=["probability" if args.probability else "logit"],
        dynamic_axes={
            "image_a": {0: "batch"},
            "image_b": {0: "batch"},
            "probability" if args.probability else "logit": {0: "batch"},
        },
    )

    print(f"exported: {args.output}")
    print(f"checkpoint: {args.checkpoint}")
    print(f"output_kind: {'probability' if args.probability else 'logit'}")
    if "threshold" in payload:
        print(f"threshold: {payload['threshold']}")


if __name__ == "__main__":
    main()
