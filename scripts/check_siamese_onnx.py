from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fingerprint_recognition.deep_model import SiameseVerifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare PyTorch and ONNX Siamese outputs.")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "normalized_tiny" / "fingerprint_siamese.pt")
    parser.add_argument("--onnx", type=Path, default=ROOT / "models" / "normalized_tiny" / "fingerprint_siamese.onnx")
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu")
    model = SiameseVerifier(
        backbone=str(payload.get("backbone", "tiny")),
        embedding_dim=int(payload.get("embedding_dim", 128)),
    )
    model.load_state_dict(payload["model_state"])
    model.eval()

    rng = np.random.default_rng(2026)
    image_a = rng.standard_normal((2, 1, 224, 224), dtype=np.float32)
    image_b = rng.standard_normal((2, 1, 224, 224), dtype=np.float32)

    with torch.no_grad():
        torch_out = model(torch.from_numpy(image_a), torch.from_numpy(image_b)).numpy()

    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {"image_a": image_a, "image_b": image_b})[0]

    max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))
    print(f"onnx: {args.onnx}")
    print(f"torch_out: {torch_out.tolist()}")
    print(f"onnx_out: {ort_out.tolist()}")
    print(f"max_abs_diff: {max_abs_diff:.8f}")
    if max_abs_diff > 1e-4:
        raise SystemExit("ONNX output differs from PyTorch output")


if __name__ == "__main__":
    main()
