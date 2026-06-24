from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import torch
    from torch import nn
    from torch.utils.data import Dataset
except ImportError as exc:  # pragma: no cover
    raise ImportError("PyTorch is required for the deep learning pipeline.") from exc

try:
    from torchvision import models
except Exception:  # pragma: no cover
    models = None

from .deep_learning import ManifestRow, read_pair_manifest


@dataclass
class EvalMetrics:
    threshold: float
    accuracy: float
    same_accuracy: float
    different_accuracy: float
    precision: float
    f1: float
    tp: int
    fp: int
    tn: int
    fn: int


class PairDataset(Dataset):
    def __init__(self, manifest_csv: str | Path, split: str, augment: bool = False):
        self.rows = read_pair_manifest(manifest_csv, split=split)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image_a = self._read_image(row.image_a)
        image_b = self._read_image(row.image_b)
        if self.augment:
            image_a = self._augment(image_a)
            image_b = self._augment(image_b)
        label = torch.tensor(float(row.label), dtype=torch.float32)
        return image_a, image_b, label

    @staticmethod
    def _read_image(path: str) -> torch.Tensor:
        image = Image.open(path).convert("L")
        arr = np.asarray(image, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        return torch.from_numpy(arr[None, :, :])

    @staticmethod
    def _augment(image: torch.Tensor) -> torch.Tensor:
        if torch.rand(()) < 0.5:
            shift_y = int(torch.randint(-8, 9, ()).item())
            shift_x = int(torch.randint(-8, 9, ()).item())
            image = torch.roll(image, shifts=(shift_y, shift_x), dims=(1, 2))
        if torch.rand(()) < 0.6:
            gain = 0.90 + float(torch.rand(()) * 0.20)
            bias = float((torch.rand(()) - 0.5) * 0.18)
            image = torch.clamp(image * gain + bias, -1.0, 1.0)
        if torch.rand(()) < 0.25:
            h, w = image.shape[-2:]
            cut = int(torch.randint(max(8, h // 18), max(9, h // 9), ()).item())
            y = int(torch.randint(0, max(1, h - cut), ()).item())
            x = int(torch.randint(0, max(1, w - cut), ()).item())
            image = image.clone()
            image[:, y : y + cut, x : x + cut] = -1.0
        return image


class TinyBackbone(nn.Module):
    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(1, 32),
            nn.MaxPool2d(2),
            _conv_block(32, 64),
            nn.MaxPool2d(2),
            _conv_block(64, 128),
            nn.MaxPool2d(2),
            _conv_block(128, 192),
            nn.AdaptiveAvgPool2d(1),
        )
        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(192, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.embedding(x)
        return nn.functional.normalize(x, dim=1)


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )


class ResNet18Backbone(nn.Module):
    def __init__(self, embedding_dim: int = 128):
        super().__init__()
        if models is None:
            raise RuntimeError("torchvision is not available; use --backbone tiny instead.")
        net = models.resnet18(weights=None)
        net.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        in_features = net.fc.in_features
        net.fc = nn.Identity()
        self.features = net
        self.embedding = nn.Sequential(
            nn.Linear(in_features, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.embedding(x)
        return nn.functional.normalize(x, dim=1)


class SiameseVerifier(nn.Module):
    def __init__(self, backbone: str = "tiny", embedding_dim: int = 128):
        super().__init__()
        if backbone == "resnet18":
            self.backbone = ResNet18Backbone(embedding_dim)
        elif backbone == "tiny":
            self.backbone = TinyBackbone(embedding_dim)
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        self.head = nn.Sequential(
            nn.Linear(embedding_dim * 2, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(128, 1),
        )

    def forward(self, image_a: torch.Tensor, image_b: torch.Tensor) -> torch.Tensor:
        emb_a = self.backbone(image_a)
        emb_b = self.backbone(image_b)
        features = torch.cat([torch.abs(emb_a - emb_b), emb_a * emb_b], dim=1)
        return self.head(features).squeeze(1)


def evaluate_scores(labels: list[int], scores: list[float], threshold: float) -> EvalMetrics:
    y_true = np.asarray(labels, dtype=np.int32)
    y_pred = (np.asarray(scores, dtype=np.float32) >= threshold).astype(np.int32)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    total = max(1, tp + fp + tn + fn)
    same_total = max(1, tp + fn)
    diff_total = max(1, tn + fp)
    precision = tp / max(1, tp + fp)
    recall = tp / same_total
    return EvalMetrics(
        threshold=threshold,
        accuracy=(tp + tn) / total,
        same_accuracy=recall,
        different_accuracy=tn / diff_total,
        precision=precision,
        f1=2.0 * precision * recall / max(1e-8, precision + recall),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


def find_balanced_threshold(labels: list[int], scores: list[float]) -> EvalMetrics:
    candidates = np.linspace(0.05, 0.95, 181)
    metrics = [evaluate_scores(labels, scores, float(t)) for t in candidates]
    return max(metrics, key=lambda m: (min(m.same_accuracy, m.different_accuracy), m.accuracy))


@torch.no_grad()
def predict_manifest(model: nn.Module, loader, device: torch.device) -> tuple[list[int], list[float]]:
    model.eval()
    labels: list[int] = []
    scores: list[float] = []
    for image_a, image_b, label in loader:
        image_a = image_a.to(device)
        image_b = image_b.to(device)
        logits = model(image_a, image_b)
        prob = torch.sigmoid(logits).detach().cpu().numpy().tolist()
        scores.extend(float(v) for v in prob)
        labels.extend(int(v) for v in label.numpy().tolist())
    return labels, scores

