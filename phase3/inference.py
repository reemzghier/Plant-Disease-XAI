"""Inference utilities for the plant disease classification application."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models

PROJECT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = PROJECT_DIR.parent

if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.gradcam import (  # noqa: E402
    TEST_TRANSFORM,
    GradCAM,
    load_class_mapping,
    overlay_heatmap,
    short_name,
)

DEFAULT_CHECKPOINT = REPOSITORY_ROOT / "results" / "best_resnet18.pth"
DEFAULT_MAPPING = REPOSITORY_ROOT / "data" / "class_mapping.json"

EXPECTED_SHA256 = (
    "123f7e6b34bdaff69b96ad8a431867d4cb7d6c4c142a6ff0b21f748b6ee1b7f1"
)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 fingerprint of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PlantDiseasePredictor:
    """Load the trained ResNet18 model and predict diseases from leaf images."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
        mapping_path: str | Path = DEFAULT_MAPPING,
        device: str | None = None,
        verify_checkpoint: bool = True,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.mapping_path = Path(mapping_path)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found: {self.checkpoint_path}. "
                "Place best_resnet18.pth in the repository's results folder."
            )
        if not self.mapping_path.is_file():
            raise FileNotFoundError(
                f"Class mapping not found: {self.mapping_path}."
            )

        self.checkpoint_sha256 = sha256_file(self.checkpoint_path)
        if verify_checkpoint and self.checkpoint_sha256 != EXPECTED_SHA256:
            raise RuntimeError(
                "The model checkpoint does not match the expected final model. "
                f"Expected SHA-256: {EXPECTED_SHA256}; "
                f"received: {self.checkpoint_sha256}."
            )

        self.class_to_idx, self.class_names = load_class_mapping(self.mapping_path)
        if len(self.class_names) != 17:
            raise ValueError(
                f"Expected 17 classes, but found {len(self.class_names)}."
            )

        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, len(self.class_names))

        try:
            state_dict = torch.load(
                self.checkpoint_path,
                map_location=self.device,
                weights_only=True,
            )
        except TypeError:
            state_dict = torch.load(self.checkpoint_path, map_location=self.device)

        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, image: Image.Image) -> dict[str, Any]:
        """Return the predicted class, top-three probabilities, and Grad-CAM overlay."""
        if image is None:
            raise ValueError("Please upload a leaf image.")

        rgb_image = image.convert("RGB")
        resized_image = rgb_image.resize(
            (224, 224), Image.Resampling.BILINEAR
        )
        image_tensor = TEST_TRANSFORM(rgb_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(image_tensor)
            probabilities = torch.softmax(logits, dim=1)[0]

        top_probabilities, top_indices = torch.topk(probabilities, k=3)
        predicted_index = int(top_indices[0].item())
        predicted_name = short_name(self.class_names[predicted_index])
        confidence = float(probabilities[predicted_index].item())

        top_three = {
            short_name(self.class_names[int(index.item())]): float(score.item())
            for score, index in zip(top_probabilities, top_indices)
        }

        with GradCAM(self.model, self.model.layer4[-1]) as gradcam:
            heatmaps, _, _ = gradcam(image_tensor, class_idx=predicted_index)

        rgb_array = np.asarray(resized_image, dtype=np.float32) / 255.0
        overlay = overlay_heatmap(rgb_array, heatmaps[0], alpha=0.45)
        overlay_uint8 = np.clip(overlay * 255.0, 0, 255).astype(np.uint8)

        return {
            "prediction": f"{predicted_name} ({confidence * 100:.2f}%)",
            "predicted_class": predicted_name,
            "confidence": confidence,
            "top_three": top_three,
            "gradcam_overlay": overlay_uint8,
        }
