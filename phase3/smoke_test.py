"""Run a quick check of the prediction and Grad-CAM pipeline."""

from __future__ import annotations

import argparse

from PIL import Image

from inference import PlantDiseasePredictor


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check prediction and Grad-CAM generation for a leaf image."
    )
    parser.add_argument(
        "image",
        help="Path to a leaf image to use for the test.",
    )
    args = parser.parse_args()

    predictor = PlantDiseasePredictor()

    with Image.open(args.image) as image:
        result = predictor.predict(image)

    print(f"Checkpoint SHA-256: {predictor.checkpoint_sha256}")
    print(f"Prediction: {result['prediction']}")
    print("Top three probabilities:")
    for class_name, probability in result["top_three"].items():
        print(f"  {class_name}: {probability * 100:.2f}%")

    print(f"Grad-CAM output shape: {result['gradcam_overlay'].shape}")
    print("Inference and Grad-CAM test completed successfully.")


if __name__ == "__main__":
    main()
