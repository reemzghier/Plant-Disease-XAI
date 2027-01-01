# Plant Disease Detection Demo

## Overview

This application provides an interactive interface for classifying tomato,
potato, and corn leaf images using the trained 17-class ResNet18 model. For
each uploaded image, it displays the predicted disease, the three highest
class probabilities, and a Grad-CAM visualization.

## Files

- `app.py` — launches the Gradio interface.
- `inference.py` — loads the trained model, preprocesses images, generates
  predictions, and creates Grad-CAM visualizations.
- `smoke_test.py` — runs a command-line check of prediction and Grad-CAM.
- `requirements.txt` — lists the Python dependencies for the demo.

## Required project files

The application uses the existing project files:

- `data/class_mapping.json`
- `src/gradcam.py`
- `results/best_resnet18.pth`

The trained checkpoint is not stored in Git because model files are excluded
by the repository's `.gitignore`. Obtain the final checkpoint from the
project's designated storage location and place it in the repository's
`results/` directory.

The application checks the checkpoint's SHA-256 fingerprint before loading it.

## Installation

Run these commands from the repository's root directory:

```bash
pip install -r phase3/requirements.txt
```

## Launch the application

From the repository's root directory:

```bash
python phase3/app.py
```

Gradio prints a local URL, usually `http://127.0.0.1:7860`.

To create a temporary public link for a Google Colab demonstration, run:

```bash
python phase3/app.py --share
```

Keep the Colab runtime running while using the generated link.

## Run the inference test

From the repository's root directory, provide the path to a leaf image:

```bash
python phase3/smoke_test.py path/to/leaf_image.jpg
```

The test reports the checkpoint fingerprint, predicted class, top three
probabilities, and Grad-CAM output dimensions.

## Notes and limitations

- The application performs inference only; it does not train the model.
- Image preprocessing and Grad-CAM are reused from the project implementation.
- Grad-CAM provides a coarse visual explanation and is not a precise lesion
  segmentation.
- The model was trained using PlantVillage images. Performance on field
  photographs with different backgrounds, lighting, blur, or occlusion is
  not guaranteed.
