
# Plant Disease Detection Using Explainable AI

## Project Overview

This project aims to develop an Explainable AI (XAI) system for detecting plant diseases from leaf images. Deep learning techniques are used to classify plant diseases, while explainability methods help visualize the image regions influencing the model's predictions.

## Dataset

The project uses the PlantVillage dataset.

- Selected plant species: Tomato, Potato, and Corn
- Number of classes: 17
- Image type: RGB leaf images

## Methodology

The project follows these main stages:

1. Dataset selection and preprocessing
2. Image classification using ResNet18
3. Model training and evaluation
4. Explainability using Grad-CAM
5. Visualization and interpretation of model predictions

## Repository Structure

- `data/` – Dataset information and split files
- `notebooks/` – Project implementation notebooks
- `src/` – Python source code
- `results/` – Experimental results and visualizations
- `reports/` – Project reports

## Team Responsibilities

- reem: Dataset and Preprocessing
- layan: Model Architecture and Implementation
- aseel: Training Strategy and Optimization
- nasser 4: Explainability using Grad-CAM

## Technologies

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab

## Dataset Source

[PlantVillage Dataset – GitHub](https://github.com/spMohanty/PlantVillage-Dataset)

