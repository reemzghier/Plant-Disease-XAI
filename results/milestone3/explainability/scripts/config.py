"""Paths for the Milestone 3 explainability scripts (Person C).

Expected project layout (the team repository):
    <PROJECT_DIR>/data/              test.csv, class_mapping.json and the images
    <PROJECT_DIR>/src/gradcam.py     Grad-CAM implementation (Milestone 2)
    <PROJECT_DIR>/results/best_resnet18.pth        final model (SHA-256 starts with 123f7e6b)
    <PROJECT_DIR>/results/milestone3/explainability/   <- this folder (all outputs go here)
Override with the environment variables PROJECT_DIR, FINAL_CKPT and NOBAL_CKPT.
"""
import os, sys
from pathlib import Path
PROJECT = Path(os.environ.get('PROJECT_DIR', Path(__file__).resolve().parents[4]))
FINAL_CKPT = Path(os.environ.get('FINAL_CKPT', PROJECT / 'results' / 'best_resnet18.pth'))
NOBAL_CKPT = Path(os.environ.get('NOBAL_CKPT', PROJECT / 'results' / 'checkpoints' / 'adamw_lr0.0001_bs32_ep10.pth'))
DATA = PROJECT / 'data'
OUT = Path(os.environ.get('OUT_DIR', PROJECT / 'results' / 'milestone3' / 'explainability'))
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJECT / 'src'))
