import sys, re
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from config import PROJECT, FINAL_CKPT, NOBAL_CKPT, DATA, OUT
import numpy as np, pandas as pd, torch
from pathlib import Path
import gradcam as G
c2i, NAMES = G.load_class_mapping(DATA/'class_mapping.json')
SHORT = [G.short_name(n) for n in NAMES]
test_df = pd.read_csv(DATA/'test.csv')

def photo_no(path):
    m = re.search(r'(\d+)\.JPG$', str(path), re.I)
    return int(m.group(1)) if m else None

def pretty(i, maxlen=34):
    s = SHORT[i]
    return s
