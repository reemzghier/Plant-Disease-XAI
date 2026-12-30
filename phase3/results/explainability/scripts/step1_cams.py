"""Grad-CAM (predicted class) for every test image + focus metrics. usage: step1_cams.py TAG CKPT"""
import sys, hashlib, time
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from config import DATA, OUT
import numpy as np, pandas as pd, torch
from pathlib import Path
import gradcam as G
tag, ckpt = sys.argv[1], Path(sys.argv[2])
torch.set_num_threads(2)
sha = hashlib.sha256(ckpt.read_bytes()).hexdigest(); print(tag, 'sha', sha[:8], flush=True)
c2i, names = G.load_class_mapping(DATA/'class_mapping.json')
model = G.load_model(ckpt, len(names))
df = pd.read_csv(DATA/'test.csv')
N = len(df); cams = np.zeros((N, 224, 224), np.float16); rows = []
t = time.time()
with G.GradCAM(model, model.layer4[-1]) as cam:
    for s in range(0, N, 32):
        paths = df.image_path[s:s+32].tolist()
        loaded = [G.load_image(DATA/p) for p in paths]
        x = torch.stack([l[0] for l in loaded])
        hm, logits, cls = cam(x)
        prob = torch.softmax(logits, 1)
        for i, (tens, rgb) in enumerate(loaded):
            j = s+i; cams[j] = hm[i].numpy().astype(np.float16)
            true = c2i[df.label[j]]; pred = int(cls[i])
            f = G.focus_metrics(hm[i], rgb)
            leaf = G.leaf_mask(rgb)
            f.update(idx=j, image_path=paths[i], true=true, pred=pred, conf=float(prob[i, pred]),
                     p_true=float(prob[i, true]), correct=(true == pred),
                     bg_frac=float(1-leaf.mean()),
                     bg_v=float(rgb[~leaf].max(axis=1).mean()) if (~leaf).sum() > 50 else np.nan)
            rows.append(f)
        if (s//32) % 10 == 0: print(s, f'{time.time()-t:.0f}s', flush=True)
pd.DataFrame(rows).to_csv(OUT/f'metrics_{tag}.csv', index=False)
np.save(OUT/f'cams_{tag}.npy', cams)
print('done', time.time()-t, flush=True)
