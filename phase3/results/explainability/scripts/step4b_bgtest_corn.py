import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
"""Background-replacement test. usage: step4_bgtest.py TAG CKPT"""
import sys, time
from common import *
from scipy import ndimage
tag, ckpt = sys.argv[1], Path(sys.argv[2])
torch.set_num_threads(2)
model = G.load_model(ckpt, len(NAMES))
RUST = c2i['Corn_(maize)___Common_rust_']
MEAN = np.array(G.MEAN, np.float32); STD = np.array(G.STD, np.float32)
def to_t(rgb): return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).astype(np.float32))
def bg_mask(rgb):
    leaf = G.leaf_mask(rgb)
    return ~ndimage.binary_dilation(leaf, iterations=3)
def paint(rgb, bgm, color):
    out = rgb.copy(); out[bgm] = np.asarray(color, np.float32); return out

# sanity: manual normalisation == dataset transform
t0, r0 = G.load_image(DATA/test_df.image_path[0]); assert torch.allclose(t0, to_t(r0), atol=1e-5)

# reference colours measured from the images themselves
grey_cls = [c2i['Corn_(maize)___Northern_Leaf_Blight'], c2i['Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot']]
samp = test_df[test_df.label.map(c2i).isin(grey_cls)].image_path.sample(40, random_state=0)
px = []
for p in samp:
    _, rgb = G.load_image(DATA/p); px.append(rgb[bg_mask(rgb)])
GREY = np.median(np.concatenate(px), axis=0); print('grey bg colour', GREY.round(3), flush=True)
VARS = {'grey': GREY, 'light grey': np.clip(GREY + 0.2, 0, 1), 'white': np.ones(3), 'black': np.zeros(3)}

groups = {
  'Corn: Common rust': ([RUST], ['orig', 'grey', 'white']),
  'Corn: Northern Leaf Blight + Cercospora': (grey_cls, ['orig', 'black', 'light grey']),
  #'Tomato + Potato (diseased)': ([i for i, n in enumerate(NAMES) if (n.startswith('Tomato') or n.startswith('Potato')) and 'healthy' not in n], ['orig', 'black', 'light grey']),
}
rows = []; t = time.time()
for gname, (cls_ids, variants) in groups.items():
    sub = test_df[test_df.label.map(c2i).isin(cls_ids)].reset_index()
    for s in range(0, len(sub), 64):
        chunk = sub.iloc[s:s+64]; imgs = []; keep = []
        for _, r in chunk.iterrows():
            _, rgb = G.load_image(DATA/r.image_path); bgm = bg_mask(rgb)
            keep.append((r, rgb, bgm))
        for v in variants:
            xs = []
            for r, rgb, bgm in keep:
                xs.append(to_t(rgb if v == 'orig' else paint(rgb, bgm, VARS[v])))
            with torch.no_grad(): pr = torch.softmax(model(torch.stack(xs)), 1)
            for (r, rgb, bgm), p in zip(keep, pr):
                rows.append(dict(group=gname, variant=v, idx=int(r['index']), true=c2i[r.label], pred=int(p.argmax()),
                                 p_rust=float(p[RUST]), p_true=float(p[c2i[r.label]]), bg_frac=float(bgm.mean())))
    print(gname, f'{time.time()-t:.0f}s', flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT/f'bgtest_corn_{tag}.csv', index=False)

def summ(g):
    out = []
    for v, d in g.groupby('variant', sort=False):
        out.append(dict(variant=v, n=len(d), acc=(d.pred == d.true).mean(), pred_rust=(d.pred == RUST).mean(), mean_p_rust=d.p_rust.mean(), mean_p_true=d.p_true.mean()))
    return pd.DataFrame(out)
for gname in groups:
    print('\n==', gname, f'(median bg share of image {df[(df.group==gname)&(df.variant=="orig")].bg_frac.median():.2f})'); print(summ(df[df.group == gname]).round(3).to_string())
r = df[(df.group == 'Corn: Common rust') & (df.variant == 'grey')]
print('\nrust->grey: predicted classes:'); print(r.pred.map(lambda i: SHORT[i]).value_counts().to_string())
