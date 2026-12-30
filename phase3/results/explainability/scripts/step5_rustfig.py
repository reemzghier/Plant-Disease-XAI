import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy import ndimage
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
torch.set_num_threads(2)
FIG = OUT/'figs'; FIG.mkdir(exist_ok=True)
model = G.load_model(FINAL_CKPT, len(NAMES))
RUST = c2i['Corn_(maize)___Common_rust_']
MEAN = np.array(G.MEAN, np.float32); STD = np.array(G.STD, np.float32)
def to_t(rgb): return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).astype(np.float32))
def bg_mask(rgb): return ~ndimage.binary_dilation(G.leaf_mask(rgb), iterations=3)
def paint(rgb, bgm, c): o = rgb.copy(); o[bgm] = np.asarray(c, np.float32); return o
GREY = np.array([0.561, 0.537, 0.576], np.float32)
def cam(rgb, cls=None):
    with G.GradCAM(model, model.layer4[-1]) as c: hm, lg, cl = c(to_t(rgb)[None], cls)
    return hm[0], torch.softmax(lg, 1)[0]

# --- heatmap focus for the RUST class heatmap, before vs after replacing the background (all 179 rust images) ---
rust_idx = test_df.index[test_df.label == 'Corn_(maize)___Common_rust_'].tolist()
rows = []
for i in rust_idx:
    _, rgb = G.load_image(DATA/test_df.image_path[i]); rgb2 = paint(rgb, bg_mask(rgb), GREY)
    for name, im in [('original (black bg)', rgb), ('grey background', rgb2)]:
        hm, p = cam(im, RUST); f = G.focus_metrics(hm, im)
        # share of heat on the *original* background region (same pixels in both variants)
        bgm = bg_mask(rgb); f['heat_on_bg'] = float((hm.numpy()*bgm).sum()/(hm.sum()+1e-8))
        f.update(variant=name, idx=i, p_rust=float(p[RUST])); rows.append(f)
r = pd.DataFrame(rows); r.to_csv(OUT/'rust_heat_before_after.csv', index=False)
print(r.groupby('variant').agg(heat_on_bg=('heat_on_bg','mean'), leaf_energy=('leaf_energy','mean'), peak_on_leaf=('peak_on_leaf','mean'),
      lesion_lift=('lesion_lift','median'), peak_on_lesion=('peak_on_lesion','mean'), p_rust=('p_rust','mean')).round(3).to_string())

# --- example figure: random (seeded) rust images, and random grey-bg corn leaves given a black background ---
rng = np.random.RandomState(3)
rust_ex = rng.choice(rust_idx, 4, replace=False).tolist()
nlb = test_df.index[test_df.label.isin(['Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot'])].tolist()
nlb_ex = rng.choice(nlb, 3, replace=False).tolist()
fig, ax = plt.subplots(7, 4, figsize=(8.4, 15.2))
def row(a, i, to, lab):
    _, rgb = G.load_image(DATA/test_df.image_path[i]); rgb2 = paint(rgb, bg_mask(rgb), to)
    hm1, p1 = cam(rgb); hm2, p2 = cam(rgb2)
    pr1, pr2 = int(p1.argmax()), int(p2.argmax())
    for k, (im, t) in enumerate([(G.overlay_heatmap(rgb, hm1), f'{SHORT[pr1].split(": ")[1][:20]} {p1[pr1]:.0%}'), (rgb2, 'background replaced'),
                                 (G.overlay_heatmap(rgb2, hm2), f'{SHORT[pr2].split(": ")[1][:20]} {p2[pr2]:.0%}')]):
        a[k+1].imshow(im); a[k+1].set_xlabel(t, fontsize=8)
    a[0].imshow(rgb); a[0].set_xlabel('original', fontsize=8)
    for x in a: x.set_xticks([]); x.set_yticks([])
    a[0].set_ylabel(lab, fontsize=8, rotation=0, ha='right', va='center')
for r_, i in enumerate(rust_ex): row(ax[r_], i, GREY, 'Common rust\nblack -> grey')
for r_, i in enumerate(nlb_ex): row(ax[4+r_], i, np.zeros(3), SHORT[c2i[test_df.label[i]]].split(': ')[1][:14] + '\ngrey -> black')
for k, t in enumerate(['Original + Grad-CAM', 'Background replaced', 'Grad-CAM after']): pass
ax[0,0].set_title('Original', fontsize=10); ax[0,1].set_title('Grad-CAM (predicted)', fontsize=10); ax[0,2].set_title('Background replaced', fontsize=10); ax[0,3].set_title('Grad-CAM after', fontsize=10)
fig.suptitle('Background-replacement test (final model)', fontsize=11); fig.tight_layout(); fig.savefig(FIG/'background_test_examples.png', dpi=115, bbox_inches='tight'); plt.close(fig)

# --- result bars ---
b = pd.read_csv(OUT/'bgtest_final.csv')
RUSTC = RUST
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
d = b[b.group == 'Corn: Common rust']; g = d.groupby('variant', sort=False).apply(lambda x: (x.pred == x.true).mean()*100)
ax[0].bar(['original\n(black)', 'grey', 'white'], g.values, color=['#555', '#3d6f9e', '#3d6f9e']); ax[0].set_ylim(0, 105); ax[0].set_ylabel('Recall of Common rust (%)'); ax[0].set_title('Rust: remove the black background')
for k, v in enumerate(g.values): ax[0].text(k, v+1.5, f'{v:.0f}%', ha='center', fontsize=9)
d = b[b.group == 'Corn: Northern Leaf Blight + Cercospora']; g = d.groupby('variant', sort=False).apply(lambda x: (x.pred == RUSTC).mean()*100)
ax[1].bar(['original\n(grey)', 'black', 'light grey\n(control)'], g.values, color=['#555', '#d1495b', '#3d6f9e']); ax[1].set_ylim(0, 105); ax[1].set_ylabel('Predicted as Common rust (%)'); ax[1].set_title('Other corn diseases: add a black background')
for k, v in enumerate(g.values): ax[1].text(k, v+1.5, f'{v:.0f}%', ha='center', fontsize=9)
d = b[b.group == 'Tomato + Potato (diseased)']; g = d.groupby('variant', sort=False).apply(lambda x: (x.pred == RUSTC).mean()*100)
ax[2].bar(['original\n(grey)', 'black', 'light grey\n(control)'], g.values, color=['#555', '#d1495b', '#3d6f9e']); ax[2].set_ylim(0, 105); ax[2].set_ylabel('Predicted as Common rust (%)'); ax[2].set_title('Tomato/Potato diseased: add a black background')
for k, v in enumerate(g.values): ax[2].text(k, v+1.5, f'{v:.1f}%', ha='center', fontsize=9)
fig.tight_layout(); fig.savefig(FIG/'background_test_results.png', dpi=130, bbox_inches='tight'); plt.close(fig)
print('done')
