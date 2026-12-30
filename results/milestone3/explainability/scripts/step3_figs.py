import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
torch.set_num_threads(2)
FIG = OUT/'figs'; FIG.mkdir(exist_ok=True)
m = pd.read_csv(OUT/'metrics_final.csv'); m['photo'] = m.image_path.map(photo_no)
model = G.load_model(FINAL_CKPT, len(NAMES))
cams = np.load(OUT/'cams_final.npy')
def img(i): return G.load_image(DATA/test_df.image_path[i])
def cam_for(i, cls=None):
    t, rgb = img(i)
    with G.GradCAM(model, model.layer4[-1]) as c:
        hm, lg, cl = c(t[None], cls)
    return hm[0], torch.softmax(lg, 1)[0], rgb
def ov(rgb, hm): return G.overlay_heatmap(rgb, hm)

# ---------- 1. one random correct example per class, three crops ----------
rng = np.random.RandomState(0)
picks = {}
for c in range(len(NAMES)):
    ok = m[(m.true == c) & m.correct]; picks[c] = int(ok.idx.iloc[rng.randint(len(ok))])
pd.DataFrame([(SHORT[c], i, test_df.image_path[i], m.conf[i]) for c, i in picks.items()], columns=['class','idx','path','conf']).to_csv(OUT/'figs_correct_examples.csv', index=False)
for crop in ['Tomato', 'Potato', 'Corn']:
    cl = [c for c in range(len(NAMES)) if SHORT[c].startswith(crop)]
    fig, ax = plt.subplots(len(cl), 3, figsize=(6.6, 2.15*len(cl)))
    for r, c in enumerate(cl):
        i = picks[c]; hm = torch.from_numpy(cams[i].astype(np.float32)); _, rgb = img(i)
        for k, (a, im, t) in enumerate(zip(ax[r], [rgb, hm, ov(rgb, hm)], ['Original', 'Grad-CAM', 'Overlay'])):
            a.imshow(im, cmap='jet' if k == 1 else None, vmin=0, vmax=1); a.set_xticks([]); a.set_yticks([])
            if r == 0: a.set_title(t, fontsize=10)
        ax[r, 0].set_ylabel(SHORT[c].split(': ')[1].replace(' Two-spotted spider mite', '').replace(' Gray leaf spot', '') + f'\n({m.conf[i]:.1%})', rotation=0, ha='right', va='center', fontsize=8)
    fig.suptitle(f'Grad-CAM, correctly classified {crop} test images (final model)', fontsize=11)
    fig.tight_layout(); fig.savefig(FIG/f'gradcam_correct_{crop.lower()}.png', dpi=130, bbox_inches='tight'); plt.close(fig)

# ---------- 2. all 35 errors: original | heatmap of predicted (wrong) class | heatmap of true class ----------
err = m[~m.correct].sort_values(['true', 'pred', 'photo']).reset_index(drop=True)
def err_rows(sub, fname, title):
    fig, ax = plt.subplots(len(sub), 3, figsize=(6.4, 2.25*len(sub)))
    ax = np.atleast_2d(ax)
    for r, (_, e) in enumerate(sub.iterrows()):
        i = int(e.idx); hp, pp, rgb = cam_for(i); ht, pt, _ = cam_for(i, int(e.true))
        panels = [rgb, ov(rgb, hp), ov(rgb, ht)]
        tt = ['Original', 'Predicted class', 'True class'] if r == 0 else [None]*3
        for a, im, t in zip(ax[r], panels, tt):
            a.imshow(im); a.set_xticks([]); a.set_yticks([])
            if t: a.set_title(t, fontsize=10)
        ax[r, 0].set_ylabel(f'True: {SHORT[int(e.true)].split(": ")[0][:1]}-{SHORT[int(e.true)].split(": ")[1][:20]}', rotation=0, ha='right', va='center', fontsize=7)
        ax[r, 1].set_xlabel(f'{SHORT[int(e.pred)].split(": ")[1][:26]} ({pp[int(e.pred)]:.0%})', fontsize=7)
        ax[r, 2].set_xlabel(f'{SHORT[int(e.true)].split(": ")[1][:26]} ({pt[int(e.true)]:.0%})', fontsize=7)
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(FIG/fname, dpi=120, bbox_inches='tight'); plt.close(fig)
for k in range(0, len(err), 9):
    err_rows(err.iloc[k:k+9], f'gradcam_errors_{k//9+1}.png', f'Misclassified test images {k+1}-{min(k+9, len(err))} of {len(err)} (final model)')

# ---------- 3. headline misclassification: tomato early blight -> target spot (photo series 7681-7846) ----------
eb, ts = c2i['Tomato___Early_blight'], c2i['Tomato___Target_Spot']
bad = m[(m.true == eb) & (m.pred == ts)].sort_values('photo')
inser = m[(m.true == eb) & m.correct & m.photo.between(7681, 7846)]
outser = m[(m.true == eb) & m.correct & ~m.photo.between(7681, 7846)]
tsok = m[(m.true == ts) & m.correct]
rows = [('Early blight -> predicted Target spot', bad.idx.tolist()[:4], None),
        ('Early blight, same photo series, correct', inser.sample(4, random_state=0).idx.tolist(), None),
        ('Early blight, other photos, correct', outser.sample(4, random_state=0).idx.tolist(), None),
        ('Target spot, correct', tsok.sample(4, random_state=0).idx.tolist(), None)]
fig, ax = plt.subplots(len(rows), 8, figsize=(14, 7.4))
for r, (lab, ids, _) in enumerate(rows):
    for k, i in enumerate(ids):
        hm, p, rgb = cam_for(int(i)); pred = int(p.argmax())
        ax[r, 2*k].imshow(rgb); ax[r, 2*k+1].imshow(ov(rgb, hm))
        ax[r, 2*k+1].set_xlabel(f'{SHORT[pred].split(": ")[1][:16]} {p[pred]:.0%}', fontsize=7)
        for a in ax[r, 2*k:2*k+2]: a.set_xticks([]); a.set_yticks([])
    ax[r, 0].set_ylabel(lab, rotation=0, ha='right', va='center', fontsize=8)
fig.suptitle('Tomato early blight confused with target spot: image + Grad-CAM of the predicted class (pairs)', fontsize=11)
fig.tight_layout(); fig.savefig(FIG/'gradcam_early_blight_vs_target_spot.png', dpi=120, bbox_inches='tight'); plt.close(fig)

# ---------- 4. focus metrics per class ----------
pc = pd.read_csv(OUT/'perclass_final.csv')
fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
d = pc[pc.lesion_lift.notna()].sort_values('lesion_lift')
col = ['#d1495b' if 'Common rust' in n else '#3d6f9e' for n in d.cls]
ax[0].barh(d.cls.str.replace(' Two-spotted spider mite', '').str.replace(' Gray leaf spot', ''), d.lesion_lift, color=col)
ax[0].axvline(1, color='k', ls='--', lw=1); ax[0].set_xlabel('Median lesion lift (1 = chance)'); ax[0].set_title('Does Grad-CAM favour lesions?')
d = pc.sort_values('peak_on_leaf'); col = ['#d1495b' if 'Common rust' in n else '#3d6f9e' for n in d.cls]
ax[1].barh(d.cls.str.replace(' Two-spotted spider mite', '').str.replace(' Gray leaf spot', ''), d.peak_on_leaf*100, color=col)
ax[1].set_xlabel('Hottest pixel on the leaf (% of correct test images)'); ax[1].set_title('Does Grad-CAM peak on the leaf?'); ax[1].set_xlim(50, 101)
for a in ax: a.tick_params(axis='y', labelsize=8)
fig.tight_layout(); fig.savefig(FIG/'focus_per_class.png', dpi=130, bbox_inches='tight'); plt.close(fig)

# ---------- 5. deletion test: 20 correct images per class ----------
sel = []
for c in range(len(NAMES)):
    ok = m[(m.true == c) & m.correct]; sel += ok.sample(min(20, len(ok)), random_state=0).idx.tolist()
res = {f: [] for f in [0.05, 0.1, 0.2, 0.3, 0.5]}
for s in range(0, len(sel), 32):
    ids = sel[s:s+32]; x = torch.stack([img(i)[0] for i in ids]); hm = torch.from_numpy(cams[ids].astype(np.float32)); cl = torch.tensor(m.pred[ids].values)
    for f in res:
        p0, ptop, pbot = G.deletion_scores(model, x, hm, cl, f); res[f].append(torch.stack([p0, ptop, pbot], 1))
tab = pd.DataFrame({f: torch.cat(v).mean(0).numpy() for f, v in res.items()}, index=['nothing hidden', 'most important hidden', 'least important hidden']).T
tab.index.name = 'fraction hidden'; tab.to_csv(OUT/'deletion_final.csv'); print(tab.round(3)); print('n images', len(sel))
fig, a = plt.subplots(figsize=(5.2, 3.8))
a.plot(tab.index*100, tab['most important hidden'], 'o-', color='#d1495b', label='Most important pixels hidden')
a.plot(tab.index*100, tab['least important hidden'], 'o-', color='#3d6f9e', label='Least important pixels hidden')
a.set_xlabel('Pixels hidden (%)'); a.set_ylabel('Probability of predicted class'); a.grid(alpha=.3); a.legend(fontsize=8); a.set_title('Deletion test (final model)')
fig.tight_layout(); fig.savefig(FIG/'deletion_test.png', dpi=130); plt.close(fig)
print('figs done')
