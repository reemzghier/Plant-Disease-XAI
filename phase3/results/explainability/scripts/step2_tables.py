import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
res = {}
for tag in ['final', 'nobal']:
    m = pd.read_csv(OUT/f'metrics_{tag}.csv'); m['photo'] = m.image_path.map(photo_no)
    res[tag] = m
def per_class(m):
    rows = []
    for c in range(len(NAMES)):
        s = m[m.true == c]
        diseased = 'healthy' not in NAMES[c]
        ok = s[s.correct]
        r = dict(cls=SHORT[c], n=len(s), recall=s.correct.mean(),
                 leaf_energy=ok.leaf_energy.mean(), peak_on_leaf=ok.peak_on_leaf.mean(),
                 lesion_lift=ok.lesion_lift.median() if diseased else np.nan,
                 peak_on_lesion=ok.peak_on_lesion.mean() if diseased else np.nan,
                 bg_frac=s.bg_frac.mean(), bg_v=s.bg_v.mean(), n_correct=len(ok))
        rows.append(r)
    return pd.DataFrame(rows)
for tag in res:
    t = per_class(res[tag]); t.to_csv(OUT/f'perclass_{tag}.csv', index=False)
    print('=====', tag); print(t.round(3).to_string())
    ok, bad = res[tag][res[tag].correct], res[tag][~res[tag].correct]
    print('overall correct: leaf_energy %.3f peak_on_leaf %.3f lift_med %.3f | wrong(%d): %.3f %.3f %.3f' % (
        ok.leaf_energy.mean(), ok.peak_on_leaf.mean(), ok.lesion_lift.median(),
        len(bad), bad.leaf_energy.mean(), bad.peak_on_leaf.mean(), bad.lesion_lift.median()))
m = res['final']
err = m[~m.correct].copy(); err['true_name'] = err.true.map(lambda i: SHORT[i]); err['pred_name'] = err.pred.map(lambda i: SHORT[i])
err[['idx','image_path','photo','true_name','pred_name','conf','p_true','leaf_energy','lesion_lift','peak_on_leaf']].sort_values(['true_name','pred_name']).to_csv(OUT/'errors_final.csv', index=False)
print(err[['photo','true_name','pred_name','conf','p_true']].sort_values(['true_name','pred_name']).round(3).to_string())
