"""Model-free baselines on GraphCDA-format datasets, 5 seeds x 5-fold, GraphCDA's negative sampling.
Folds: if ../audit_other/folds_<name>_seed<k>.csv exists (written by graphcda_ladder.py) it is reused,
otherwise negatives are drawn as load_data.dataset does (random.sample of unknown pairs, 1:1) and
split with KFold(5, shuffle=True, random_state=seed), as in graphcda_ladder.py.
Baselines: random; disease popularity; circRNA popularity (training degrees);
nearest labelled neighbour (NN) with full-matrix GIP (leaky) or per-fold GIP (clean).
Usage: python baselines_other.py <built dir> <out dir> [folds dir]
"""
import sys, os, random
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, average_precision_score

built, out = sys.argv[1], sys.argv[2]
folds_dir = sys.argv[3] if len(sys.argv) > 3 else None
os.makedirs(out, exist_ok=True)

def gip(A):
    sq = (A ** 2).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2 * A @ A.T
    m = sq.mean()
    return np.exp(-np.maximum(d2, 0) / (m if m > 0 else 1))

def nn_score(Sc, Sd, A_tr, c, d):
    nc = np.where(A_tr[:, d] == 1)[0]; nc = nc[nc != c]
    nd = np.where(A_tr[c] == 1)[0]; nd = nd[nd != d]
    s1 = Sc[c, nc].max() if len(nc) else 0.0
    s2 = Sd[d, nd].max() if len(nd) else 0.0
    return (s1 + s2) / 2

def make_folds(A, seed):
    random.seed(seed); np.random.seed(seed)
    zero = [[i, j, 0] for i in range(A.shape[0]) for j in range(A.shape[1]) if A[i, j] < 1]
    one = [[i, j, 1] for i in range(A.shape[0]) for j in range(A.shape[1]) if A[i, j] >= 1]
    pairs = np.array(random.sample(zero, len(one)) + one)
    fold = np.zeros(len(pairs), int)
    for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(pairs), 1):
        fold[te] = f
    return pd.DataFrame({'c': pairs[:, 0] + 1, 'd': pairs[:, 1] + 1, 'y': pairs[:, 2], 'fold': fold})

rows = []
for name in sorted(os.listdir(built)):
    p = f'{built}/{name}'
    if not os.path.isdir(p): continue
    A = np.loadtxt(f'{p}/c_d.csv', delimiter=',')
    Sc_full, Sd_full = gip(A), gip(A.T)
    for seed in range(1, 6):
        ff = f'{folds_dir}/folds_{name}_seed{seed}.csv' if folds_dir else None
        if ff and os.path.exists(ff):
            F = pd.read_csv(ff); src = 'ladder'
        else:
            F = make_folds(A, seed); src = 'own'
            F.to_csv(f'{out}/folds_{name}_seed{seed}.csv', index=False)
        rng = np.random.default_rng(seed)
        for f in range(1, 6):
            tr, te = F[F.fold != f], F[F.fold == f]
            A_tr = np.zeros(A.shape)
            pos = tr[tr.y == 1]; A_tr[pos.c - 1, pos.d - 1] = 1
            Sc, Sd = gip(A_tr), gip(A_tr.T)
            c, d, y = te.c.values - 1, te.d.values - 1, te.y.values
            cdeg, ddeg = A_tr.sum(1), A_tr.sum(0)
            scores = {
                'random': rng.random(len(te)),
                'disease_popularity': ddeg[d] + 1e-9 * rng.random(len(te)),
                'circRNA_popularity': cdeg[c] + 1e-9 * rng.random(len(te)),
                'NN_full_matrix_GIP': np.array([nn_score(Sc_full, Sd_full, A_tr, a, b) for a, b in zip(c, d)]),
                'NN_per_fold_GIP': np.array([nn_score(Sc, Sd, A_tr, a, b) for a, b in zip(c, d)]),
            }
            seen = cdeg[c] > 0
            for k, s in scores.items():
                rows.append(dict(dataset=name, seed=seed, fold=f, folds_from=src, baseline=k,
                                 AUROC=roc_auc_score(y, s), AUPR=average_precision_score(y, s),
                                 AUROC_seen_only=roc_auc_score(y[seen], s[seen]) if len(set(y[seen])) == 2 else np.nan,
                                 frac_pos_unseen=np.mean(~seen[y == 1]),
                                 frac_neg_unseen=np.mean(~seen[y == 0])))
        print(name, 'seed', seed, 'done', flush=True)
R = pd.DataFrame(rows); R.to_csv(f'{out}/baselines_other_folds.csv', index=False)
S = (R.groupby(['dataset', 'baseline', 'seed'])[['AUROC', 'AUPR', 'AUROC_seen_only']].mean()
       .groupby(['dataset', 'baseline']).agg(['mean', 'std']).round(3))
S.to_csv(f'{out}/baselines_other_summary.csv'); print(S.to_string())
print(R.groupby('dataset')[['frac_pos_unseen', 'frac_neg_unseen']].mean().round(3))
