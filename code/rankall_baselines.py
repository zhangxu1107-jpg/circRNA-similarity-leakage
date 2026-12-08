"""Model-free baselines for the rank-all evaluation on CircR2Disease (Table 6).

In each fold of the GraphCDA fold files, the held-out positives are ranked against all unobserved
pairs that were not used as training pairs (the same candidate set as graphcda_rankall_case.py).
Baselines: random, disease popularity, circRNA popularity (training degrees), and the training-free
nearest neighbour (NN) with the distributed similarity files (NN_shipped) or with similarities
rebuilt from the training associations of the fold (NN_rebuilt; circRNA functional + GIP,
disease semantic + GIP, as in graphcda_ladder.py).

Usage: python rankall_baselines.py <GraphCDA datasets dir> <folds dir> <out csv> [seeds, default 1,2,3]
"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

data, folds_dir, out = sys.argv[1:4]
seeds = [int(s) for s in (sys.argv[4] if len(sys.argv) > 4 else '1,2,3').split(',')]
rd = lambda f: pd.read_csv(f, header=None).values.astype(float)
A_full = (rd(f'{data}/c_d.csv') >= 1).astype(float)
Sc_ship, Sd_ship = rd(f'{data}/c_c.csv'), rd(f'{data}/d_d.csv')
sem = rd(f'{data}/disease semantic similarity.csv')


def gip(A):
    sq = (A ** 2).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2 * A @ A.T
    m = sq.mean()
    return np.exp(-np.maximum(d2, 0) / (m if m > 0 else 1))


def func_sim(A, Sd):
    G = np.zeros(A.shape)
    for i in range(A.shape[0]):
        Di = np.where(A[i] == 1)[0]
        if len(Di):
            G[i] = Sd[:, Di].max(1)
    n = A.sum(1)
    den = n[:, None] + n[None, :]
    S = (A @ G.T + G @ A.T) / np.where(den == 0, 1, den)
    S[den == 0] = 0
    return S


integ = lambda p, g: np.where(p == 0, g, p)


def nn_matrix(Sc, Sd, A):
    """NN score for every (c, d): mean of the best circRNA-side and disease-side similarity,
    over training neighbours other than the pair itself."""
    nc, nd = A.shape
    Sc = Sc.copy(); np.fill_diagonal(Sc, -np.inf)
    Sd = Sd.copy(); np.fill_diagonal(Sd, -np.inf)
    s1 = np.zeros((nc, nd)); s2 = np.zeros((nc, nd))
    for d in range(nd):
        cols = np.where(A[:, d] == 1)[0]
        if len(cols):
            s1[:, d] = np.maximum(Sc[:, cols].max(1), 0)
    for c in range(nc):
        rows = np.where(A[c] == 1)[0]
        if len(rows):
            s2[c] = np.maximum(Sd[:, rows].max(1), 0)
    return (s1 + s2) / 2


rows = []
for seed in seeds:
    F = pd.read_csv(f'{folds_dir}/folds_CircR2Disease_seed{seed}.csv')
    F[['c', 'd']] -= 1
    rng = np.random.default_rng(seed)
    for f in range(1, 6):
        tr, te = F[F.fold != f], F[F.fold == f]
        A_tr = np.zeros(A_full.shape)
        p = tr[tr.y == 1]
        A_tr[p.c.values, p.d.values] = 1
        test_pos = te[te.y == 1][['c', 'd']].values
        used = np.zeros(A_full.shape, bool)
        used[tr.c.values, tr.d.values] = True
        unk = np.argwhere((A_full == 0) & ~used)
        cand = np.vstack([test_pos, unk])
        y = np.r_[np.ones(len(test_pos)), np.zeros(len(unk))]
        Sc_cl = integ(func_sim(A_tr, sem), gip(A_tr))
        Sd_cl = integ(sem, gip(A_tr.T))
        scores = {
            'random': rng.random(len(cand)),
            # popularity scores are integers: ties are broken at random
            'disease_popularity': A_tr.sum(0)[cand[:, 1]] + 1e-6 * rng.random(len(cand)),
            'circRNA_popularity': A_tr.sum(1)[cand[:, 0]] + 1e-6 * rng.random(len(cand)),
            'NN_shipped': nn_matrix(Sc_ship, Sd_ship, A_tr)[cand[:, 0], cand[:, 1]],
            'NN_rebuilt': nn_matrix(Sc_cl, Sd_cl, A_tr)[cand[:, 0], cand[:, 1]],
        }
        for b, s in scores.items():
            rows.append(dict(seed=seed, fold=f, baseline=b,
                             AUROC=roc_auc_score(y, s), AUPR=average_precision_score(y, s)))

R = pd.DataFrame(rows)
R.to_csv(out, index=False)
print(R.groupby('baseline')[['AUROC', 'AUPR']].mean().round(4))
