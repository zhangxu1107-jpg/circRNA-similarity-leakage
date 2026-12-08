"""KATZHCDA (Fan et al. 2018) under leaky vs clean similarity, on GraphCDA's own folds.
Score = circRNA-disease block of sum_{l=1..k} gamma^l A*^l, A* = [[SC, Y],[Y^T, SD]], Y = training associations.
k = 2, gamma = 0.01 (KATZHCDA defaults); closed form (I - gamma A*)^-1 - I reported as a check.
CircR2Disease: leaky = GraphCDA's shipped c_c.csv / d_d.csv; clean = rebuilt per fold exactly as in
graphcda_ladder.py (circRNA functional + GIP; disease semantic + GIP).
Other datasets: leaky = GIP on the full matrix; clean = GIP on training associations.
Usage: python katzhcda_audit.py <CircR2Disease dir> <CircR2Disease folds dir> <built dir> <other folds dir> <out dir>
"""
import sys, os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
crd, crd_folds, built, ofolds, out = sys.argv[1:6]
os.makedirs(out, exist_ok=True)
G = 0.01

def gip(A):
    sq = (A ** 2).sum(1); d2 = sq[:, None] + sq[None, :] - 2 * A @ A.T
    m = sq.mean(); return np.exp(-np.maximum(d2, 0) / (m if m > 0 else 1))
def func_sim(A, Sd):
    Gm = np.zeros(A.shape)
    for i in range(A.shape[0]):
        Di = np.where(A[i] == 1)[0]
        if len(Di): Gm[i] = Sd[:, Di].max(1)
    nd = A.sum(1); den = nd[:, None] + nd[None, :]
    S = (A @ Gm.T + Gm @ A.T) / np.where(den == 0, 1, den); S[den == 0] = 0; return S
integ = lambda p, g: np.where(p == 0, g, p)
rd = lambda f: pd.read_csv(f, header=None).values.astype(float)

def katz(SC, SD, Y, closed=False):
    nc = SC.shape[0]
    A = np.block([[SC, Y], [Y.T, SD]])
    if closed:
        S = np.linalg.inv(np.eye(len(A)) - G * A) - np.eye(len(A))
    else:
        S = G * A + G ** 2 * (A @ A)
    return S[:nc, nc:]

sets = [('CircR2Disease', crd, crd_folds)] + [(n, f'{built}/{n}', ofolds) for n in sorted(os.listdir(built)) if os.path.isdir(f'{built}/{n}')]
rows = []
for name, d, fd in sets:
    A = rd(f'{d}/c_d.csv')
    if name == 'CircR2Disease':
        cc_full, dd_full = rd(f'{d}/c_c.csv'), rd(f'{d}/d_d.csv'); sem = rd(f'{d}/disease semantic similarity.csv')
    else:
        cc_full, dd_full = gip(A), gip(A.T)
    for seed in range(1, 6):
        F = pd.read_csv(f'{fd}/folds_{name}_seed{seed}.csv')
        for f in range(1, 6):
            tr, te = F[F.fold != f], F[F.fold == f]
            Y = np.zeros(A.shape); p = tr[tr.y == 1]; Y[p.c - 1, p.d - 1] = 1
            if name == 'CircR2Disease':
                cc_cl, dd_cl = integ(func_sim(Y, sem), gip(Y)), integ(sem, gip(Y.T))
            else:
                cc_cl, dd_cl = gip(Y), gip(Y.T)
            c, dd, y = te.c.values - 1, te.d.values - 1, te.y.values
            seen = Y.sum(1)[c] > 0
            for prot, SC, SD in [('leaky', cc_full, dd_full), ('clean', cc_cl, dd_cl)]:
                for form in (['k2', 'closed'] if A.shape[0] < 1000 else ['k2']):
                    s = katz(SC, SD, Y, form == 'closed')[c, dd]
                    rows.append(dict(dataset=name, seed=seed, fold=f, protocol=prot, form=form,
                                     AUROC=roc_auc_score(y, s), AUPR=average_precision_score(y, s),
                                     AUROC_seen_only=roc_auc_score(y[seen], s[seen]) if len(set(y[seen])) == 2 else np.nan,
                                     mean_score_unseen_pos=s[(y == 1) & ~seen].mean(),
                                     mean_score_neg=s[y == 0].mean()))
        print(name, 'seed', seed, flush=True)
R = pd.DataFrame(rows); R.to_csv(f'{out}/katzhcda_folds.csv', index=False)
S = R.groupby(['dataset', 'form', 'protocol', 'seed'])[['AUROC', 'AUPR', 'AUROC_seen_only']].mean() \
     .groupby(['dataset', 'form', 'protocol']).agg(['mean', 'std']).round(3)
S.to_csv(f'{out}/katzhcda_summary.csv'); print(S.to_string())
