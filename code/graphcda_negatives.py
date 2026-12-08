"""
graphcda_negatives.py - does GraphCDA's below-chance clean performance come from the
negatives it is trained on?  (causality test for the "circRNA-degree shortcut")

Place in GraphCDA-main/code/ next to graphcda_ladder.py and run from there:
    python graphcda_negatives.py --seeds 1 --epochs 5    # quick test
    python graphcda_negatives.py --seeds 1               # real run (400 epochs)
    python graphcda_negatives.py --gpu --seeds 1,2,3,4,5 # cloud GPU

Design. It re-uses the fold files written by graphcda_ladder.py, so every TEST fold is
exactly the one already evaluated. In each fold GraphCDA's encoder is trained ONCE with
similarities rebuilt from training associations (the clean protocol, same seed as before);
then four random forests are fitted on the same embeddings and scored on the same test fold:

  random_1to1   training negatives as in the original pipeline (control; ~ clean protocol)
  degmatch_1to1 each training negative is drawn for a circRNA with the SAME number of training
                associations as the circRNA of a training positive, so "has known links"
                no longer separates positives from negatives in training
  random_1to5   five random negatives per positive
  permuted      random_1to1 with the training labels shuffled (expected AUROC about 0.5)

Training negatives are drawn from unknown pairs that are not in the test fold.
If the shortcut explains the collapse, degmatch_1to1 should move AUROC up from ~0.27 and
reduce the correlation between scores and circRNA training degree.

Output (../audit_results/): negatives_metrics_<name>_seed<k>.csv, negatives_preds_<name>_seed<k>.csv
"""
import sys, os, io, time, random, argparse, contextlib

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', default='1')
ap.add_argument('--data', default='../datasets')
ap.add_argument('--name', default='CircR2Disease')
ap.add_argument('--out', default='../audit_results')
ap.add_argument('--epochs', type=int, default=None)
ap.add_argument('--gpu', action='store_true')
my, _ = ap.parse_known_args()
sys.argv = sys.argv[:1]

import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

if my.gpu:
    assert torch.cuda.is_available(), '--gpu given but no CUDA device found'
else:
    torch.Tensor.cuda = lambda self, *a, **k: self
    nn.Module.cuda = lambda self, *a, **k: self
nn.Conv1d = nn.Conv2d                        # same shim as graphcda_ladder.py

from param import parameter_parser          # official GraphCDA modules, unchanged
import load_data
from model import GCN

args = parameter_parser()
args.dataset_path = my.data
if my.epochs:
    args.epoch = my.epochs
A_full = (pd.read_csv(my.data + '/c_d.csv', header=None).values >= 1).astype(float)
args.circRNA_number, args.disease_number = A_full.shape
sem = pd.read_csv(my.data + '/disease semantic similarity.csv', header=None).values.astype(float)


def gip(A):
    sq = (A ** 2).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2 * A @ A.T
    return np.exp(-np.maximum(d2, 0) / sq.mean())


def func_sim(A, Sd):
    G = np.zeros(A.shape)
    for i in range(A.shape[0]):
        Di = np.where(A[i] == 1)[0]
        if len(Di):
            G[i] = Sd[:, Di].max(1)
    nd = A.sum(1)
    den = nd[:, None] + nd[None, :]
    S = (A @ G.T + G @ A.T) / np.where(den == 0, 1, den)
    S[den == 0] = 0
    return S


def integ(p, g):
    return np.where(p == 0, g, p)


def graph(S):
    S = torch.tensor(S, dtype=torch.float32)
    return {'data_matrix': S, 'edges': torch.nonzero(S, as_tuple=False).t().contiguous()}


def xy(cir, dis, pairs):                     # features and GraphCDA's two-column labels
    X = np.array([np.concatenate([cir[c], dis[d]]) for c, d, _ in pairs])
    Y = np.array([[1, 0] if y == 1 else [0, 1] for _, _, y in pairs])
    return X, Y


for seed in [int(s) for s in my.seeds.split(',')]:
    f_met = f'{my.out}/negatives_metrics_{my.name}_seed{seed}.csv'
    if os.path.exists(f_met):
        print(f'skip seed {seed} (done)'); continue
    F = pd.read_csv(f'{my.out}/folds_{my.name}_seed{seed}.csv')
    F[['c', 'd']] -= 1                       # fold files are 1-based
    rows, preds = [], []
    for f in range(1, 6):
        t0 = time.time()
        tr = F[F.fold != f]; te = F[F.fold == f]
        train_pos = [tuple(r) for r in tr[tr.y == 1][['c', 'd', 'y']].values]
        train_neg = [tuple(r) for r in tr[tr.y == 0][['c', 'd', 'y']].values]
        test = [tuple(r) for r in te[['c', 'd', 'y']].values]
        A_tr = np.zeros(A_full.shape)
        for c, d, _ in train_pos:
            A_tr[c, d] = 1
        cdeg = A_tr.sum(1)

        # ---- encoder: clean protocol, same seed as graphcda_ladder.py
        ds = {'c_d': torch.tensor(A_tr, dtype=torch.float32),
              'cc': graph(integ(func_sim(A_tr, sem), gip(A_tr))),
              'dd': graph(integ(sem, gip(A_tr.T)))}
        torch.manual_seed(seed * 100 + f)
        model = GCN(args)
        with contextlib.redirect_stdout(io.StringIO()):
            _, cir, dis = load_data.feature_representation(model, args, ds)

        # ---- candidate negatives: unknown pairs not in the test fold
        rng = np.random.default_rng(seed * 1000 + f)
        excluded = set((c, d) for c, d, _ in test)
        unk = [(c, d) for c, d in zip(*np.where(A_full == 0)) if (c, d) not in excluded]
        unk = np.array(unk)
        by_deg = {}
        for k in np.unique(cdeg):
            by_deg[k] = unk[cdeg[unk[:, 0]] == k]
        degs = np.array(sorted(k for k in by_deg if len(by_deg[k])))

        def degmatched():
            out = []
            for c, _, _ in train_pos:
                k = cdeg[c]
                k = k if k in by_deg and len(by_deg[k]) else degs[np.argmin(abs(degs - k))]
                cc_, dd_ = by_deg[k][rng.integers(len(by_deg[k]))]
                out.append((int(cc_), int(dd_), 0))
            return out

        def random_neg(n):
            idx = rng.choice(len(unk), size=n, replace=False)
            return [(int(unk[i, 0]), int(unk[i, 1]), 0) for i in idx]

        variants = {'random_1to1': train_pos + train_neg,
                    'degmatch_1to1': train_pos + degmatched(),
                    'random_1to5': train_pos + random_neg(5 * len(train_pos)),
                    'permuted': None}
        X_te, _ = xy(cir, dis, test)
        y_te = np.array([y for _, _, y in test])
        seen = cdeg[[c for c, _, _ in test]] > 0
        tdeg = cdeg[[c for c, _, _ in test]]
        for v, pairs in variants.items():
            if v == 'permuted':
                X_tr, Y_tr = xy(cir, dis, variants['random_1to1'])
                Y_tr = Y_tr[np.random.default_rng(seed * 7 + f).permutation(len(Y_tr))]
            else:
                X_tr, Y_tr = xy(cir, dis, pairs)
            clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, max_depth=20,
                                         random_state=seed * 100 + f)
            clf.fit(X_tr, Y_tr)
            p = clf.predict_proba(X_te)[1][:, 0]           # P(positive), as in main.py
            neg = y_te == 0
            un = (y_te == 1) & ~seen
            rows.append(dict(dataset=my.name, seed=seed, fold=f, variant=v,
                             n_train_neg=int((Y_tr[:, 0] == 0).sum()),
                             AUROC=roc_auc_score(y_te, p), AUPR=average_precision_score(y_te, p),
                             AUROC_seen_only=roc_auc_score(y_te[seen], p[seen]),
                             AUROC_unseenpos_vs_allneg=roc_auc_score(
                                 np.r_[y_te[un], y_te[neg]], np.r_[p[un], p[neg]]),
                             rho_score_circdeg=spearmanr(p, tdeg)[0],
                             train_negs_circ_seen=float(np.mean(
                                 [cdeg[c] > 0 for c, _, y in (pairs or variants['random_1to1']) if y == 0]))))
            preds += [dict(variant=v, fold=f, c=c + 1, d=d + 1, y=y, p=float(pp), circ_seen=bool(s))
                      for (c, d, y), pp, s in zip(test, p, seen)]
        msg = '  '.join(f"{r['variant']} {r['AUROC']:.3f}" for r in rows[-4:])
        print(f'{my.name} seed {seed} fold {f}: AUROC  {msg}  ({round(time.time() - t0)} s)', flush=True)
    pd.DataFrame(preds).to_csv(f'{my.out}/negatives_preds_{my.name}_seed{seed}.csv', index=False)
    pd.DataFrame(rows).to_csv(f_met, index=False)

import glob
m = pd.concat([pd.read_csv(x) for x in glob.glob(f'{my.out}/negatives_metrics_{my.name}_seed*.csv')])
print('\nMean over folds and seeds:')
print(m.groupby('variant')[['AUROC', 'AUPR', 'AUROC_seen_only', 'AUROC_unseenpos_vs_allneg',
                            'rho_score_circdeg', 'train_negs_circ_seen']].mean().round(3))
print('Seeds:', sorted(m.seed.unique()))
