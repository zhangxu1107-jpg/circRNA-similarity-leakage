"""
graphcda_rankall_case.py - two further evaluations of GraphCDA (official code), leaky vs clean:

  rankall : Lan et al. (2023) setting. In each fold of graphcda_ladder.py's fold files, the model
            (same seeds as the ladder, so it is the same model) ranks the held-out positives
            against ALL unknown pairs that were not used as training negatives.
  case    : de novo case studies. All known links of one disease are removed, the model is
            trained on the rest, and every circRNA is ranked for that disease; we count how many
            of the removed links come back in the top 10 / 30 / 50, against chance.

Place in GraphCDA-main/code/ next to graphcda_ladder.py and run from there:
    python graphcda_rankall_case.py --mode rankall --seeds 1 --epochs 5   # quick test
    python graphcda_rankall_case.py --mode case    --seeds 1 --epochs 5   # quick test
    python graphcda_rankall_case.py --mode rankall --seeds 1              # real run (400 epochs)
    python graphcda_rankall_case.py --mode case    --seeds 1

Output (../audit_results/):
  rankall_metrics_<name>_seed<k>.csv   one row per protocol x fold
  rankall_ranks_<name>_seed<k>.csv     rank of every held-out positive among the candidates
  case_<name>_seed<k>.csv              one row per protocol x disease
  case_ranking_<name>_seed<k>.csv      full circRNA ranking per protocol x disease
"""
import sys, os, io, time, argparse, contextlib

ap = argparse.ArgumentParser()
ap.add_argument('--mode', required=True, choices=['rankall', 'case'])
ap.add_argument('--seeds', default='1')
ap.add_argument('--protocols', default='leaky,clean')
ap.add_argument('--diseases', default='Breast cancer,Gastric cancer,Lung cancer')
ap.add_argument('--data', default='../datasets')
ap.add_argument('--name', default='CircR2Disease')
ap.add_argument('--out', default='../audit_results')
ap.add_argument('--epochs', type=int, default=None)
ap.add_argument('--gpu', action='store_true')
my, _ = ap.parse_known_args()
sys.argv = sys.argv[:1]                       # param.py's argparse must not see our options

import numpy as np
import pandas as pd
pd.set_option('display.width', 200)
import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

if my.gpu:
    assert torch.cuda.is_available(), '--gpu given but no CUDA device found'
else:
    torch.Tensor.cuda = lambda self, *a, **k: self
    nn.Module.cuda = lambda self, *a, **k: self
nn.Conv1d = nn.Conv2d                        # same shims as graphcda_ladder.py

from param import parameter_parser          # official GraphCDA modules, unchanged
import load_data
from model import GCN

args = parameter_parser()
args.dataset_path = my.data
if my.epochs:
    args.epoch = my.epochs
A_full = (pd.read_csv(my.data + '/c_d.csv', header=None).values >= 1).astype(float)
args.circRNA_number, args.disease_number = A_full.shape
nc, nd = A_full.shape
sem = pd.read_csv(my.data + '/disease semantic similarity.csv', header=None).values.astype(float)
with contextlib.redirect_stdout(io.StringIO()):
    shipped, _ = load_data.dataset(args)     # official reader: shipped c_c.csv / d_d.csv graphs
os.makedirs(my.out, exist_ok=True)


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


def integ(p, g):
    return np.where(p == 0, g, p)


def graph(S):
    S = torch.tensor(S, dtype=torch.float32)
    return {'data_matrix': S, 'edges': torch.nonzero(S, as_tuple=False).t().contiguous()}


def fit_and_score(A_tr, train_pairs, prot, torch_seed, rf_seed, cand):
    """Train GraphCDA's encoder + random forest exactly as graphcda_ladder.py; score cand (c, d)."""
    ds = {'c_d': torch.tensor(A_tr, dtype=torch.float32)}
    if prot == 'leaky':
        ds['cc'], ds['dd'] = shipped['cc'], shipped['dd']
    elif prot == 'clean':
        ds['cc'] = graph(integ(func_sim(A_tr, sem), gip(A_tr)))
        ds['dd'] = graph(integ(sem, gip(A_tr.T)))
    else:
        raise ValueError(prot)
    torch.manual_seed(torch_seed)
    model = GCN(args)
    with contextlib.redirect_stdout(io.StringIO()):
        _, cir, dis = load_data.feature_representation(model, args, ds)
        trd = load_data.new_dataset(cir, dis, train_pairs)
    clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, max_depth=20, random_state=rf_seed)
    clf.fit(trd[:, :-2], trd[:, -2:])
    X = np.hstack([np.asarray(cir)[cand[:, 0]], np.asarray(dis)[cand[:, 1]]])
    return clf.predict_proba(X)[1][:, 0]       # P(positive), as in main.py


def hits(rank, k):
    return int((rank <= k).sum())


protocols = my.protocols.split(',')
for seed in [int(s) for s in my.seeds.split(',')]:
    f_out = f'{my.out}/{"rankall_metrics" if my.mode == "rankall" else "case"}_{my.name}_seed{seed}.csv'
    if os.path.exists(f_out):
        print(f'skip seed {seed} (done)'); continue
    rows, extra = [], []

    if my.mode == 'rankall':
        F = pd.read_csv(f'{my.out}/folds_{my.name}_seed{seed}.csv')
        F[['c', 'd']] -= 1
        for prot in protocols:
            for f in range(1, 6):
                t0 = time.time()
                tr, te = F[F.fold != f], F[F.fold == f]
                train_pairs = [list(r) for r in tr[['c', 'd', 'y']].values]
                A_tr = np.zeros(A_full.shape)
                p = tr[tr.y == 1]
                A_tr[p.c.values, p.d.values] = 1
                test_pos = te[te.y == 1][['c', 'd']].values
                used = np.zeros(A_full.shape, bool)
                used[tr.c.values, tr.d.values] = True              # training positives and negatives
                unk = np.argwhere((A_full == 0) & ~used)
                cand = np.vstack([test_pos, unk])
                y = np.r_[np.ones(len(test_pos)), np.zeros(len(unk))]
                # also the 1:1 test fold, to check that this is the ladder's model
                te_pairs = te[['c', 'd']].values
                s_all = fit_and_score(A_tr, train_pairs, prot, seed * 100 + f, seed * 100 + f,
                                      np.vstack([cand, te_pairs]))
                s, s_te = s_all[:len(cand)], s_all[len(cand):]
                order = np.argsort(-s, kind='stable')
                rank = np.empty(len(s)); rank[order] = np.arange(1, len(s) + 1)
                r_pos = rank[:len(test_pos)]
                seen = A_tr.sum(1)[test_pos[:, 0]] > 0
                # rank of each held-out positive within its own disease column
                col_rank = []
                for (c, d), sc in zip(test_pos, s[:len(test_pos)]):
                    in_col = (cand[:, 1] == d)
                    col_rank.append(1 + int((s[in_col] > sc).sum()))
                rows.append(dict(dataset=my.name, seed=seed, protocol=prot, fold=f,
                                 n_pos=len(test_pos), n_cand=len(cand),
                                 AUROC=roc_auc_score(y, s), AUPR=average_precision_score(y, s),
                                 AUROC_1to1_check=roc_auc_score(te.y.values, s_te),
                                 median_rank_pct=float(np.median(r_pos / len(cand)) * 100),
                                 hits_top1pct=hits(r_pos, round(0.01 * len(cand))),
                                 median_rank_in_disease=float(np.median(col_rank)),
                                 seconds=round(time.time() - t0)))
                extra += [dict(protocol=prot, fold=f, c=c + 1, d=d + 1, rank=int(r),
                               rank_in_disease=cr, circ_seen=bool(sn))
                          for (c, d), r, cr, sn in zip(test_pos, r_pos, col_rank, seen)]
                print(f'{my.name} rankall {prot:5s} seed {seed} fold {f}: AUROC {rows[-1]["AUROC"]:.4f}  '
                      f'AUPR {rows[-1]["AUPR"]:.4f}  1:1 check {rows[-1]["AUROC_1to1_check"]:.4f}  '
                      f'({rows[-1]["seconds"]} s)', flush=True)
        pd.DataFrame(extra).to_csv(f'{my.out}/rankall_ranks_{my.name}_seed{seed}.csv', index=False)

    else:
        names = [x.strip() for x in open(f'{my.data}/disname.txt', encoding='utf-8').read().splitlines()]
        for dname in [x.strip() for x in my.diseases.split(',')]:
            if dname not in names:
                print(f'disease "{dname}" not found in disname.txt; skipped'); continue
            d = names.index(dname)
            known = np.where(A_full[:, d] == 1)[0]
            A_tr = A_full.copy(); A_tr[:, d] = 0
            pos = np.argwhere(A_tr == 1)
            neg_all = np.argwhere((A_full == 0))
            neg_all = neg_all[neg_all[:, 1] != d]
            rng = np.random.default_rng(seed * 1000 + d)
            neg = neg_all[rng.choice(len(neg_all), size=len(pos), replace=False)]
            train_pairs = [[c, dd, 1] for c, dd in pos] + [[c, dd, 0] for c, dd in neg]
            cand = np.c_[np.arange(nc), np.full(nc, d)]
            for prot in protocols:
                t0 = time.time()
                s = fit_and_score(A_tr, train_pairs, prot, seed * 100 + d, seed * 100 + d, cand)
                order = np.argsort(-s, kind='stable')
                rank = np.empty(nc); rank[order] = np.arange(1, nc + 1)
                rk = rank[known]
                rows.append(dict(dataset=my.name, seed=seed, protocol=prot, disease=dname,
                                 n_known=len(known),
                                 top10=hits(rk, 10), top30=hits(rk, 30), top50=hits(rk, 50),
                                 chance_top30=round(30 * len(known) / nc, 2),
                                 AUROC_known_vs_rest=roc_auc_score(A_full[:, d], s),
                                 median_rank_known=float(np.median(rk)),
                                 seconds=round(time.time() - t0)))
                extra += [dict(protocol=prot, disease=dname, c=c + 1, rank=int(rank[c]),
                               score=float(s[c]), known=int(A_full[c, d])) for c in range(nc)]
                r = rows[-1]
                print(f'{my.name} case {prot:5s} seed {seed} {dname}: top30 {r["top30"]}/{r["n_known"]} '
                      f'(chance {r["chance_top30"]})  AUROC {r["AUROC_known_vs_rest"]:.3f}  '
                      f'({r["seconds"]} s)', flush=True)
        pd.DataFrame(extra).to_csv(f'{my.out}/case_ranking_{my.name}_seed{seed}.csv', index=False)
    pd.DataFrame(rows).to_csv(f_out, index=False)

import glob
pat = 'rankall_metrics' if my.mode == 'rankall' else 'case'
files = [x for x in glob.glob(f'{my.out}/{pat}_{my.name}_seed*.csv')]
if files:
    m = pd.concat([pd.read_csv(x) for x in files])
    print('\nMean over seeds' + (' and folds:' if my.mode == 'rankall' else ':'))
    if my.mode == 'rankall':
        print(m.groupby('protocol')[['AUROC', 'AUPR', 'AUROC_1to1_check', 'median_rank_pct',
                                     'median_rank_in_disease']].mean().round(4))
    else:
        print(m.groupby(['disease', 'protocol'])[['n_known', 'top10', 'top30', 'chance_top30',
                                                  'AUROC_known_vs_rest']].mean().round(3))
    print('Seeds:', sorted(m.seed.unique()))
