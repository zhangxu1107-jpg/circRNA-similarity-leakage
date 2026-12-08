"""
graphcda_ladder.py - audit GraphCDA's evaluation protocol with its OFFICIAL code.

Place this file in GraphCDA-main/code/ (next to main.py) and run from there:
    python graphcda_ladder.py --seeds 1 --epochs 5      # quick test that everything runs
    python graphcda_ladder.py --seeds 1                 # real run, GraphCDA's 400 epochs
    python graphcda_ladder.py --seeds 2,3,4,5           # further repeats (resumable)
    python graphcda_ladder.py --gpu --seeds 1           # on a cloud GPU

The official files (load_data.py, model.py, train.py, param.py, evaluation_scores.py)
are imported unchanged. Only three runtime shims are applied so the 2022 code runs on a
CPU-only Mac with PyTorch 2.x:
  * without --gpu, .cuda() becomes a no-op (CPU-only Mac); with --gpu the official CUDA calls run;
  * nn.Conv1d is mapped to nn.Conv2d: model.py builds Conv1d with a 2-D kernel (fcir, 1)
    and feeds it a 4-D tensor, which old PyTorch ran as a 2-D convolution and PyTorch 2.x
    rejects; the weights and the computation are identical;
  * the random forest gets a fixed random_state (reproducibility).

Protocols (same negatives and the same 5 folds within a seed):
  original  : shipped c_c.csv / d_d.csv, ONE model shared across folds (as main.py)
  leaky     : shipped c_c.csv / d_d.csv, new model in every fold
  clean     : similarities rebuilt in every fold from training associations only
              (circRNA functional + GIP; disease semantic + GIP)
  labelfree : no association-derived similarity at all
              (circRNA graph = self-loops only; disease graph = semantic similarity)

Output (in ../audit_results/):
  folds_<name>_seed<k>.csv              pair, label and fold of every sample (shared with R)
  metrics_<name>_<protocol>_seed<k>.csv one row per fold, incl. training loss and run time
  preds_<name>_<protocol>_seed<k>.csv   test pair, label, score, circRNA seen in training
"""
import sys, os, io, time, random, argparse, contextlib

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', default='1')
ap.add_argument('--protocols', default='original,leaky,clean,labelfree')
ap.add_argument('--data', default='../datasets')
ap.add_argument('--name', default='CircR2Disease')
ap.add_argument('--out', default='../audit_results')
ap.add_argument('--epochs', type=int, default=None, help='override GraphCDA epochs (default 400)')
ap.add_argument('--gpu', action='store_true', help='use the GPU as the official code does (cloud)')
my, _ = ap.parse_known_args()
sys.argv = sys.argv[:1]                       # param.py's argparse must not see our options

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestClassifier

# ---------------------------------------------------------------- runtime shims --
if my.gpu:
    assert torch.cuda.is_available(), '--gpu given but no CUDA device found'
    print('Running on', torch.cuda.get_device_name(0), flush=True)
else:                                         # CPU-only machine: .cuda() becomes a no-op
    torch.Tensor.cuda = lambda self, *a, **k: self
    nn.Module.cuda = lambda self, *a, **k: self
nn.Conv1d = nn.Conv2d

from param import parameter_parser          # official GraphCDA modules, unchanged
import load_data
import evaluation_scores
from model import GCN

args = parameter_parser()
args.dataset_path = my.data
if my.epochs:
    args.epoch = my.epochs
A_full = pd.read_csv(my.data + '/c_d.csv', header=None).values
args.circRNA_number, args.disease_number = A_full.shape
sem = pd.read_csv(my.data + '/disease semantic similarity.csv', header=None).values.astype(float)
os.makedirs(my.out, exist_ok=True)


# ----------------------------------------------------------------- similarity --
def gip(A):
    sq = (A ** 2).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2 * A @ A.T
    return np.exp(-np.maximum(d2, 0) / sq.mean())


def func_sim(A, Sd):                          # circRNA functional similarity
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


def integ(primary, g):
    return np.where(primary == 0, g, primary)


def graph(S):                                 # same edge set as load_data.get_edge_index
    S = torch.tensor(S, dtype=torch.float32)
    return {'data_matrix': S, 'edges': torch.nonzero(S, as_tuple=False).t().contiguous()}


def floats_in(text):
    out = []
    for line in text.splitlines():
        try:
            out.append(float(line))
        except ValueError:
            pass
    return out


# ------------------------------------------------------------------------ run --
protocols = my.protocols.split(',')
for seed in [int(s) for s in my.seeds.split(',')]:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        dataset, cd_pairs = load_data.dataset(args)      # official: reads files, samples negatives
    cc_pre, dd_pre = dataset['cc'], dataset['dd']
    folds = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(cd_pairs))
    fold_id = np.zeros(len(cd_pairs), dtype=int)
    for f, (_, te_idx) in enumerate(folds, 1):
        fold_id[te_idx] = f
    pd.DataFrame({'c': [p[0] + 1 for p in cd_pairs], 'd': [p[1] + 1 for p in cd_pairs],   # 1-based for R
                  'y': [p[2] for p in cd_pairs], 'fold': fold_id}) \
      .to_csv(f'{my.out}/folds_{my.name}_seed{seed}.csv', index=False)

    for prot in protocols:
        f_met = f'{my.out}/metrics_{my.name}_{prot}_seed{seed}.csv'
        if os.path.exists(f_met):
            print(f'skip {prot} seed {seed} (done)'); continue
        torch.manual_seed(seed)
        shared = GCN(args) if prot == 'original' else None
        rows, preds = [], []
        for f, (tr_idx, te_idx) in enumerate(folds, 1):
            tr = [cd_pairs[i] for i in tr_idx]
            te = [cd_pairs[i] for i in te_idx]
            A_tr = np.zeros(A_full.shape)
            for c, d, y in tr:
                if y == 1:
                    A_tr[c, d] = 1                   # test positives hidden, as in C_Dmatix
            ds = {'c_d': torch.tensor(A_tr, dtype=torch.float32)}
            if prot in ('original', 'leaky'):
                ds['cc'], ds['dd'] = cc_pre, dd_pre
            elif prot == 'clean':
                ds['cc'] = graph(integ(func_sim(A_tr, sem), gip(A_tr)))
                ds['dd'] = graph(integ(sem, gip(A_tr.T)))
            elif prot == 'labelfree':
                dsem = sem.copy(); np.fill_diagonal(dsem, 1)
                ds['cc'] = graph(np.eye(A_full.shape[0]))
                ds['dd'] = graph(dsem)
            else:
                raise ValueError(prot)
            if prot == 'original':
                model = shared
            else:
                torch.manual_seed(seed * 100 + f)
                model = GCN(args)

            t0 = time.time()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                _, cir, dis = load_data.feature_representation(model, args, ds)   # official training
                trd = load_data.new_dataset(cir, dis, tr)
            losses = floats_in(buf.getvalue())
            X_tr, y_tr = trd[:, :-2], trd[:, -2:]
            X_te = np.array([np.concatenate([cir[c], dis[d]]) for c, d, _ in te])
            y_te = np.array([y for _, _, y in te])

            clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, max_depth=20,
                                         random_state=seed * 100 + f)
            clf.fit(X_tr, y_tr)
            y_pred = clf.predict(X_te)[:, 0]
            y_prob = clf.predict_proba(X_te)[1][:, 0]          # as in main.py
            tp, fp, tn, fn, acc, prec, sens, f1, mcc, auc, auprc = \
                evaluation_scores.calculate_performace(len(y_pred), y_pred, y_prob, y_te)
            seen = A_tr.sum(1) > 0
            rows.append(dict(dataset=my.name, protocol=prot, seed=seed, fold=f, Acc=acc, Pre=prec,
                             Sen=sens, F1=f1, MCC=mcc, AUROC=auc, AUPR=auprc,
                             loss_first=losses[0] if losses else np.nan,
                             loss_last=losses[-1] if losses else np.nan,
                             frac_pos_unseen=np.mean([not seen[c] for c, d, y in te if y == 1]),
                             seconds=round(time.time() - t0)))
            preds += [dict(c=c + 1, d=d + 1, y=y, p=float(p), circ_seen=bool(seen[c]), fold=f)
                      for (c, d, y), p in zip(te, y_prob)]
            print(f'{my.name} {prot:9s} seed {seed} fold {f}: AUROC {auc:.4f}  AUPR {auprc:.4f}  '
                  f'Acc {acc:.4f}  loss {rows[-1]["loss_last"]:.4f}  ({rows[-1]["seconds"]} s)', flush=True)
        pd.DataFrame(preds).to_csv(f'{my.out}/preds_{my.name}_{prot}_seed{seed}.csv', index=False)
        pd.DataFrame(rows).to_csv(f_met, index=False)

# -------------------------------------------------------------------- summary --
import glob
m = pd.concat([pd.read_csv(x) for x in glob.glob(f'{my.out}/metrics_{my.name}_*_seed*.csv')])
print('\nMean over folds and seeds:')
print(m.groupby('protocol')[['AUROC', 'AUPR', 'Acc', 'Sen', 'MCC', 'frac_pos_unseen', 'loss_last']]
       .mean().round(4))
print('Seeds per protocol:', m.groupby('protocol').seed.nunique().to_dict())
