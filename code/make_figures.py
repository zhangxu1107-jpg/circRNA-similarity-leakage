"""Figures 1-4 for the leakage manuscript, drawn from the result files only."""
import glob, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Run from the repository root:  python code/make_figures.py
# Figure 1 also needs GraphCDA's CircR2Disease c_d.csv; set GRAPHCDA_DATA to its datasets folder.
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GD = os.environ.get('GRAPHCDA_DATA', os.path.join(R, '..', 'GraphCDA-main', 'datasets'))
OUT = f'{R}/figures'; os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
LEAKY, CLEAN, REF = '#257de0', '#f47230', '#00b894'      # categorical slots 1-3
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.edgecolor': AXIS,
                     'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 9.5,
                     'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'legend.frameon': False,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight'})

DS = ['CircR2Disease', 'circRNA-disease', 'circ2Disease', 'circAtlas', 'circFunBase', 'circR2Disease2.0']
LBL = {'circR2Disease2.0': 'circR2Disease 2.0'}
lab = lambda d: LBL.get(d, d)

def mat(d):
    p = GD if d == 'CircR2Disease' else f'{R}/data/processed/all_species/{d}'
    return (pd.read_csv(f'{p}/c_d.csv', header=None).values >= 1).astype(int)

def folds(d, s):
    return pd.read_csv(f'{R}/folds/folds_{d}_seed{s}.csv')

def save(fig, name):
    fig.savefig(f'{OUT}/{name}.png'); fig.savefig(f'{OUT}/{name}.pdf'); plt.close(fig)

def hgrid(ax):
    ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)

# ---------------------------------------------------------------- Figure 1
cats = ['1', '2', '3', '≥4']
ramp = ['#0f4a96', '#257de0', '#6aabf1', '#b6d5f8']
share, unseen = [], []
for d in DS:
    A = mat(d); deg = A.sum(1); deg = deg[deg > 0]
    share.append([np.mean(deg == 1), np.mean(deg == 2), np.mean(deg == 3), np.mean(deg >= 4)])
    up, un = [], []
    for s in range(1, 6):
        F = folds(d, s)
        for f in range(1, 6):
            tr = F[(F.fold != f) & (F.y == 1)]; te = F[F.fold == f]; seen = set(tr.c)
            up.append(np.mean([c not in seen for c in te[te.y == 1].c]))
            un.append(np.mean([c not in seen for c in te[te.y == 0].c]))
    unseen.append((np.mean(up), np.mean(un)))
share = np.array(share); unseen = np.array(unseen)
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True, gridspec_kw={'wspace': 0.08})
y = np.arange(len(DS))[::-1]
left = np.zeros(len(DS))
for k in range(4):
    a.barh(y, share[:, k] * 100, left=left, height=0.62, color=ramp[k], edgecolor='white', lw=1, label=cats[k])
    left += share[:, k] * 100
for yi, v in zip(y, share[:, 0] * 100):
    a.text(v / 2, yi, f'{v:.1f}%', ha='center', va='center', color='white', fontsize=7.5)
a.set_yticks(y, [lab(d) for d in DS]); a.set_xlim(0, 100); a.set_xlabel('circRNAs (%)')
a.set_title('a  Known associations per circRNA')
a.legend(title='associations', ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.22), fontsize=7.5,
         title_fontsize=7.5, handlelength=1, columnspacing=1)
hgrid(a)
for yi, (p, n) in zip(y, unseen):
    b.plot([n * 100, p * 100], [yi, yi], color=AXIS, lw=1.2, zorder=1)
    b.scatter(p * 100, yi, s=36, color=LEAKY, zorder=3, edgecolor='white', lw=1)
    b.scatter(n * 100, yi, s=36, color=CLEAN, zorder=3, edgecolor='white', lw=1)
    b.text(p * 100 + 2.5, yi, f'{p * 100:.0f}%', va='center', color=INK, fontsize=7.5)
b.set_xlim(0, 100); b.set_xlabel('held-out pairs whose circRNA has no training association (%)')
b.set_title('b  Unseen circRNAs in random 5-fold CV')
b.legend(handles=[Line2D([], [], marker='o', ls='', color=LEAKY, label='positives'),
                  Line2D([], [], marker='o', ls='', color=CLEAN, label='negatives')],
         loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.5)
hgrid(b)
save(fig, 'Figure1')

# ---------------------------------------------------------------- Figure 2
g_crd = pd.concat(pd.read_csv(f) for f in glob.glob(f'{R}/results/graphcda_CircR2Disease/metrics_CircR2Disease_*.csv'))
g_oth = pd.concat(pd.read_csv(f) for f in glob.glob(f'{R}/results/graphcda_other/metrics_*.csv'))
g = pd.concat([g_crd.assign(dataset='CircR2Disease'), g_oth])
gm = g.groupby(['dataset', 'protocol', 'seed']).AUROC.mean().groupby(['dataset', 'protocol']).mean()
kz = pd.read_csv(f'{R}/results/katzhcda/katzhcda_folds.csv'); kz = kz[kz.form == 'k2']
km = kz.groupby(['dataset', 'protocol', 'seed']).AUROC.mean().groupby(['dataset', 'protocol']).mean()
bl = pd.read_csv(f'{R}/results/baselines/baselines_other_folds.csv')
bm = bl.groupby(['dataset', 'baseline', 'seed']).AUROC.mean().groupby(['dataset', 'baseline']).mean()
crd_bl = {'NN_full_matrix_GIP': 0.946, 'NN_per_fold_GIP': 0.632, 'disease_popularity': 0.736}  # Table 2
def bget(d, k): return crd_bl[k] if d == 'CircR2Disease' else bm[(d, k)]
panels = [('a  GraphCDA', lambda d, p: gm.get((d, p), np.nan)),
          ('b  KATZHCDA variant', lambda d, p: km[(d, p)]),
          ('c  Training-free nearest neighbour',
           lambda d, p: bget(d, 'NN_full_matrix_GIP' if p == 'leaky' else 'NN_per_fold_GIP'))]
fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.8), sharey=True, gridspec_kw={'wspace': 0.16})
for ax, (title, get) in zip(axs, panels):
    for yi, d in zip(y, DS):
        lv, cv, pop = get(d, 'leaky'), get(d, 'clean'), bget(d, 'disease_popularity')
        ax.scatter(pop, yi, marker='|', s=110, color=REF, lw=2, zorder=2)
        if np.isnan(lv):
            ax.text(0.22, yi, 'not run (CPU cost)', va='center', fontsize=7, color=INK2, style='italic', bbox=dict(fc='white', ec='none', pad=1), zorder=5); continue
        ax.plot([cv, lv], [yi, yi], color=AXIS, lw=1.2, zorder=1)
        ax.scatter(lv, yi, s=36, color=LEAKY, zorder=3, edgecolor='white', lw=1)
        ax.scatter(cv, yi, s=36, color=CLEAN, zorder=3, edgecolor='white', lw=1)
    ax.axvline(0.5, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=0)
    ax.set_xlim(0.2, 1.0); ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_title(title); ax.set_xlabel('AUROC'); hgrid(ax)
axs[0].set_yticks(y, [lab(d) for d in DS])
fig.legend(handles=[Line2D([], [], marker='o', ls='', color=LEAKY, label='similarity from the full matrix (leaky)'),
                    Line2D([], [], marker='o', ls='', color=CLEAN, label='similarity rebuilt per fold (clean)'),
                    Line2D([], [], marker='|', ls='', color=REF, ms=10, mew=2, label='disease popularity'),
                    Line2D([], [], color=INK2, lw=0.8, ls=(0, (3, 3)), label='chance')],
           loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.16), fontsize=7.5)
save(fig, 'Figure3')

# ---------------------------------------------------------------- Figure 3
n = pd.concat(pd.read_csv(f) for f in glob.glob(f'{R}/results/negatives/negatives_metrics_*.csv'))
order = ['random_1to1', 'random_1to5', 'degmatch_1to1', 'permuted']
names = ['random 1:1\n(as shipped)', 'random 1:5', 'degree-matched\n1:1', 'random 1:1,\nlabels permuted']
cols = [CLEAN, CLEAN, LEAKY, INK2]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True, gridspec_kw={'wspace': 0.15})
rng = np.random.default_rng(1)
for ax, col, ttl, xl in [(a, 'AUROC', 'a  AUROC, clean protocol', 'AUROC'),
                         (b, 'rho_score_circdeg', 'b  Score vs circRNA training degree', 'Spearman correlation')]:
    for i, v in enumerate(order):
        vals = n[n.variant == v][col].values
        yy = len(order) - 1 - i
        ax.scatter(vals, yy + rng.uniform(-0.16, 0.16, len(vals)), s=10, color=cols[i], alpha=0.55, lw=0)
        ax.plot([vals.mean()] * 2, [yy - 0.3, yy + 0.3], color=INK, lw=1.8)
        ax.text(vals.mean(), yy + 0.36, f'{vals.mean():.2f}', ha='center', fontsize=7.5, color=INK)
    ax.set_yticks(range(len(order)), names[::-1], fontsize=7.5); ax.set_xlabel(xl)
    if ax is b: ax.tick_params(labelleft=False); ax.set_title(ttl); hgrid(ax)
a.axvline(0.5, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=0); a.set_xlim(0.15, 0.8)
a.set_title('a  AUROC, clean protocol'); b.set_title('b  Score vs circRNA training degree')
b.axvline(0, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=0); b.set_xlim(-0.5, 1.0)
a.text(0.02, -0.33, 'Training negatives of the random forest; dots = 25 folds (5 seeds × 5), bar = mean',
       transform=a.transAxes, fontsize=7, color=INK2)
save(fig, 'Figure2')

# ---------------------------------------------------------------- Figure 4
cs = pd.concat(pd.read_csv(f) for f in glob.glob(f'{R}/results/case_studies/*/case_CircR2Disease_seed*.csv'))
cs = cs[cs.disease != 'Lung cancer']
t = cs.groupby(['disease', 'protocol'])[['top30', 'chance_top30', 'n_known']].mean().unstack()
t = t.sort_values(('n_known', 'leaky'))
fig, ax = plt.subplots(figsize=(5.6, 5.0))
for yi, (dname, r) in enumerate(t.iterrows()):
    lv, cv, ch, nk = r[('top30', 'leaky')], r[('top30', 'clean')], r[('chance_top30', 'leaky')], r[('n_known', 'leaky')]
    ax.plot([min(lv, cv), max(lv, cv)], [yi, yi], color=AXIS, lw=1.2, zorder=1)
    ax.scatter(ch, yi, marker='|', s=90, color=INK2, lw=1.6, zorder=2)
    ax.scatter(lv, yi, s=30, color=LEAKY, zorder=3, edgecolor='white', lw=1)
    ax.scatter(cv, yi, s=62, facecolor='none', edgecolor=CLEAN, lw=1.6, zorder=4)
    ax.text(16.3, yi, f'{int(nk)}', va='center', fontsize=7.5, color=INK2, ha='right')
ax.text(16.3, len(t) - 0.2, 'links', fontsize=7, color=INK2, ha='right')
ax.set_yticks(range(len(t)), [d.replace('Diabetes retinopathy', 'Diabetic retinopathy') for d in t.index], fontsize=7.5)
ax.set_xlim(-0.5, 16.5); ax.set_xlabel('removed links recovered in the top 30 (mean of 3 seeds)')
ax.set_title('De novo case studies on CircR2Disease (18 diseases with at least 10 links)'); hgrid(ax)
tot = t.sum()
ax.text(0.5, -0.27, f"All 18 diseases: leaky {tot[('top30','leaky')]:.0f}, clean {tot[('top30','clean')]:.0f}, "
        f"chance {tot[('chance_top30','leaky')]:.1f} of {tot[('n_known','leaky')]:.0f}",
        transform=ax.transAxes, ha='center', fontsize=7.5, color=INK)
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=LEAKY, label='leaky (shipped similarities)'),
                   Line2D([], [], marker='o', ls='', mfc='none', mec=CLEAN, mew=1.6, ms=7, label='clean (rebuilt similarities)'),
                   Line2D([], [], marker='|', ls='', color=INK2, ms=9, mew=1.6, label='expected by chance')],
          loc='lower center', bbox_to_anchor=(0.45, -0.2), ncol=3, fontsize=7.5)
save(fig, 'Figure4')
print('done')
