"""Build GraphCDA-format inputs for the five other benchmarks from GraphCDA's raw Excel files.

Rules (written down so the paper can state them):
  * all species kept by default, which reproduces the dataset sizes in GraphCDA's Table 1
    (its text says non-human records were removed, but its counts include them);
    pass --human to keep human records only;
  * circRNA-disease: the circRNA name, or its circBase id where the name is '-';
  * names trimmed, internal whitespace collapsed; matching is case-insensitive;
  * duplicate circRNA-disease pairs counted once;
  * records with an empty circRNA or disease name dropped.
Similarity: the paper describes only CircR2Disease's recipe; for the other five we use the GIP kernel
(the paper's own fallback) on both sides. c_c.csv / d_d.csv are GIP on the FULL matrix, as a shipped file
would be; 'disease semantic similarity.csv' is all zeros, so the clean protocol rebuilds GIP from
training folds only.
Usage: python build_other_datasets.py <otherdatasets dir> <output dir> [--human]
"""
import sys, os, re
import numpy as np, pandas as pd

src, out = sys.argv[1], sys.argv[2]
HUMAN = '--human' in sys.argv

def norm(s):
    if pd.isna(s): return None
    s = re.sub(r'\s+', ' ', str(s)).strip()
    return s if s and s.upper() not in ('N/A', 'NA', '-') else None

def human(col):
    if not HUMAN: return pd.Series(True, index=col.index)
    return col.astype(str).str.strip().str.lower().isin(['human', 'homo sapiens', 'hsa'])

specs = {
  'circ2Disease':    lambda: pd.read_excel(f'{src}/circ2Disease/circ2disease.xlsx', header=None).rename(columns={0: 'c', 9: 'd'}),
  'circAtlas':       lambda: (lambda x: x[human(x.Species)])(pd.read_excel(f'{src}/circAtlas/circAtlas.xlsx')).rename(columns={'circRNA name': 'c', 'Disease Name': 'd'}),
  'circFunBase':     lambda: pd.read_excel(f'{src}/circFunBase/circFunbase DataSet.xlsx').rename(columns={'circRNA': 'c', 'disease': 'd'}),
  'circR2Disease2.0':lambda: (lambda x: x[human(x.Species)])(pd.read_excel(f'{src}/circR2Disease2.0/The circRNA-disease entries.xlsx')).rename(columns={'circRNA Name': 'c', 'Disease Name': 'd'}),
  'circRNA-disease': lambda: (lambda x: x[human(x.species)].assign(
        c=lambda y: y['circRNA name'].where(y['circRNA name'].astype(str).str.strip() != '-', y['circRNA id']))
        )(pd.read_excel(f'{src}/circRNA-disease/2017-12-25.xlsx')).rename(columns={'disease': 'd'}),
}

def gip(A):
    sq = (A ** 2).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2 * A @ A.T
    return np.exp(-np.maximum(d2, 0) / sq.mean())

rows = []
paper = {'circ2Disease': (237, 60, 273), 'circAtlas': (776, 110, 854), 'circFunBase': (2597, 64, 2984),
         'circR2Disease2.0': (3077, 307, 4201), 'circRNA-disease': (331, 48, 354)}
for name, load in specs.items():
    raw = load()
    n_raw = len(raw)
    df = pd.DataFrame({'c': raw['c'].map(norm), 'd': raw['d'].map(norm)}).dropna()
    df['ck'], df['dk'] = df.c.str.lower(), df.d.str.lower()
    df = df.drop_duplicates(['ck', 'dk'])
    cs = df.drop_duplicates('ck').sort_values('ck'); ds = df.drop_duplicates('dk').sort_values('dk')
    ci = {k: i for i, k in enumerate(cs.ck)}; di = {k: i for i, k in enumerate(ds.dk)}
    A = np.zeros((len(ci), len(di)))
    for c, d in zip(df.ck, df.dk): A[ci[c], di[d]] = 1
    o = f'{out}/{name}'; os.makedirs(o, exist_ok=True)
    fmt = lambda M, f: np.savetxt(f'{o}/{f}', M, delimiter=',', fmt='%.10g')
    fmt(A, 'c_d.csv'); fmt(gip(A), 'c_c.csv'); fmt(gip(A.T), 'd_d.csv')
    fmt(np.zeros((len(di), len(di))), 'disease semantic similarity.csv')
    cs.c.to_csv(f'{o}/circname.txt', index=False, header=False)
    ds.d.to_csv(f'{o}/disname.txt', index=False, header=False)
    deg = A.sum(1)
    rows.append(dict(dataset=name, raw_records=n_raw, circRNAs=A.shape[0], diseases=A.shape[1],
                     associations=int(A.sum()), paper_table1='%d / %d / %d' % paper[name], pct_circ_one_assoc=round(100 * (deg == 1).mean(), 1)))
s = pd.DataFrame(rows); s.to_csv(f'{out}/build_summary.csv', index=False); print(s.to_string(index=False))
