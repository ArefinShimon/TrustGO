import numpy as np, pandas as pd, pytest
from trustgo import splits as SP, baselines as B

def test_cluster_split_disjoint_and_fractions(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for c in range(500):
        for k in range(rng.integers(1, 6)):
            rows.append((f'c{c}', f'c{c}_m{k}'))
    p = tmp_path / 'cl.tsv'
    pd.DataFrame(rows).to_csv(p, sep='\t', header=False, index=False)
    cl = SP.read_clusters(p)
    s = SP.cluster_split(cl, seed=42)
    assert SP.check_disjoint(s)
    summ = SP.split_summary(s)
    assert list(summ.index) == ['train', 'val', 'calib', 'test']
    assert abs(summ.loc['train', 'fraction'] - 0.7) < 0.02
    s2 = SP.cluster_split(cl, seed=42)
    assert (s['split'] == s2['split']).all()   # deterministic

def test_naive_and_diamond_scores():
    Ytr = np.array([[1, 0, 1], [0, 1, 1]], np.float32)
    assert B.naive_scores(Ytr, 2).shape == (2, 3)
    hits = pd.DataFrame({'qseqid': ['q1', 'q1', 'q2'], 'sseqid': ['t1', 't2', 't2'],
                         'pident': [80.0, 40.0, 50.0], 'length': [100, 100, 50], 'qlen': [100, 100, 200],
                         'slen': [100, 100, 100], 'bitscore': [300.0, 100.0, 50.0], 'evalue': [0, 0, 0]})
    hits['qcov'] = hits['length'] / hits['qlen']
    S = B.diamond_scores(hits, ['q1', 'q2', 'q3'], ['t1', 't2'], Ytr, mode='weighted')
    assert S[0] == pytest.approx([0.75, 0.25, 1.0]) and S[1] == pytest.approx([0, 1, 1]) and S[2].sum() == 0
    T = B.diamond_scores(hits, ['q1', 'q2', 'q3'], ['t1', 't2'], Ytr, mode='top')
    assert T[0] == pytest.approx([0.8, 0, 0.8])
    mi = B.max_identity(hits, ['q1', 'q2', 'q3'])
    assert list(mi) == [80.0, 50.0, 0.0]
    assert list(B.max_identity(hits, ['q1', 'q2'], min_qcov=0.5)) == [80.0, 0.0]
