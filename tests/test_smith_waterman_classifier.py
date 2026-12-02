import numpy as np, pytest
from trustgo.smith_waterman import smith_waterman, BLOSUM62, _AA
from trustgo.classifier import MultiLabelHead
from trustgo.embed import windows, make_batches

def test_blosum62_sane():
    for a in _AA:
        for b in _AA:
            assert BLOSUM62[(a, b)] == BLOSUM62[(b, a)]
    diag = dict(A=4, R=5, N=6, D=6, C=9, Q=5, E=5, G=6, H=8, I=4, L=4, K=5, M=5, F=6, P=7, S=4, T=5, W=11, Y=7, V=4)
    for a, v in diag.items():
        assert BLOSUM62[(a, a)] == v
    assert BLOSUM62[('W', 'C')] == -2 and BLOSUM62[('E', 'D')] == 2 and BLOSUM62[('I', 'V')] == 3

def _linear_sw(a, b, gap):
    n, m = len(a), len(b); H = [[0]*(m+1) for _ in range(n+1)]; best = 0
    for i in range(1, n+1):
        for j in range(1, m+1):
            H[i][j] = max(0, H[i-1][j-1] + BLOSUM62[(a[i-1], b[j-1])], H[i-1][j] - gap, H[i][j-1] - gap)
            best = max(best, H[i][j])
    return best

def test_identical_and_against_linear_reference():
    s = 'MKTAYIAKQRQISFVKSHFSRQ'
    r = smith_waterman(s, s)
    assert r['identity'] == 1.0 and r['score'] == sum(BLOSUM62[(c, c)] for c in s)
    rng = np.random.default_rng(1)
    aa = 'ACDEFGHIKLMNPQRSTVWY'
    for _ in range(25):
        a = ''.join(rng.choice(list(aa), rng.integers(5, 40)))
        b = ''.join(rng.choice(list(aa), rng.integers(5, 40)))
        assert smith_waterman(a, b, gap_open=0, gap_extend=4)['score'] == _linear_sw(a, b, 4)

def test_gap_identity():
    a = 'MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ'
    b = a[:15] + a[18:]                         # 3-residue deletion
    r = smith_waterman(a, b)
    assert r['length'] == len(a) and r['matches'] == len(b)
    assert r['identity'] == pytest.approx(len(b) / len(a))
    assert smith_waterman('MKUTAO', 'MKCTAK')['identity'] == 1.0   # U->C, O->K mapping

def test_classifier_learns():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((600, 10)).astype(np.float32)
    W = rng.standard_normal((10, 3))
    Y = (X @ W > 0).astype(np.uint8)
    for hidden in (0, 16):
        m = MultiLabelHead(hidden=hidden, lr=1e-2, max_epochs=30, verbose=False).fit(X[:400], Y[:400], X[400:500], Y[400:500])
        acc = ((m.predict_proba(X[500:]) > 0.5) == Y[500:]).mean()
        assert acc > 0.9, (hidden, acc)

def test_windows_and_batches():
    assert [len(w) for w in windows('A' * 2500, 1022)] == [1022, 1022, 456]
    items = [(i, 'A' * L) for i, L in enumerate([10, 20, 30, 500, 1000])]
    b = make_batches(items, 1100)
    assert sum(len(x) for x in b) == 5
    for batch in b:
        assert len(batch) * max(len(s) + 2 for _, s in batch) <= 1100 or len(batch) == 1
