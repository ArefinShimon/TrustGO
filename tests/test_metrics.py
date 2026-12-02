import numpy as np, pytest
from trustgo import metrics as M

def test_fmax_perfect_and_hand_example():
    Y = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 0]], np.uint8)   # last protein has no labels -> ignored
    f, t, pr, rc = M.fmax(Y, Y.astype(float))
    assert f == pytest.approx(1.0)
    S = np.array([[0.9, 0.2, 0.8], [0.1, 0.7, 0.0], [0.5, 0.5, 0.5]])
    # at tau in (0.2, 0.7]: p1 predicts {0,2} (1 TP / 2), p2 predicts {1} (1 TP / 1)
    # precision = (0.5 + 1)/2 = 0.75, recall = (1/2 + 1/2)/2 = 0.5 -> F = 0.6
    # at tau <= 0.2: p1 {0,1,2} (2/3), p2 {1} -> pr = (2/3+1)/2 = 0.8333, rc = (1 + .5)/2 = .75 -> F = 0.7895
    f, t, pr, rc = M.fmax(Y, S)
    assert f == pytest.approx(2 * (5 / 6) * 0.75 / (5 / 6 + 0.75))
    assert t == pytest.approx(0.11)  # first threshold that yields the max (0.11..0.20 tie, then p2 loses term0)

def test_smin_zero_for_perfect():
    Y = np.array([[1, 0], [1, 1]], np.uint8)
    s, _ = M.smin(Y, Y.astype(float), np.array([1.0, 2.0]))
    assert s == pytest.approx(0.0)

def test_smin_value():
    Y = np.array([[1, 0]], np.uint8)
    S = np.array([[0.0, 1.0]])
    ia = np.array([1.0, 2.0])
    s, _ = M.smin(Y, S, ia, thresholds=[0.5])   # ru = 1 (missed term0), mi = 2 (false term1)
    assert s == pytest.approx(np.sqrt(5))

def test_violation_and_evaluate():
    A = np.array([[0, 0], [1, 0]], np.uint8)    # term1 is a child of term0
    Y = np.array([[1, 1], [1, 0]], np.uint8)
    S = np.array([[0.2, 0.9], [0.9, 0.1]])
    assert M.violation_rate(Y, S, A, 0.5) == pytest.approx(0.5)
    r = M.evaluate(Y, S, np.ones(2), A)
    rp = M.evaluate(Y, S, np.ones(2), A, propagate=True)
    assert rp['violation'] == 0.0 and rp['Fmax'] >= r['Fmax'] - 1e-9
    lo, hi = M.fmax_ci(Y, S, n_boot=20)
    assert 0 <= lo <= hi <= 1
    r2 = M.evaluate(Y, S, np.ones(2), A, n_boot=10)
    assert r2['Fmax_lo'] <= r2['Fmax'] + 1e-9

def test_propagation_equivalence_and_smin_matches_naive():
    from trustgo import go_dag as G
    rng = np.random.default_rng(3)
    T = 12
    A = np.zeros((T, T), np.uint8)              # random DAG: ancestors have smaller index
    for i in range(1, T):
        p = rng.integers(0, i); A[i, p] = 1; A[i] |= A[p]
    S = rng.random((30, T)).astype(np.float32)
    Y = (rng.random((30, T)) < 0.3).astype(np.uint8)
    Y = G.close_predictions(Y, A)
    PS = G.propagate_scores(S, A)
    for t in (0.2, 0.5, 0.8):
        assert np.array_equal((PS >= t).astype(np.uint8), G.close_predictions((S >= t).astype(np.uint8), A))
    assert not G.violation_mask((PS >= 0.5).astype(np.uint8), A).any()
    ia = rng.random(T)
    keep = Y.sum(1) > 0
    best = np.inf
    for t in M.THRESHOLDS:                    # brute-force reference for Smin
        P = S[keep] >= t; Yk = Y[keep].astype(bool)
        ru = ((Yk & ~P) * ia).sum(1).mean(); mi = ((P & ~Yk) * ia).sum(1).mean()
        best = min(best, np.sqrt(ru ** 2 + mi ** 2))
    assert M.smin(Y, S, ia)[0] == pytest.approx(best)
