"""CAFA-style evaluation: protein-centric Fmax, Smin, micro-AUPR and hierarchy-violation rate.

``propagate=True`` evaluates predictions closed under the true-path rule. This is computed exactly
and fast by max-propagating the scores once (see go_dag.propagate_scores).
"""
import numpy as np
from sklearn.metrics import average_precision_score

from .go_dag import propagate_scores, violation_mask

THRESHOLDS = np.round(np.arange(0.01, 1.0001, 0.01), 2)


def _eligible(Y):
    """Evaluate only proteins with >=1 true term in the label space (CAFA convention)."""
    return Y.sum(axis=1) > 0


def _prep(Y, S, A, propagate):
    keep = _eligible(Y)
    S = np.asarray(S, dtype=np.float32)
    if propagate:
        S = propagate_scores(S, A)
    return Y[keep].astype(bool), S[keep]


def protein_counts(Y, S, thresholds=THRESHOLDS):
    """Per-threshold, per-protein counts: tp[k, i], n_pred[k, i] and n_true[i] (Y, S already filtered)."""
    tp = np.zeros((len(thresholds), len(Y)), dtype=np.int32)
    npred = np.zeros_like(tp)
    for k, t in enumerate(thresholds):
        P = S >= t
        tp[k] = (P & Y).sum(axis=1)
        npred[k] = P.sum(axis=1)
    return tp, npred, Y.sum(axis=1)


def _fmax_from_counts(tp, npred, ntrue, thresholds, idx=None):
    if idx is not None:
        tp, npred, ntrue = tp[:, idx], npred[:, idx], ntrue[idx]
    best = (0.0, None, 0.0, 0.0)
    for k, t in enumerate(thresholds):
        cov = npred[k] > 0
        if not cov.any():
            continue
        pr = (tp[k, cov] / npred[k, cov]).mean()
        rc = (tp[k] / ntrue).mean()
        f = 0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc)
        if f > best[0]:
            best = (float(f), float(t), float(pr), float(rc))
    return best


def fmax(Y, S, A=None, propagate=False, thresholds=THRESHOLDS):
    """Protein-centric Fmax. precision(t) is averaged over proteins with >=1 prediction at t,
    recall(t) over all evaluated proteins. Returns (fmax, best_threshold, precision, recall)."""
    Y, S = _prep(Y, S, A, propagate)
    return _fmax_from_counts(*protein_counts(Y, S, thresholds), thresholds)


def fmax_ci(Y, S, A=None, propagate=False, n_boot=100, seed=0, alpha=0.05, thresholds=THRESHOLDS):
    """Percentile bootstrap CI of Fmax over proteins (threshold re-optimised in every resample)."""
    Y, S = _prep(Y, S, A, propagate)
    tp, npred, ntrue = protein_counts(Y, S, thresholds)
    rng = np.random.default_rng(seed)
    vals = [_fmax_from_counts(tp, npred, ntrue, thresholds, rng.integers(0, len(Y), len(Y)))[0]
            for _ in range(n_boot)]
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def smin(Y, S, ia, A=None, propagate=False, thresholds=THRESHOLDS):
    """Minimum semantic distance (Clark & Radivojac 2013). Returns (smin, best_threshold)."""
    Y, S = _prep(Y, S, A, propagate)
    ia = np.asarray(ia, dtype=np.float64)
    true_ia = Y.astype(np.float64) @ ia
    best = (np.inf, None)
    for t in thresholds:
        P = S >= t
        tp_ia = (P & Y).astype(np.float64) @ ia
        ru = (true_ia - tp_ia).mean()
        mi = (P.astype(np.float64) @ ia - tp_ia).mean()
        s = float(np.sqrt(ru ** 2 + mi ** 2))
        if s < best[0]:
            best = (s, float(t))
    return best


def micro_aupr(Y, S):
    keep = _eligible(Y)
    y, s = Y[keep].ravel(), np.asarray(S)[keep].ravel()
    if y.sum() == 0:
        return float('nan')
    return float(average_precision_score(y, s))


def violation_rate(Y, S, A, threshold):
    """Fraction of evaluated proteins whose thresholded prediction set is not ancestor-closed."""
    keep = _eligible(Y)
    P = (np.asarray(S)[keep] >= threshold).astype(np.uint8)
    return float(violation_mask(P, A).mean())


def evaluate(Y, S, ia, A, propagate=False, n_boot=0, seed=0):
    """All metrics for one method / aspect. Violation is measured at the Fmax threshold."""
    S = np.asarray(S, dtype=np.float32)
    if propagate:
        S = propagate_scores(S, A)
    f, t, pr, rc = fmax(Y, S)
    r = {'Fmax': f, 'tau': t, 'precision': pr, 'recall': rc, 'Smin': smin(Y, S, ia)[0],
         'AUPR': micro_aupr(Y, S), 'violation': violation_rate(Y, S, A, t) if t is not None else float('nan'),
         'n_proteins': int(_eligible(Y).sum())}
    if n_boot:
        r['Fmax_lo'], r['Fmax_hi'] = fmax_ci(Y, S, n_boot=n_boot, seed=seed)
    return r
