"""Multi-label classifier on PLM embeddings, implemented in NumPy (logistic regression or 1-hidden-layer MLP).

Trained with binary cross-entropy, Adam and early stopping on validation loss. Pure NumPy keeps the
code dependency-free and fully unit-tested; on Colab CPUs it trains a linear head on ~70k x 640
embeddings in seconds per epoch.
"""
import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class MultiLabelHead:
    def __init__(self, hidden=0, lr=1e-3, weight_decay=1e-5, batch_size=256, max_epochs=50,
                 patience=5, seed=42, verbose=True):
        self.hidden, self.lr, self.wd = hidden, lr, weight_decay
        self.bs, self.max_epochs, self.patience = batch_size, max_epochs, patience
        self.seed, self.verbose = seed, verbose

    # ---------- parameters ----------
    def _init(self, d, k):
        rng = np.random.default_rng(self.seed)
        if self.hidden:
            self.p = {'W1': (rng.standard_normal((d, self.hidden)) * np.sqrt(2.0 / d)).astype(np.float32),
                      'b1': np.zeros(self.hidden, np.float32),
                      'W2': (rng.standard_normal((self.hidden, k)) * np.sqrt(1.0 / self.hidden)).astype(np.float32),
                      'b2': np.zeros(k, np.float32)}
        else:
            self.p = {'W2': (rng.standard_normal((d, k)) * 0.01).astype(np.float32),
                      'b2': np.zeros(k, np.float32)}
        self.m = {n: np.zeros_like(v) for n, v in self.p.items()}
        self.v = {n: np.zeros_like(v) for n, v in self.p.items()}
        self.t = 0

    def _forward(self, X):
        if self.hidden:
            a = X @ self.p['W1'] + self.p['b1']
            h = np.maximum(a, 0)
            return h @ self.p['W2'] + self.p['b2'], (X, a, h)
        return X @ self.p['W2'] + self.p['b2'], (X, None, X)

    def _step(self, X, Y):
        z, (Xin, a, h) = self._forward(X)
        g = (_sigmoid(z) - Y) / len(X)               # dL/dz for mean BCE (summed over labels)
        grads = {'W2': h.T @ g, 'b2': g.sum(0)}
        if self.hidden:
            gh = (g @ self.p['W2'].T) * (a > 0)
            grads['W1'] = Xin.T @ gh
            grads['b1'] = gh.sum(0)
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for n in self.p:
            gr = grads[n] + (self.wd * self.p[n] if n.startswith('W') else 0)
            self.m[n] = b1 * self.m[n] + (1 - b1) * gr
            self.v[n] = b2 * self.v[n] + (1 - b2) * gr * gr
            mh = self.m[n] / (1 - b1 ** self.t)
            vh = self.v[n] / (1 - b2 ** self.t)
            self.p[n] -= (self.lr * mh / (np.sqrt(vh) + eps)).astype(np.float32)

    # ---------- public API ----------
    def standardise(self, X, fit=False):
        if fit:
            self.mu = X.mean(0).astype(np.float32)
            self.sd = (X.std(0) + 1e-6).astype(np.float32)
        return ((X - self.mu) / self.sd).astype(np.float32)

    def loss(self, X, Y):
        z, _ = self._forward(X)
        p = np.clip(_sigmoid(z), 1e-7, 1 - 1e-7)
        return float(-(Y * np.log(p) + (1 - Y) * np.log(1 - p)).sum(1).mean())

    def fit(self, X, Y, Xval, Yval):
        X = self.standardise(X, fit=True)
        Xval = self.standardise(Xval)
        Yval = Yval.astype(np.float32)          # Y stays uint8; batches are cast on the fly (saves RAM)
        self._init(X.shape[1], Y.shape[1])
        rng = np.random.default_rng(self.seed)
        best, best_p, wait = np.inf, None, 0
        self.history = []
        for ep in range(self.max_epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), self.bs):
                b = perm[s:s + self.bs]
                self._step(X[b], Y[b].astype(np.float32))
            vl = self.loss(Xval, Yval)
            self.history.append(vl)
            if self.verbose:
                print(f'epoch {ep + 1:3d}  val BCE {vl:.4f}')
            if vl < best - 1e-4:
                best, best_p, wait = vl, {n: v.copy() for n, v in self.p.items()}, 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.p = best_p
        return self

    def predict_proba(self, X, batch=4096):
        X = self.standardise(X)
        out = [_sigmoid(self._forward(X[s:s + batch])[0]) for s in range(0, len(X), batch)]
        return np.vstack(out).astype(np.float32)
