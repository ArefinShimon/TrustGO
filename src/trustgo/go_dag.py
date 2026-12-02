"""Gene Ontology DAG: parsing, topological order, ancestors, label propagation and consistency."""
from collections import defaultdict

import numpy as np

ROOTS = {'molecular_function': 'GO:0003674',
         'biological_process': 'GO:0008150',
         'cellular_component': 'GO:0005575'}
ASPECT2NS = {'MFO': 'molecular_function', 'BPO': 'biological_process', 'CCO': 'cellular_component'}


def parse_obo(path, rels=('part_of',)):
    """Return {term: {id, name, namespace, parents:set, obsolete:bool, alt_ids:list}}.

    Parents are taken from ``is_a`` and the listed ``relationship`` types.
    """
    go, cur = {}, None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line == '[Term]':
                cur = {'parents': set(), 'obsolete': False, 'alt_ids': []}
                continue
            if line.startswith('[') and line.endswith(']'):
                cur = None
                continue
            if cur is None or ': ' not in line:
                continue
            k, v = line.split(': ', 1)
            if k == 'id':
                go[v] = cur
                cur['id'] = v
            elif k == 'name':
                cur['name'] = v
            elif k == 'namespace':
                cur['namespace'] = v
            elif k == 'is_obsolete' and v.startswith('true'):
                cur['obsolete'] = True
            elif k == 'alt_id':
                cur['alt_ids'].append(v)
            elif k == 'is_a':
                cur['parents'].add(v.split()[0])
            elif k == 'relationship':
                r, t = v.split()[:2]
                if r in rels:
                    cur['parents'].add(t)
    return go


def obo_version(path):
    with open(path) as f:
        for _ in range(20):
            line = f.readline()
            if line.startswith('data-version:'):
                return line.split(':', 1)[1].strip()
    return 'unknown'


def alt_map(go):
    return {a: t for t, d in go.items() for a in d['alt_ids']}


def topo_order(go):
    """Kahn's algorithm on child->parent edges. Returns terms with every parent before its children."""
    indeg = {t: 0 for t in go}
    children = defaultdict(list)
    for t, d in go.items():
        for p in d['parents']:
            if p in go:
                children[p].append(t)
                indeg[t] += 1
    stack = [t for t, k in indeg.items() if k == 0]
    order = []
    while stack:
        t = stack.pop()
        order.append(t)
        for c in children[t]:
            indeg[c] -= 1
            if indeg[c] == 0:
                stack.append(c)
    if len(order) != len(go):
        raise ValueError('cycle detected in GO graph')
    return order


def ancestors(go, order=None):
    """Return {term: set of all (transitive) ancestors}, excluding the term itself."""
    order = order or topo_order(go)
    anc = {}
    for t in order:
        s = set()
        for p in go[t]['parents']:
            if p in go:
                s |= {p} | anc[p]
        anc[t] = s
    return anc


def clean_and_propagate(terms_df, go, anc):
    """Map alt IDs, drop unknown/obsolete terms and propagate to ancestors.

    Returns (dict id -> ancestor-closed set of terms, dict of cleaning statistics).
    """
    amap = alt_map(go)
    t = terms_df.copy()
    t['term'] = t['term'].map(lambda x: amap.get(x, x))
    unknown = ~t['term'].isin(go.keys())
    obsolete = t['term'].map(lambda x: go.get(x, {}).get('obsolete', False)).astype(bool)
    stats = {'annotations': int(len(t)), 'unknown': int(unknown.sum()), 'obsolete': int(obsolete.sum())}
    t = t[~unknown & ~obsolete]
    prop = {}
    for pid, grp in t.groupby('id')['term']:
        s = set(grp)
        for x in list(s):
            s |= anc[x]
        prop[pid] = s
    stats['proteins'] = len(prop)
    return prop, stats


def label_space(train_ids, prop, go, namespace, min_count=50):
    """Terms of one namespace (root excluded) annotated to >= min_count training proteins, most frequent first."""
    root = ROOTS[namespace]
    cnt = defaultdict(int)
    for pid in train_ids:
        for t in prop.get(pid, ()):
            if t != root and go[t].get('namespace') == namespace:
                cnt[t] += 1
    return sorted((t for t, c in cnt.items() if c >= min_count), key=lambda t: (-cnt[t], t))


def label_matrix(ids, prop, terms):
    """Binary uint8 matrix (len(ids) x len(terms))."""
    idx = {t: j for j, t in enumerate(terms)}
    Y = np.zeros((len(ids), len(terms)), dtype=np.uint8)
    for i, pid in enumerate(ids):
        for t in prop.get(pid, ()):
            j = idx.get(t)
            if j is not None:
                Y[i, j] = 1
    return Y


def ancestor_matrix(terms, anc):
    """A[i, j] = 1 if terms[j] is an ancestor of terms[i] (restricted to the given term list)."""
    idx = {t: j for j, t in enumerate(terms)}
    A = np.zeros((len(terms), len(terms)), dtype=np.uint8)
    for i, t in enumerate(terms):
        for a in anc[t]:
            j = idx.get(a)
            if j is not None:
                A[i, j] = 1
    return A


def close_predictions(P, A):
    """Add all in-space ancestors to a binary prediction matrix (true-path rule)."""
    req = (P.astype(np.float32) @ A.astype(np.float32)) > 0
    return (P.astype(bool) | req).astype(np.uint8)


def violation_mask(P, A):
    """Per protein: True if some predicted term lacks an in-space ancestor in the prediction."""
    req = (P.astype(np.float32) @ A.astype(np.float32)) > 0
    return (req & ~P.astype(bool)).any(axis=1)


def propagate_scores(S, A):
    """Max over each term and all its in-space descendants, using the ancestor matrix A.

    Thresholding the result at t gives exactly the ancestor closure of {terms with score >= t},
    so it is a fast, exact replacement for closing binary predictions at every threshold.
    """
    S = np.asarray(S, dtype=np.float32)
    out = S.copy()
    desc = [np.flatnonzero(A[:, j]) for j in range(A.shape[1])]   # rows whose ancestor is j
    for j, d in enumerate(desc):
        if len(d):
            np.maximum(out[:, j], S[:, d].max(axis=1), out=out[:, j])
    return out


def max_propagate(S, terms, go):
    """Monotone max-propagation of scores (children -> parents), Eq. (1) of the paper.

    After this, score(parent) >= score(child) for every in-space edge, so every threshold set is
    ancestor-closed.
    """
    idx = {t: j for j, t in enumerate(terms)}
    sub = {t: {'parents': {p for p in go[t]['parents'] if p in idx}} for t in terms}
    order = topo_order(sub)  # parents first
    S = S.astype(np.float32, copy=True)
    for t in reversed(order):  # leaves first
        j = idx[t]
        for p in sub[t]['parents']:
            k = idx[p]
            np.maximum(S[:, k], S[:, j], out=S[:, k])
    return S


def information_accretion(train_ids, prop, terms, go):
    """IA(t) = -log2 P(t | all direct parents of t), estimated on training proteins (Clark & Radivojac 2013)."""
    cols = sorted(set(terms) | {p for t in terms for p in go[t]['parents'] if p in go})
    M = label_matrix(train_ids, prop, cols).astype(bool)
    cidx = {t: j for j, t in enumerate(cols)}
    ia = np.zeros(len(terms), dtype=np.float64)
    for i, t in enumerate(terms):
        n_t = M[:, cidx[t]].sum()
        pa = [cidx[p] for p in go[t]['parents'] if p in cidx]
        n_pa = M[:, pa].all(axis=1).sum() if pa else len(train_ids)
        if n_t > 0 and n_pa > 0:
            ia[i] = -np.log2(n_t / n_pa)
    return ia
