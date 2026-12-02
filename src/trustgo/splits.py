"""Homology-clustered splits from MMseqs2 cluster tables."""
import numpy as np
import pandas as pd

SPLIT_FRACTIONS = {'train': 0.70, 'val': 0.10, 'calib': 0.10, 'test': 0.10}


def read_clusters(path):
    """MMseqs2 ``*_cluster.tsv`` (representative \\t member) -> DataFrame(id, cluster)."""
    df = pd.read_csv(path, sep='\t', header=None, names=['cluster', 'id'], dtype=str)
    return df[['id', 'cluster']].drop_duplicates('id')


def cluster_split(clusters, fractions=SPLIT_FRACTIONS, seed=42):
    """Assign whole clusters to splits so that protein counts approximate ``fractions``.

    Clusters are shuffled with ``seed`` and filled greedily into the split that is furthest below
    its target, so no cluster is ever divided between splits.
    """
    sizes = clusters.groupby('cluster').size()
    rng = np.random.default_rng(seed)
    order = sizes.index.to_numpy().copy()
    rng.shuffle(order)
    total = sizes.sum()
    names = list(fractions)
    target = np.array([fractions[n] * total for n in names])
    filled = np.zeros(len(names))
    assign = {}
    for c in order:
        k = int(np.argmax(target - filled))
        assign[c] = names[k]
        filled[k] += sizes[c]
    out = clusters.copy()
    out['split'] = out['cluster'].map(assign)
    return out


def split_summary(split_df):
    g = split_df.groupby('split').agg(proteins=('id', 'size'), clusters=('cluster', 'nunique'))
    g['fraction'] = (g['proteins'] / g['proteins'].sum()).round(3)
    return g.reindex([s for s in SPLIT_FRACTIONS if s in g.index])


def check_disjoint(split_df):
    """True if no cluster appears in more than one split."""
    return bool((split_df.groupby('cluster')['split'].nunique() == 1).all())
