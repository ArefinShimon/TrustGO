"""Baselines: naive term frequency and DIAMOND-based label transfer."""
import subprocess

import numpy as np
import pandas as pd

DIAMOND_COLS = ['qseqid', 'sseqid', 'pident', 'length', 'qlen', 'slen', 'bitscore', 'evalue']


def naive_scores(Y_train, n_query):
    """Every query gets the training frequency of each term."""
    freq = Y_train.mean(axis=0).astype(np.float32)
    return np.tile(freq, (n_query, 1))


def run_diamond(diamond, query_fa, db_fa, out_tsv, threads=2, sensitivity='--more-sensitive',
                evalue=1e-3, max_targets=50):
    """Build a DIAMOND db from ``db_fa`` and search ``query_fa`` against it (tabular output)."""
    db = out_tsv + '.db'
    subprocess.run([diamond, 'makedb', '--in', db_fa, '-d', db, '--quiet'], check=True)
    cmd = [diamond, 'blastp', '-q', query_fa, '-d', db, '-o', out_tsv, '--quiet',
           '--evalue', str(evalue), '--max-target-seqs', str(max_targets), '-p', str(threads),
           '--outfmt', '6'] + DIAMOND_COLS
    if sensitivity:
        cmd.insert(2, sensitivity)
    subprocess.run(cmd, check=True)
    return read_diamond(out_tsv)


def read_diamond(path):
    df = pd.read_csv(path, sep='\t', header=None, names=DIAMOND_COLS)
    df['qseqid'] = df['qseqid'].astype(str)
    df['sseqid'] = df['sseqid'].astype(str)
    df['qcov'] = df['length'] / df['qlen']
    return df


def max_identity(hits, query_ids, min_qcov=0.0):
    """Highest percent identity of each query to any database protein (0 if no hit)."""
    h = hits[hits['qcov'] >= min_qcov]
    best = h.groupby('qseqid')['pident'].max()
    return pd.Series(query_ids, index=query_ids).map(best).fillna(0.0).astype(float).to_numpy()


def diamond_scores(hits, query_ids, train_ids, Y_train, mode='weighted'):
    """Label transfer from DIAMOND hits.

    mode='top': labels of the best-bitscore hit, scored by its identity (pident/100).
    mode='weighted': score(t) = sum of bitscores of hits annotated with t / sum of all hit bitscores
    (DeepGOPlus-style).
    """
    tidx = {p: i for i, p in enumerate(train_ids)}
    qidx = {q: i for i, q in enumerate(query_ids)}
    S = np.zeros((len(query_ids), Y_train.shape[1]), dtype=np.float32)
    h = hits[hits['sseqid'].isin(tidx) & hits['qseqid'].isin(qidx)]
    for q, grp in h.groupby('qseqid'):
        i = qidx[q]
        if mode == 'top':
            r = grp.sort_values(['bitscore', 'pident'], ascending=False).iloc[0]
            S[i] = Y_train[tidx[r['sseqid']]] * (r['pident'] / 100.0)
        else:
            rows = np.array([tidx[s] for s in grp['sseqid']])
            w = grp['bitscore'].to_numpy(dtype=np.float32)
            S[i] = (w[:, None] * Y_train[rows]).sum(axis=0) / w.sum()
    return S
