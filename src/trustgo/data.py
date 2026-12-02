"""Dataset I/O: Swiss-Prot flat-file parsing, FASTA and annotation tables."""
import gzip
import re

import pandas as pd

ASPECT = {'F': 'MFO', 'P': 'BPO', 'C': 'CCO'}
EXP_CODES = {'EXP', 'IDA', 'IPI', 'IMP', 'IGI', 'IEP', 'TAS', 'IC'}
HTP_CODES = {'HTP', 'HDA', 'HMP', 'HGI', 'HEP'}


def parse_sprot(path, keep_codes):
    """Stream a UniProt flat file (.dat or .dat.gz).

    Yields (accession, taxid, sequence, [(go_id, aspect, evidence), ...]) and keeps only
    GO cross-references whose evidence code is in ``keep_codes``.
    """
    opener = gzip.open if str(path).endswith('.gz') else open
    acc = tax = None
    seq, gos, in_seq = [], [], False
    with opener(path, 'rt') as f:
        for line in f:
            tag = line[:2]
            if tag == 'AC' and acc is None:
                acc = line[5:].split(';')[0].strip()
            elif tag == 'OX' and tax is None:
                m = re.search(r'NCBI_TaxID=(\d+)', line)
                tax = m.group(1) if m else None
            elif tag == 'DR' and line[5:8] == 'GO;':
                p = [x.strip() for x in line[5:].rstrip('.\n').split(';')]
                ev = p[3].split(':')[0] if len(p) > 3 else ''
                if ev in keep_codes:
                    gos.append((p[1], ASPECT.get(p[2][:1], '?'), ev))
            elif tag == 'SQ':
                in_seq = True
            elif tag == '//':
                yield acc, tax, ''.join(seq), gos
                acc = tax = None
                seq, gos, in_seq = [], [], False
            elif in_seq:
                seq.append(line.strip().replace(' ', ''))


def build_swissprot_dataset(dat_path, fasta_out, terms_out, keep_codes):
    """Write FASTA + annotation TSV for proteins with >=1 kept GO annotation. Returns (n_all, n_kept)."""
    n_all = n_kept = 0
    with open(fasta_out, 'w') as fa, open(terms_out, 'w') as tt:
        tt.write('EntryID\tterm\taspect\tevidence\n')
        for acc, tax, seq, gos in parse_sprot(dat_path, keep_codes):
            n_all += 1
            if not gos:
                continue
            n_kept += 1
            fa.write(f'>{acc} TaxID={tax}\n')
            for i in range(0, len(seq), 60):
                fa.write(seq[i:i + 60] + '\n')
            for go, asp, ev in sorted(set(gos)):
                tt.write(f'{acc}\t{go}\t{asp}\t{ev}\n')
    return n_all, n_kept


def read_fasta(path):
    """Return a DataFrame with columns id, seq. Handles '>sp|ACC|NAME' and '>ACC ...' headers."""
    ids, seqs, cur, buf = [], [], None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if cur is not None:
                    ids.append(cur)
                    seqs.append(''.join(buf))
                tok = line[1:].split()[0]
                cur = tok.split('|')[1] if tok.count('|') >= 2 else tok
                buf = []
            else:
                buf.append(line)
    if cur is not None:
        ids.append(cur)
        seqs.append(''.join(buf))
    return pd.DataFrame({'id': ids, 'seq': seqs})


def write_fasta(df, path, id_col='id', seq_col='seq'):
    with open(path, 'w') as f:
        for i, s in zip(df[id_col], df[seq_col]):
            f.write(f'>{i}\n')
            for k in range(0, len(s), 60):
                f.write(s[k:k + 60] + '\n')


def load_terms(path):
    """Read an annotation TSV and normalise column names to id, term, aspect[, evidence]."""
    t = pd.read_csv(path, sep='\t')
    cols = {c.lower(): c for c in t.columns}
    id_col = next(cols[c] for c in cols if c in ('entryid', 'entry_id', 'protein', 'id'))
    term_col = next(cols[c] for c in cols if c in ('term', 'go_term', 'goterm', 'go'))
    ren = {id_col: 'id', term_col: 'term'}
    asp = next((cols[c] for c in cols if c in ('aspect', 'ontology', 'namespace')), None)
    if asp:
        ren[asp] = 'aspect'
    return t.rename(columns=ren)
