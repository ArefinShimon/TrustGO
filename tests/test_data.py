import gzip
from trustgo import data as D

REC = '''ID   T1_HUMAN   Reviewed;   12 AA.
AC   P11111; Q99999;
AC   Q88888;
OX   NCBI_TaxID=9606 {ECO:0000313};
DR   GO; GO:0005622; C:intracellular; IDA:UniProtKB.
DR   GO; GO:0016787; F:hydrolase activity; IMP:UniProtKB.
DR   GO; GO:0009987; P:cellular process; IEA:InterPro.
SQ   SEQUENCE   12 AA;  1000 MW;  ABC CRC64;
     MKTAYIAKQR GL
//
ID   T2_MOUSE   Reviewed;   5 AA.
AC   P22222;
OX   NCBI_TaxID=10090;
DR   GO; GO:0009987; P:cellular process; IEA:InterPro.
SQ   SEQUENCE   5 AA;  500 MW;  ABC CRC64;
     MMMMM
//
'''

def test_build_and_read(tmp_path):
    dat = tmp_path / 'sp.dat.gz'
    with gzip.open(dat, 'wt') as f:
        f.write(REC)
    fa, tt = tmp_path / 's.fasta', tmp_path / 't.tsv'
    n_all, n_kept = D.build_swissprot_dataset(dat, fa, tt, D.EXP_CODES | D.HTP_CODES)
    assert (n_all, n_kept) == (2, 1)
    seqs = D.read_fasta(fa)
    assert list(seqs.id) == ['P11111'] and seqs.seq[0] == 'MKTAYIAKQRGL'
    t = D.load_terms(tt)
    assert set(t.term) == {'GO:0005622', 'GO:0016787'} and set(t.aspect) == {'CCO', 'MFO'}
    D.write_fasta(seqs, tmp_path / 'o.fa')
    assert D.read_fasta(tmp_path / 'o.fa').equals(seqs)
