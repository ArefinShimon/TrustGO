"""Smith-Waterman local alignment with affine gaps (Gotoh, 1982) and BLOSUM62.

Gap cost for a gap of length k is ``gap_open + gap_extend * k`` (BLAST convention; defaults 11/1).
Percent identity is computed like BLAST/DIAMOND: identical positions / alignment length (gaps included).
"""

_AA = 'ARNDCQEGHILKMFPSTWYVBZX*'
_ROWS = """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0 -2 -1  0 -4
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3 -1  0 -1 -4
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3  3  0 -1 -4
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3  4  1 -1 -4
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1 -3 -3 -2 -4
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2  0  3 -1 -4
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2  1  4 -1 -4
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3 -1 -2 -1 -4
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3  0  0 -1 -4
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3 -3 -3 -1 -4
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1 -4 -3 -1 -4
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2  0  1 -1 -4
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1 -3 -1 -1 -4
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1 -3 -3 -1 -4
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2 -2 -1 -2 -4
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2  0  0  0 -4
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0 -1 -1  0 -4
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3 -4 -3 -2 -4
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1 -3 -2 -1 -4
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4 -3 -2 -1 -4
-2 -1  3  4 -3  0  1 -1  0 -3 -4  0 -3 -3 -2  0 -1 -4 -3 -3  4  1 -1 -4
-1  0  0  1 -3  3  4 -2  0 -3 -3  1 -1 -3 -1  0 -1 -3 -2 -2  1  4 -1 -4
 0 -1 -1 -1 -2 -1 -1 -1 -1 -1 -1 -1 -1 -1 -2  0  0 -2 -1 -1 -1 -1 -1 -4
-4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4  1
"""
BLOSUM62 = {}
for _a, _row in zip(_AA, _ROWS.strip().splitlines()):
    for _b, _v in zip(_AA, _row.split()):
        BLOSUM62[(_a, _b)] = int(_v)

_MAP = {'U': 'C', 'O': 'K', 'J': 'X'}


def _norm(seq):
    seq = seq.upper()
    return ''.join(c if c in _AA else _MAP.get(c, 'X') for c in seq)


def smith_waterman(a, b, matrix=BLOSUM62, gap_open=11, gap_extend=1):
    """Return dict(score, identity, matches, length, a_start, a_end, b_start, b_end).

    Coordinates are 0-based, end-exclusive. ``identity`` is in [0, 1].
    H: best score ending with a[i-1]~b[j-1] aligned; E: ending with a gap in ``a`` (consumes b);
    F: ending with a gap in ``b`` (consumes a).
    """
    a, b = _norm(a), _norm(b)
    n, m = len(a), len(b)
    NEG = -10 ** 9
    go, ge = gap_open + gap_extend, gap_extend
    H = [[0] * (m + 1) for _ in range(n + 1)]
    E = [[NEG] * (m + 1) for _ in range(n + 1)]
    F = [[NEG] * (m + 1) for _ in range(n + 1)]
    best, bi, bj = 0, 0, 0
    for i in range(1, n + 1):
        ai = a[i - 1]
        Hi, Hp, Ei, Fi, Fp = H[i], H[i - 1], E[i], F[i], F[i - 1]
        for j in range(1, m + 1):
            e = max(Hi[j - 1] - go, Ei[j - 1] - ge)
            f = max(Hp[j] - go, Fp[j] - ge)
            h = max(0, Hp[j - 1] + matrix[(ai, b[j - 1])], e, f)
            Ei[j], Fi[j], Hi[j] = e, f, h
            if h > best:
                best, bi, bj = h, i, j
    # traceback
    i, j, state = bi, bj, 'H'
    matches = length = 0
    while i > 0 and j > 0:
        if state == 'H':
            h = H[i][j]
            if h == 0:
                break
            if h == H[i - 1][j - 1] + matrix[(a[i - 1], b[j - 1])]:
                matches += a[i - 1] == b[j - 1]
                length += 1
                i, j = i - 1, j - 1
            elif h == E[i][j]:
                state = 'E'
            else:
                state = 'F'
        elif state == 'E':
            length += 1
            if E[i][j] == H[i][j - 1] - go:
                state = 'H'
            j -= 1
        else:
            length += 1
            if F[i][j] == H[i - 1][j] - go:
                state = 'H'
            i -= 1
    return {'score': best, 'identity': matches / length if length else 0.0, 'matches': matches,
            'length': length, 'a_start': i, 'a_end': bi, 'b_start': j, 'b_end': bj}
