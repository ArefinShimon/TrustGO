import os
import numpy as np, pandas as pd, pytest
from trustgo import go_dag as G

OBO = os.path.join(os.path.dirname(__file__), 'toy.obo')

@pytest.fixture(scope='module')
def go():
    return G.parse_obo(OBO)

def test_parse(go):
    assert len(go) == 10 and go['GO:0000002']['obsolete']
    assert go['GO:0005622']['parents'] == {'GO:0005575'}
    assert G.obo_version(OBO) == 'releases/2026-01-01'
    assert G.alt_map(go) == {'GO:0000001': 'GO:0016787'}

def test_topo_and_ancestors(go):
    order = G.topo_order(go)
    pos = {t: i for i, t in enumerate(order)}
    for t, d in go.items():
        for p in d['parents']:
            assert pos[p] < pos[t]
    anc = G.ancestors(go, order)
    assert anc['GO:0016787'] == {'GO:0003824', 'GO:0003674'}

def test_cycle_detected():
    g = {'A': {'parents': {'B'}}, 'B': {'parents': {'A'}}}
    with pytest.raises(ValueError):
        G.topo_order(g)

def test_clean_propagate_and_matrices(go):
    anc = G.ancestors(go)
    t = pd.DataFrame({'id': ['p1', 'p1', 'p2', 'p3', 'p3'],
                      'term': ['GO:0000001', 'GO:0000002', 'GO:0016740', 'GO:9999999', 'GO:0005488']})
    prop, st = G.clean_and_propagate(t, go, anc)
    assert st['unknown'] == 1 and st['obsolete'] == 1
    assert prop['p1'] == {'GO:0016787', 'GO:0003824', 'GO:0003674'}
    space = G.label_space(['p1', 'p2', 'p3'], prop, go, 'molecular_function', min_count=1)
    assert space[0] == 'GO:0003824' and 'GO:0003674' not in space   # most frequent first, root excluded
    Y = G.label_matrix(['p1', 'p2'], prop, space)
    assert Y.sum() == 4
    A = G.ancestor_matrix(space, anc)
    j_h, j_c = space.index('GO:0016787'), space.index('GO:0003824')
    assert A[j_h, j_c] == 1 and A[j_c, j_h] == 0
    P = np.zeros((1, len(space)), np.uint8); P[0, j_h] = 1
    assert G.violation_mask(P, A)[0]
    assert not G.violation_mask(G.close_predictions(P, A), A)[0]

def test_max_propagate(go):
    space = ['GO:0003824', 'GO:0016787', 'GO:0016740', 'GO:0005488']
    S = np.array([[0.3, 0.9, 0.5, 0.1]], np.float32)
    M = G.max_propagate(S, space, go)
    assert M[0, 0] == pytest.approx(0.9) and M[0, 1] == pytest.approx(0.9) and M[0, 3] == pytest.approx(0.1)
    anc = G.ancestors(go); A = G.ancestor_matrix(space, anc)
    for thr in np.linspace(0, 1, 21):
        assert not G.violation_mask((M >= thr).astype(np.uint8), A).any()

def test_information_accretion(go):
    prop = {'a': {'GO:0003674', 'GO:0003824', 'GO:0016787'},
            'b': {'GO:0003674', 'GO:0003824'},
            'c': {'GO:0003674', 'GO:0005488'},
            'd': {'GO:0003674', 'GO:0003824', 'GO:0016740'}}
    ia = G.information_accretion(list(prop), prop, ['GO:0003824', 'GO:0016787'], go)
    assert ia[0] == pytest.approx(-np.log2(3 / 4))   # P(catalytic | MF root)
    assert ia[1] == pytest.approx(-np.log2(1 / 3))   # P(hydrolase | catalytic)
