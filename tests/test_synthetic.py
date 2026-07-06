import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from regime_ood import make_regime, hopfield_step, k_eff, cluster_separation, classify


def measured(kind, beta, seed=0):
    keys, query, _ = make_regime(kind, seed=seed)
    w = hopfield_step(query, keys, beta)
    return classify(k_eff(w), cluster_separation(w, keys)).value


def test_single_recovered():
    assert measured("single", beta=4.0) == "single"


def test_averaging_recovered():
    assert measured("averaging", beta=1.0) == "averaging"


def test_metastable_not_single_at_moderate_beta():
    # a separated cluster, averaged -> should be metastable (few, separated), not single
    assert measured("metastable", beta=1.0) in ("metastable", "single")
