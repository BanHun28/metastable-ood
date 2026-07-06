import numpy as np
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from regime_ood import k_eff, renyi2_entropy, m1, count_k, grad_proxy, separation, cluster_separation


def onehot(n, i=0):
    w = np.zeros(n); w[i] = 1.0; return w


def uniform(n):
    return np.full(n, 1.0 / n)


def test_k_eff_extremes():
    assert abs(k_eff(onehot(10)) - 1.0) < 1e-6
    assert abs(k_eff(uniform(10)) - 10.0) < 1e-6


def test_renyi2_extremes():
    assert renyi2_entropy(onehot(8)) < 1e-6
    assert abs(renyi2_entropy(uniform(8)) - np.log(8)) < 1e-6


def test_m1_and_countk():
    assert abs(m1(onehot(5)) - 1.0) < 1e-9
    assert count_k(onehot(5)) == 1
    assert count_k(uniform(4), mass=0.9) == 4


def test_grad_proxy():
    assert grad_proxy(onehot(6)) < 1e-9              # single -> 0
    assert grad_proxy(np.array([0.5, 0.5])) > 0.2    # metastable-ish -> large


def test_separation_isolated_vs_clustered():
    iso = np.eye(4)                                  # orthogonal -> well separated
    assert separation(iso).min() > 0.9
    clustered = np.array([[1, 0], [0.99, 0.01], [0, 1]], float)
    assert separation(clustered)[0] < separation(iso).min()


def test_cluster_separation_zero_when_attend_all():
    w = np.full(5, 0.2)
    keys = np.random.default_rng(0).standard_normal((5, 8))
    assert cluster_separation(w, keys) == 0.0
