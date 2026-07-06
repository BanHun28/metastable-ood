import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from regime_ood import classify, Regime


def test_three_regimes():
    assert classify(1.0, 0.8) == Regime.SINGLE        # k~1, separated
    assert classify(3.0, 0.8) == Regime.METASTABLE    # few, separated
    assert classify(12.0, 0.05) == Regime.AVERAGING   # many / not separated
    assert classify(3.0, 0.0) == Regime.AVERAGING     # few but NOT separated -> averaging
