import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import simulate


def small_params():
    p = simulate.load_params()
    p["workers"] = 3000
    return p


def test_adoption_curve_shape():
    curve = simulate.adoption_curve(240, 6, 4)
    assert abs(curve[72] - 0.5) < 0.01
    assert abs(curve[48] - 0.1) < 0.01
    assert abs(curve[96] - 0.9) < 0.01
    slow = simulate.adoption_curve(360, 15, 20)
    assert abs(slow[0] - simulate.adoption_curve(360, 3, 4)[0]) < 0.001
    assert (np.diff(curve) > 0).all()


def test_no_policy_costs_nothing():
    results = simulate.run_all(small_params())
    none = results[results["policy"] == "no new policy"]
    assert (none["cost_per_displaced_worker"] == 0).all()


def test_support_reduces_net_loss():
    results = simulate.run_all(small_params())
    for speed, group in results.groupby("speed"):
        group = group.set_index("policy")
        assert group.loc["wage insurance", "net_loss_after_support"] < group.loc["no new policy", "net_loss_after_support"]
        assert group.loc["direct transfer", "cost_per_displaced_worker"] > 0


def test_fast_wave_has_higher_peak():
    results = simulate.run_all(small_params())
    none = results[results["policy"] == "no new policy"].set_index("speed")
    assert none.loc["fast (4 years)", "peak_share_out_of_work"] > none.loc["slow (20 years)", "peak_share_out_of_work"]
