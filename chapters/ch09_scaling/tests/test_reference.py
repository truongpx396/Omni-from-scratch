"""Reference checks: the power-law fit, the compute-optimal split and the planner."""

import numpy as np
import pytest

from omni.core.errors import ConfigError
from omni.scaling.laws import chinchilla_optimal, compute_for_loss, fit_power_law, predict
from omni.scaling.planner import plan, shape_for_params


@pytest.mark.parametrize("true", [{"E": 1.8, "A": 40.0, "alpha": 0.08},
                                  {"E": 2.5, "A": 300.0, "alpha": 0.15},
                                  {"E": 0.0, "A": 25.0, "alpha": 0.06}])
def test_fit_recovers_known_parameters_within_two_percent(true):
    compute = np.logspace(9, 13, 7)
    rng = np.random.default_rng(0)
    loss = predict(true, compute) * (1 + rng.normal(0, 1e-4, compute.size))  # tiny noise
    fit = fit_power_law(compute, loss)
    for key in ("A", "alpha"):
        assert fit[key] == pytest.approx(true[key], rel=0.02)
    assert fit["E"] == pytest.approx(true["E"], abs=0.02 * max(true["E"], 1.0))


def test_compute_for_loss_inverts_predict():
    fit = {"E": 2.0, "A": 100.0, "alpha": 0.2}
    assert compute_for_loss(fit, float(predict(fit, 3e11))) == pytest.approx(3e11, rel=1e-9)


def test_chinchilla_split_uses_six_n_d_and_twenty_tokens_per_parameter():
    params, tokens = chinchilla_optimal(6e20)
    assert tokens == pytest.approx(20 * params)
    assert 6 * params * tokens == pytest.approx(6e20)
    assert params == pytest.approx(2.236e9, rel=1e-3)


def test_planner_for_three_hours_on_the_reference_gpu():
    p = plan("rtx4090-24gb", hours=3)
    assert p["compute"] == pytest.approx(165e12 * 0.35 * 3 * 3600)
    assert p["params"] == pytest.approx(71.9e6, rel=1e-2)
    assert p["cost_usd"] == pytest.approx(1.20)
    layers, d_model = p["n_layers"], p["d_model"]
    assert 0.7 < 12 * layers * d_model**2 / p["params"] < 1.3  # the shape matches the size


def test_planner_budget_in_dollars_and_errors():
    assert plan("h100-80gb", usd=20)["hours"] == pytest.approx(8.0)
    with pytest.raises(ConfigError):
        plan("h100-80gb")  # no budget
    with pytest.raises(ConfigError):
        plan("laptop-cpu", usd=5)  # free hardware has no price


def test_shape_rule_of_thumb_gives_gpt2_small_for_85m():
    assert shape_for_params(85e6) == (12, 768)
