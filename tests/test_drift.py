import numpy as np
import pytest

from driftmon.data import reference, week
from driftmon.monitor import evidently_drift, predict, psi, quality, train


@pytest.fixture(scope="module")
def ref():
    return reference(10_000)


def test_psi_is_zero_for_the_same_sample_and_large_for_a_units_change():
    x = np.random.default_rng(0).normal(65, 18, 5000)
    assert psi(x, x) == pytest.approx(0, abs=1e-9)
    assert psi(x, x * 100) > 1


def test_stable_week_raises_nothing(ref):
    cur = week(2)
    assert not any(d["drifted"] for d in evidently_drift(ref, cur).values())
    assert quality(ref, cur) == []


def test_units_bug_is_caught_three_ways(ref):
    cur = week(7)
    assert evidently_drift(ref, cur)["monthly_charges"]["drifted"]
    assert any("monthly_charges" in q for q in quality(ref, cur))
    m = train(ref)
    assert psi(predict(m, ref), predict(m, cur)) > 0.2


def test_missing_values_are_a_quality_issue_not_drift(ref):
    cur = week(11)
    assert any("support_calls" in q and "null" in q for q in quality(ref, cur))
    assert not evidently_drift(ref, cur)["support_calls"]["drifted"]


def test_concept_drift_is_invisible_in_the_inputs(ref):
    cur = week(10)
    m = train(ref)
    assert not any(d["drifted"] for d in evidently_drift(ref, cur).values())
    assert abs(predict(m, cur).mean() - predict(m, ref).mean()) < 0.02
    assert cur.churned.mean() - ref.churned.mean() > 0.1
