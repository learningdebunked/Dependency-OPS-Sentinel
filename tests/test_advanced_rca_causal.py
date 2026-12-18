"""Effect estimates of AdvancedRCACausal against synthetic data with a known effect."""

import networkx as nx
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")
pytest.importorskip("seaborn")

from dos_sentinel.core.rca.advanced_rca import (  # noqa: E402
    AdvancedRCA,
    AdvancedRCACausal,
    _backdoor_covariates,
)

TRUE_EFFECT = 2.0


def _confounded(seed=0, n=3000):
    """z confounds t -> y; t is binary, so its true effect on y is TRUE_EFFECT."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = (rng.random(n) < 1 / (1 + np.exp(-(1.2 * z - 0.5)))).astype(float)
    y = TRUE_EFFECT * t + 3.0 * z + rng.normal(size=n)
    return pd.DataFrame({"z": z, "t": t, "y": y})


GRAPH = nx.DiGraph([("z", "t"), ("z", "y"), ("t", "y")])


@pytest.fixture
def rca():
    return AdvancedRCACausal()


def test_backdoor_covariates_are_the_treatments_parents():
    assert _backdoor_covariates(GRAPH, "t", "y", ["z", "t", "y"]) == ["z"]
    assert _backdoor_covariates(GRAPH, "z", "y", ["z", "t", "y"]) == []
    # an undirected CPDAG edge (both directions) between treatment and outcome is skipped
    cpdag = nx.DiGraph([("a", "b"), ("b", "a"), ("c", "a")])
    assert _backdoor_covariates(cpdag, "a", "b", ["a", "b", "c"]) == ["c"]
    # parents without data are skipped
    assert _backdoor_covariates(GRAPH, "t", "y", ["t", "y"]) == []


@pytest.mark.parametrize("method", ["propensity_score", "matching", "regression"])
def test_recovers_a_known_effect_through_a_confounder(rca, method):
    df = _confounded()
    naive = df.y[df.t == 1].mean() - df.y[df.t == 0].mean()
    assert naive > TRUE_EFFECT + 2  # z biases the unadjusted difference

    effects = rca.estimate_intervention_effects(df, GRAPH, method=method, n_bootstrap=1)

    assert effects[("t", "y")]["effect"] == pytest.approx(TRUE_EFFECT, abs=0.35)
    assert effects[("t", "y")]["covariates"] == ["z"]
    assert effects[("t", "y")]["method"] == method


def test_direct_calls_never_adjust_for_the_treatment(rca):
    df = _confounded()
    # with the default covariates (every other column) there's no way to predict the
    # treatment from itself; z is the only one left
    ps = rca._estimate_with_propensity_score(df, "t", "y")
    matching = rca._estimate_with_matching(df, "t", "y")
    assert ps["effect"] == pytest.approx(TRUE_EFFECT, abs=0.35)
    assert matching["effect"] == pytest.approx(TRUE_EFFECT, abs=0.35)


def test_bootstrap_intervals_are_reproducible_and_cover_the_effect(rca):
    df = _confounded(n=1000)
    runs = [
        rca.estimate_intervention_effects(
            df, GRAPH, method="regression", n_bootstrap=30, random_state=3
        )[("t", "y")]
        for _ in range(2)
    ]
    assert runs[0]["ci_lower"] == runs[1]["ci_lower"]
    assert runs[0]["ci_upper"] == runs[1]["ci_upper"]
    assert runs[0]["ci_lower"] < TRUE_EFFECT < runs[0]["ci_upper"]


def test_counterfactual_with_backdoor_covariates(rca):
    df = _confounded()
    everyone_treated = rca.estimate_counterfactual(df, "t", "y", 1.0, covariates=["z"])
    nobody_treated = rca.estimate_counterfactual(df, "t", "y", 0.0, covariates=["z"])
    difference = everyone_treated["expected_outcome"] - nobody_treated["expected_outcome"]
    assert difference == pytest.approx(TRUE_EFFECT, abs=0.2)


def test_heterogeneous_effects_for_categorical_and_numeric_modifiers(rca):
    rng = np.random.default_rng(1)
    n = 3000
    region = np.where(rng.random(n) < 0.5, "east", "west")
    load = rng.normal(size=n)
    t = rng.integers(0, 2, n).astype(float)
    west = region == "west"
    y = 1.0 * t + 1.5 * t * west + 0.8 * t * load + rng.normal(size=n)
    df = pd.DataFrame({"region": region, "load": load, "t": t, "y": y})

    result = rca.estimate_heterogeneous_effects(df, "t", "y", ["region", "load"])

    het = result["heterogeneous_effects"]
    assert set(het) == {"region_west", "load"}
    assert het["region_west"]["effect"] == pytest.approx(1.5, abs=0.2)
    assert het["load"]["effect"] == pytest.approx(0.8, abs=0.1)
    assert result["overall_effect"] == pytest.approx(1.0, abs=0.2)


def test_base_class_effects_adjust_for_the_treatments_parents():
    df = _confounded()
    effects = AdvancedRCA()._estimate_intervention_effects(df, GRAPH)
    # the base class regresses on the continuous treatment, which here is 0/1
    assert effects[("t", "y")]["effect"] == pytest.approx(TRUE_EFFECT, abs=0.35)
