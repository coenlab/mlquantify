
import pytest
import numpy as np
from sklearn.linear_model import LogisticRegression
from mlquantify.meta import EnsembleQ, AggregativeBootstrap, QuaDapt
from mlquantify.counting import CC, PCC, FM
from mlquantify.likelihood import EMQ
from mlquantify.matching import DyS


def _assert_valid_prevalence(prevalence, n_classes):
    prevalence = np.asarray(prevalence, dtype=float)
    assert prevalence.shape == (n_classes,)
    assert np.all(prevalence >= 0)
    assert np.all(prevalence <= 1)
    assert prevalence.sum() == pytest.approx(1.0)

def test_ensembleq_fit_predict(binary_dataset):
    X, y = binary_dataset
    estimator = LogisticRegression()
    # Use simple quantifier for speed
    base_q = CC(estimator=estimator)
    # Smaller size for speed
    meta_q = EnsembleQ(quantifier=base_q, size=5, n_jobs=-1)
    meta_q.fit(X, y)
    preds = meta_q.predict(X)
    _assert_valid_prevalence(preds, n_classes=2)

@pytest.mark.parametrize("protocol", ["artificial", "natural", "uniform"])
def test_ensembleq_protocols(protocol, binary_dataset):
    X, y = binary_dataset
    estimator = LogisticRegression()
    base_q = CC(estimator=estimator)
    meta_q = EnsembleQ(quantifier=base_q, size=2, protocol=protocol)
    meta_q.fit(X, y)
    preds = meta_q.predict(X)
    _assert_valid_prevalence(preds, n_classes=2)

def test_aggregative_bootstrap(binary_dataset):
    X, y = binary_dataset
    estimator = LogisticRegression()
    base_q = CC(estimator=estimator)
    meta_q = AggregativeBootstrap(quantifier=base_q, n_train_bootstraps=2, n_test_bootstraps=2)
    meta_q.fit(X, y)
    preds = meta_q.predict(X)
    _assert_valid_prevalence(preds, n_classes=2)

def test_quadapt_fit_predict(binary_dataset):
    X, y = binary_dataset
    estimator = LogisticRegression()
    # QuaDapt requires soft predictions
    base_q = DyS(estimator=estimator) 
    meta_q = QuaDapt(quantifier=base_q)
    meta_q.fit(X, y)
    preds = meta_q.predict(X)
    _assert_valid_prevalence(preds, n_classes=2)

def test_quadapt_raises_hard_quantifier(binary_dataset):
    X, y = binary_dataset
    estimator = LogisticRegression()
    # CC is hard (crisp) quantifier
    base_q = CC(estimator=estimator)
    meta_q = QuaDapt(quantifier=base_q)
    with pytest.raises(ValueError, match="not a soft"):
        meta_q.fit(X, y)


# ---------------------------------------------------------------------------
# QuaDapt reproducibility
#
# ``MoSS`` took a ``random_state`` and documented it as unused, the two callers
# inside ``QuaDapt`` never passed one, and ``QuaDapt.__init__`` had no such
# parameter -- so the only lever on the draws was the process-global
# ``np.random.seed``, which does not compose with a caller threading its own
# generator. Two ``aggregate`` calls on identical inputs returned different
# prevalences, and that variation is what hides wiring bugs in the wrapper.
# ---------------------------------------------------------------------------

def _positive(prevalence):
    if isinstance(prevalence, dict):
        return prevalence[sorted(prevalence)[1]]
    return np.asarray(prevalence, dtype=float)[1]


def test_moss_repeats_for_an_int_seed():
    a_scores, a_labels = QuaDapt.MoSS(n=200, alpha=0.3, merging_factor=0.5, random_state=11)
    b_scores, b_labels = QuaDapt.MoSS(n=200, alpha=0.3, merging_factor=0.5, random_state=11)
    np.testing.assert_array_equal(a_scores, b_scores)
    np.testing.assert_array_equal(a_labels, b_labels)


def test_moss_differs_across_seeds_and_without_one():
    a, _ = QuaDapt.MoSS(n=200, alpha=0.3, merging_factor=0.5, random_state=1)
    b, _ = QuaDapt.MoSS(n=200, alpha=0.3, merging_factor=0.5, random_state=2)
    assert not np.array_equal(a, b)

    c, _ = QuaDapt.MoSS(n=200, alpha=0.3, merging_factor=0.5)
    d, _ = QuaDapt.MoSS(n=200, alpha=0.3, merging_factor=0.5)
    assert not np.array_equal(c, d)


def test_moss_reads_successive_values_from_a_passed_generator():
    """A generator must advance between calls, not restart.

    This is what lets one estimate's several draws differ from one another
    while the estimate as a whole repeats.
    """
    rng = np.random.default_rng(3)
    a, _ = QuaDapt.MoSS(n=200, alpha=0.5, merging_factor=0.5, random_state=rng)
    b, _ = QuaDapt.MoSS(n=200, alpha=0.5, merging_factor=0.5, random_state=rng)
    assert not np.array_equal(a, b)

    rng2 = np.random.default_rng(3)
    a2, _ = QuaDapt.MoSS(n=200, alpha=0.5, merging_factor=0.5, random_state=rng2)
    b2, _ = QuaDapt.MoSS(n=200, alpha=0.5, merging_factor=0.5, random_state=rng2)
    np.testing.assert_array_equal(a, a2)
    np.testing.assert_array_equal(b, b2)


def test_quadapt_random_state_is_a_constructor_parameter():
    q = QuaDapt(quantifier=DyS(estimator=LogisticRegression()), random_state=7)
    assert q.random_state == 7
    assert q.get_params()["random_state"] == 7
    assert "random_state" in QuaDapt._parameter_constraints


# A fresh seed object per call, so that passing a generator is exercised
# without two calls sharing one advanced stream.
_SEEDS = {
    "int": lambda: 7,
    "zero": lambda: 0,
    "generator": lambda: np.random.default_rng(5),
    "random_state": lambda: np.random.RandomState(5),
}


@pytest.mark.parametrize("seed_kind", list(_SEEDS))
def test_quadapt_aggregate_repeats_when_seeded(binary_dataset, seed_kind):
    X, y = binary_dataset
    proba = LogisticRegression(max_iter=300).fit(X, y).predict_proba(X)
    make_seed = _SEEDS[seed_kind]

    def estimate():
        q = QuaDapt(quantifier=DyS(estimator=LogisticRegression()),
                    random_state=make_seed())
        q.fit(X, y)
        return _positive(q.aggregate(proba, y))

    assert estimate() == pytest.approx(estimate())


def test_quadapt_same_instance_repeats_across_aggregate_calls(binary_dataset):
    """``aggregate`` resolves the seed itself, so the second call matches."""
    X, y = binary_dataset
    proba = LogisticRegression(max_iter=300).fit(X, y).predict_proba(X)
    q = QuaDapt(quantifier=DyS(estimator=LogisticRegression()), random_state=7)
    q.fit(X, y)
    assert _positive(q.aggregate(proba, y)) == pytest.approx(_positive(q.aggregate(proba, y)))


def test_quadapt_differs_across_seeds(binary_dataset):
    X, y = binary_dataset
    proba = LogisticRegression(max_iter=300).fit(X, y).predict_proba(X)

    distancias = []
    for seed in (1, 2, 3, 4):
        q = QuaDapt(quantifier=DyS(estimator=LogisticRegression()), random_state=seed)
        q.fit(X, y)
        q.aggregate(proba, y)
        distancias.append(q.get_best_distance(proba))

    # Different seeds must not all land on the same synthetic reference.
    assert len(set(np.round(distancias, 12))) > 1


def test_quadapt_unseeded_still_varies(binary_dataset):
    """``random_state=None`` must keep drawing afresh.

    Measured on ``best_mixture``'s distance rather than on the prevalence: the
    estimate itself is clipped to ``[0, 1]`` per one-vs-rest sub-problem and can
    saturate, which would mask the variation.
    """
    X, y = binary_dataset
    proba = LogisticRegression(max_iter=300).fit(X, y).predict_proba(X)
    q = QuaDapt(quantifier=DyS(estimator=LogisticRegression()))
    q.fit(X, y)
    q.aggregate(proba, y)
    distancias = [q.best_mixture(proba)[1] for _ in range(5)]
    assert len(set(np.round(distancias, 12))) > 1


def test_quadapt_best_mixture_repeats_for_a_given_seed(binary_dataset):
    X, y = binary_dataset
    proba = LogisticRegression(max_iter=300).fit(X, y).predict_proba(X)
    q = QuaDapt(quantifier=DyS(estimator=LogisticRegression()), random_state=13)
    q.fit(X, y)
    q.aggregate(proba, y)
    a = q.best_mixture(proba, random_state=13)
    b = q.best_mixture(proba, random_state=13)
    assert a == pytest.approx(b)
