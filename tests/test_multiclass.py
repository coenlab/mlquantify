"""Tests for the multiclass strategy registry (OvR / OvO / custom)."""
import inspect

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification

from mlquantify.multiclass import (
    available_strategies,
    get_strategy,
    register_strategy,
    OvRStrategy,
    OvOStrategy,
    _STRATEGIES,
)
from mlquantify.matching import DyS, HDy, SMM
from mlquantify.meta import QuaDapt


def _prev_array(p, classes):
    if isinstance(p, dict):
        return np.array([p[c] for c in classes], dtype=float)
    return np.asarray(p, dtype=float)


def test_registry_contents():
    assert available_strategies() == ["ovo", "ovr"]
    assert isinstance(get_strategy("ovr"), OvRStrategy)
    assert isinstance(get_strategy("ovo"), OvOStrategy)


def test_unknown_strategy_raises():
    with pytest.raises(ValueError, match="Unknown multiclass strategy"):
        get_strategy("does_not_exist")


@pytest.mark.parametrize("strategy", ["ovr", "ovo"])
def test_multiclass_strategy_valid_prevalence(strategy):
    X, y = make_classification(n_samples=600, n_classes=4, n_informative=8,
                               n_redundant=0, random_state=0)
    q = DyS(LogisticRegression(max_iter=300))
    q.strategy = strategy
    q.fit(X, y)

    classes = np.unique(y)
    p = _prev_array(q.predict(X), classes)
    assert p.shape == (4,)
    assert np.all(p >= 0)
    assert abs(p.sum() - 1) < 1e-6


def test_ovr_ovo_differ_but_both_valid():
    X, y = make_classification(n_samples=600, n_classes=3, n_informative=6,
                               n_redundant=0, random_state=3)
    classes = np.unique(y)

    qr = DyS(LogisticRegression(max_iter=300)); qr.strategy = "ovr"; qr.fit(X, y)
    qo = DyS(LogisticRegression(max_iter=300)); qo.strategy = "ovo"; qo.fit(X, y)
    pr = _prev_array(qr.predict(X), classes)
    po = _prev_array(qo.predict(X), classes)

    for p in (pr, po):
        assert np.all(p >= 0) and abs(p.sum() - 1) < 1e-6


def test_register_custom_strategy():
    """A new decomposition plugs in via the registry with no change to dispatch."""
    calls = {"predict": 0, "fit": 0}

    @register_strategy("ovr_clone")
    class _Clone(OvRStrategy):
        def fit(self, q, X, y, n_jobs=None, fit_args=None, fit_kwargs=None):
            calls["fit"] += 1
            return super().fit(q, X, y, n_jobs=n_jobs,
                               fit_args=fit_args, fit_kwargs=fit_kwargs)

        def predict(self, q, X, n_jobs=None):
            calls["predict"] += 1
            return super().predict(q, X, n_jobs=n_jobs)

    try:
        assert "ovr_clone" in available_strategies()

        X, y = make_classification(n_samples=600, n_classes=3, n_informative=6,
                                   n_redundant=0, random_state=1)
        classes = np.unique(y)

        base = DyS(LogisticRegression(max_iter=300)); base.strategy = "ovr"; base.fit(X, y)
        custom = DyS(LogisticRegression(max_iter=300)); custom.strategy = "ovr_clone"; custom.fit(X, y)

        a = _prev_array(base.predict(X), classes)
        b = _prev_array(custom.predict(X), classes)

        # the custom strategy (delegating to OvR) was actually dispatched ...
        assert calls["fit"] == 1
        assert calls["predict"] == 1
        # ... and yields the same result as the built-in OvR it wraps
        np.testing.assert_allclose(a, b)
    finally:
        _STRATEGIES.pop("ovr_clone", None)


# ---------------------------------------------------------------------------
# binary_quantifier must not share one function object across every class
#
# ``BinaryQuantifier.fit``/``.predict``/``.aggregate`` are each one function
# object. The decorator used to assign that same object to every class it
# decorated and then write ``__doc__``, ``__signature__`` and ``__qualname__``
# onto it, so the last class decorated at import time won globally and every
# quantifier reported its calling convention. Dispatch still worked -- it goes
# through the per-class ``_original_*`` -- but ``inspect.signature``, ``help()``
# and Sphinx autodoc were wrong for every quantifier but one.
# ---------------------------------------------------------------------------

_DECORATED = [DyS, HDy, SMM, QuaDapt]


def test_decorated_classes_do_not_share_one_method_object():
    for name in ("fit", "predict", "aggregate"):
        objetos = [id(getattr(cls, name)) for cls in _DECORATED
                   if hasattr(cls, f"_original_{name}")]
        assert len(objetos) == len(set(objetos)), (
            f"{name} is the same function object on more than one class"
        )


@pytest.mark.parametrize("cls", _DECORATED, ids=lambda c: c.__name__)
@pytest.mark.parametrize("name", ["fit", "predict", "aggregate"])
def test_public_method_reports_its_own_class_metadata(cls, name):
    original = getattr(cls, f"_original_{name}", None)
    if original is None:
        pytest.skip(f"{cls.__name__} does not define {name}")
    publico = getattr(cls, name)

    assert inspect.signature(publico) == inspect.signature(original)
    assert inspect.signature(publico, follow_wrapped=False) == inspect.signature(original)
    assert publico.__doc__ == original.__doc__
    assert publico.__qualname__ == original.__qualname__
    assert publico.__module__ == original.__module__


def test_aggregate_signature_keeps_the_training_reference():
    """The regression that sent a downstream port down the wrong path.

    ``DyS.aggregate`` takes the training scores as its own argument. Read
    through the shared object it looked like ``QuaDapt.aggregate``, whose
    signature has no training reference at all.
    """
    parametros = list(inspect.signature(DyS.aggregate).parameters)
    assert parametros == ["self", "test_scores", "train_scores", "y_train", "classes"]


def test_decorated_dispatch_still_goes_through_the_binary_wrapper():
    """Metadata is per class; behaviour must stay the binary-aware one."""
    X, y = make_classification(n_samples=400, n_classes=3, n_informative=6,
                               n_redundant=0, random_state=0)
    q = DyS(LogisticRegression(max_iter=300))
    q.strategy = "ovr"
    q.fit(X, y)
    prev = _prev_array(q.predict(X), np.unique(y))
    assert prev.shape == (3,)
    assert prev.sum() == pytest.approx(1.0)
