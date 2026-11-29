"""Regression tests for user-facing component-name identity."""

import numpy as np
import pytest

from srae import SRAERegressor


def _data():
    rng = np.random.default_rng(123)
    X = rng.normal(size=(40, 2))
    y = 0.2 * X[:, 0] + 4.0 * X[:, 1] + rng.normal(scale=0.05, size=len(X))
    return X, y


@pytest.mark.parametrize("names", [["dup", "dup"], [1, "1"]])
def test_duplicate_component_names_are_rejected_before_fit(names):
    X, y = _data()
    with pytest.raises(ValueError, match="unique after conversion to strings"):
        SRAERegressor(
            feature_names=names, feature_types="linear", interactions=False
        ).fit(X, y)


def test_duplicate_dataframe_columns_are_rejected_before_fit():
    pd = pytest.importorskip("pandas")
    X, y = _data()
    frame = pd.DataFrame(X, columns=["dup", "dup"])
    with pytest.raises(ValueError, match="duplicate label"):
        SRAERegressor(feature_types="linear", interactions=False).fit(frame, y)


def test_feature_names_cannot_collide_with_generated_interaction_names():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(30, 3))
    y = rng.normal(size=30)
    # The pair ("a", "b") and the main feature "a*b" would both be
    # reported under exactly the same component label.
    with pytest.raises(ValueError, match="colliding with a feature"):
        SRAERegressor(feature_names=["a", "b", "a*b"]).fit(X, y)
