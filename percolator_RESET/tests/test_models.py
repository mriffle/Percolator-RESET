#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 22 2026

Testing the model abstraction that lets percolator RESET train either a linear SVM or an
xgboost ensemble. The xgboost tests are skipped when the optional dependency is absent.

"""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from percolator_RESET import models
from percolator_RESET import percolator_functions as pf

FEATURES = ['XCorr', 'deltCn', 'PepLen', 'dM']


def _synthetic(n=400, seed=0):
    '''A separable target/decoy-like problem with the -1/+1 label convention.'''
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(rng.randn(n, len(FEATURES)), columns=FEATURES)
    y = pd.Series(np.where(X['XCorr'] + 0.3 * rng.randn(n) > 0, 1, -1))
    return X, y


def test_build_class_weights():
    weights = models.build_class_weights([0.1, 1, 10])
    assert len(weights) == 6
    assert all(w[-1] >= w[1] for w in weights)


def test_unwrap_estimator_passthrough():
    class Fake:
        pass

    bare = Fake()
    assert models.unwrap_estimator(bare) is bare

    wrapper = Fake()
    wrapper.best_estimator_ = bare
    assert models.unwrap_estimator(wrapper) is bare


def test_build_search_rejects_unknown_model():
    with pytest.raises(SystemExit):
        models.build_search('random_forest', None, 3)


def test_describe_model_svm():
    X, y = _synthetic()
    grid = pf.train_cv(y, X, folds=3, alpha=0.05, model_type=models.SVM)
    header, summary = models.describe_model(grid, pd.Index(FEATURES))
    assert 'SVM' in header
    assert summary.index.tolist() == FEATURES + ['intercept']


def test_xgb_adapter_clone_and_params():
    pytest.importorskip('xgboost')
    XGBMarginClassifier = models.get_xgb_class()

    #the class must be cached, otherwise every call would produce an incompatible type
    assert models.get_xgb_class() is XGBMarginClassifier

    model = XGBMarginClassifier(max_depth=4, n_estimators=7)
    copied = clone(model)
    assert type(copied) is XGBMarginClassifier
    assert copied.get_params()['max_depth'] == 4
    assert copied.get_params()['n_estimators'] == 7

    copied.set_params(max_depth=6)
    assert copied.get_params()['max_depth'] == 6


def test_xgb_adapter_label_mapping_and_margin():
    pytest.importorskip('xgboost')
    XGBMarginClassifier = models.get_xgb_class()
    X, y = _synthetic()

    #xgboost rejects -1/+1 labels natively; the adapter must map them
    model = XGBMarginClassifier(n_estimators=20, verbosity=0).fit(X, y)

    margin = model.decision_function(X)
    proba = model.predict_proba(X)[:, 1]
    assert margin.shape == (len(X),)
    #the margin is monotone in the probability, so the induced ranking is identical
    assert np.array_equal(np.argsort(margin), np.argsort(proba))
    #and it separates the classes in the right direction
    assert margin[y == 1].mean() > margin[y == -1].mean()


def test_xgb_adapter_reorders_columns():
    pytest.importorskip('xgboost')
    XGBMarginClassifier = models.get_xgb_class()
    X, y = _synthetic()
    model = XGBMarginClassifier(n_estimators=20, verbosity=0).fit(X, y)

    shuffled = X[FEATURES[::-1]]
    assert np.array_equal(model.decision_function(X),
                          model.decision_function(shuffled))


def test_train_cv_xgboost_synthetic():
    pytest.importorskip('xgboost')
    X, y = _synthetic()
    grid = pf.train_cv(y, X, folds=3, alpha=0.05, model_type=models.XGBOOST,
                       search_iter=3, seed=0)

    assert max(grid.cv_results_['mean_test_score']) > 0
    scores = grid.decision_function(X)
    assert scores.shape == (len(X),)
    assert scores[y == 1].mean() > scores[y == -1].mean()


def test_train_cv_xgboost_is_seeded():
    pytest.importorskip('xgboost')
    X, y = _synthetic()
    first = pf.train_cv(y, X, folds=3, alpha=0.05, model_type=models.XGBOOST,
                        search_iter=3, seed=7).decision_function(X)
    second = pf.train_cv(y, X, folds=3, alpha=0.05, model_type=models.XGBOOST,
                         search_iter=3, seed=7).decision_function(X)
    assert np.array_equal(first, second)


def test_describe_model_xgboost():
    pytest.importorskip('xgboost')
    X, y = _synthetic()
    grid = pf.train_cv(y, X, folds=3, alpha=0.05, model_type=models.XGBOOST,
                       search_iter=2, seed=0)
    header, summary = models.describe_model(grid, pd.Index(FEATURES), models.XGBOOST)
    assert 'XGBoost' in header
    assert sorted(summary.index.tolist()) == sorted(FEATURES)
    #importances are reported strongest first
    assert summary.is_monotonic_decreasing


def test_fit_round_freezes_xgboost_hyperparameters():
    pytest.importorskip('xgboost')
    X, y = _synthetic()

    tuned, power, std = pf._fit_round(None, X, y, 3, 0.05, 0.5, 1,
                                      models.XGBOOST, 3, 0, -1)
    assert power is not None and std is not None

    frozen, frozen_power, frozen_std = pf._fit_round(tuned, X, y, 3, 0.05, 0.5, 1,
                                                     models.XGBOOST, 3, 0, -1)
    #a frozen round reports no cross-validation statistics and re-uses the winning params
    assert frozen_power is None and frozen_std is None
    assert not hasattr(frozen, 'cv_results_')
    assert frozen.get_params()['max_depth'] == tuned.best_estimator_.get_params()['max_depth']


def test_fit_round_retunes_svm_every_iteration():
    X, y = _synthetic()
    tuned, power, _ = pf._fit_round(None, X, y, 3, 0.05, 0.5, 1,
                                    models.SVM, 20, 0, -1)
    again, again_power, _ = pf._fit_round(tuned, X, y, 3, 0.05, 0.5, 1,
                                          models.SVM, 20, 0, -1)
    #the SVM always re-searches, so cross-validation statistics are always reported
    assert power is not None and again_power is not None
    assert hasattr(again, 'cv_results_')


# ---- rbfsvm ----------------------------------------------------------------------------


def test_train_cv_rbfsvm_synthetic():
    X, y = _synthetic()
    grid = pf.train_cv(y, X, folds=3, alpha=0.05, model_type=models.RBFSVM,
                       search_iter=4, seed=0)
    assert max(grid.cv_results_['mean_test_score']) > 0
    scores = grid.decision_function(X)
    #a Pipeline exposes a single continuous decision_function (tie-free, unlike a forest)
    assert scores.shape == (len(X),)
    assert scores[y == 1].mean() > scores[y == -1].mean()

    header, summary = models.describe_model(grid, pd.Index(FEATURES), models.RBFSVM)
    assert 'Nystroem' in header
    assert 'gamma' in summary.index


def test_fit_round_freezes_rbfsvm():
    X, y = _synthetic()
    tuned, power, _ = pf._fit_round(None, X, y, 3, 0.05, 0.5, 1, models.RBFSVM, 4, 0, -1)
    assert power is not None
    frozen, frozen_power, _ = pf._fit_round(tuned, X, y, 3, 0.05, 0.5, 1, models.RBFSVM, 4, 0, -1)
    assert frozen_power is None
    assert not hasattr(frozen, 'cv_results_')


# ---- extratrees ------------------------------------------------------------------------


def test_extratrees_adapter_labels_and_margin():
    X, y = _synthetic()
    #ExtraTrees accepts -1/+1 natively; only decision_function needs supplying
    model = models.ExtraTreesMargin(n_estimators=25, min_samples_leaf=5, random_state=0).fit(X, y)
    margin = model.decision_function(X)
    #decision_function is P(+1), so it separates the classes and lies in [0, 1]
    assert margin.shape == (len(X),)
    assert margin.min() >= 0.0 and margin.max() <= 1.0
    assert margin[y == 1].mean() > margin[y == -1].mean()
    #column order must not matter, and clone must preserve the subclass type
    assert np.array_equal(model.decision_function(X), model.decision_function(X[FEATURES[::-1]]))
    assert type(clone(model)) is models.ExtraTreesMargin


def test_train_cv_extratrees_synthetic():
    X, y = _synthetic()
    grid = pf.train_cv(y, X, folds=3, alpha=0.05, model_type=models.EXTRATREES,
                       search_iter=3, seed=0)
    assert max(grid.cv_results_['mean_test_score']) > 0
    header, summary = models.describe_model(grid, pd.Index(FEATURES), models.EXTRATREES)
    assert 'extra-trees' in header
    assert sorted(summary.index.tolist()) == sorted(FEATURES)


def test_fit_round_freezes_extratrees():
    X, y = _synthetic()
    tuned, power, _ = pf._fit_round(None, X, y, 3, 0.05, 0.5, 1, models.EXTRATREES, 3, 0, -1)
    assert power is not None
    frozen, frozen_power, _ = pf._fit_round(tuned, X, y, 3, 0.05, 0.5, 1, models.EXTRATREES, 3, 0, -1)
    #extratrees searches once then freezes, like xgboost
    assert frozen_power is None
    assert not hasattr(frozen, 'cv_results_')


# ---- mlp -------------------------------------------------------------------------------


def test_mlp_adapter_labels_and_margin():
    X, y = _synthetic()
    model = models.MLPMarginClassifier(hidden_layer_sizes=(16,), max_iter=200,
                                       random_state=0).fit(X, y)
    margin = model.decision_function(X)
    assert margin.shape == (len(X),)
    assert margin.min() >= 0.0 and margin.max() <= 1.0
    assert margin[y == 1].mean() > margin[y == -1].mean()
    assert np.array_equal(model.decision_function(X), model.decision_function(X[FEATURES[::-1]]))
    assert type(clone(model)) is models.MLPMarginClassifier


def test_train_cv_mlp_synthetic():
    X, y = _synthetic()
    grid = pf.train_cv(y, X, folds=3, alpha=0.05, model_type=models.MLP,
                       search_iter=3, seed=0)
    assert max(grid.cv_results_['mean_test_score']) > 0
    header, summary = models.describe_model(grid, pd.Index(FEATURES), models.MLP)
    assert 'MLP' in header
    assert 'alpha' in summary.index
