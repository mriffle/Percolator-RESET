#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 22 2026

Model construction for percolator RESET.

This module isolates everything that depends on the choice of classifier, so that the
rest of the pipeline only ever needs an object exposing decision_function(). Adding a
further model type should require changes here and nowhere else.
"""

import sys

import numpy as np
import pandas as pd
from sklearn import svm
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV

SVM = 'svm'
XGBOOST = 'xgboost'
MODEL_TYPES = [SVM, XGBOOST]

#the fixed booster settings; only the entries in XGB_PARAM_SPACE are searched over
XGB_FIXED_PARAMS = dict(
    learning_rate=0.05,
    tree_method='hist',
    importance_type='gain',
    eval_metric='logloss',
    verbosity=0,
)

#scale_pos_weight <= 1 is the analogue of the C_neg >= C_pos constraint used for the SVM:
#decoys are reliably negative, whereas the positive training set is contaminated, so the
#positive class should never be weighted more heavily than the negative one.
XGB_PARAM_SPACE = {
    'max_depth': [3, 4, 5, 6, 7, 8],
    'min_child_weight': [1, 3, 5, 10, 20],
    'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'scale_pos_weight': [0.1, 0.25, 0.5, 0.75, 1.0],
    'n_estimators': [100, 250, 500],
    'reg_lambda': [1, 5, 20],
}

_XGB_CLASS = None
#########################################################################################################


def _import_xgboost():
    '''

    Returns
    -------
    The xgboost.XGBClassifier class, or exits with an informative message if xgboost
    is not installed. xgboost is an optional dependency so that the default (SVM)
    install does not pull in a large binary wheel.

    '''

    try:
        from xgboost import XGBClassifier
    except ImportError:
        sys.exit(
            "--model xgboost requires the xgboost package, which is not installed. \n"
            "Install it with: pip install 'Percolator RESET[xgboost]' (or pip install xgboost). \n")
    return XGBClassifier
#########################################################################################################


def get_xgb_class():
    '''

    Returns
    -------
    XGBMarginClassifier, a thin adapter around xgboost.XGBClassifier that makes it a
    drop-in replacement for svm.LinearSVC within percolator RESET. It reconciles two
    incompatibilities:

    1. xgboost rejects the target-decoy label convention (-1/+1) used throughout this
       package, requiring labels in [0, n_classes). The labels are mapped at fit time
       so that every caller can keep using -1/+1.
    2. xgboost has no decision_function. The raw margin is exposed under that name; it
       is monotone in the predicted probability, so the ranking consumed by
       TDC_flex_c and custom_accuracy is unchanged.

    The class is built lazily and cached so that a single class object exists per
    process, and defines no new __init__ parameters so that get_params/set_params and
    sklearn.base.clone are inherited correctly.

    '''

    global _XGB_CLASS

    if _XGB_CLASS is not None:
        return _XGB_CLASS

    XGBClassifier = _import_xgboost()

    class XGBMarginClassifier(XGBClassifier):
        '''xgboost.XGBClassifier speaking the -1/+1 label and decision_function dialect.'''

        def fit(self, X, y, **kwargs):
            return super().fit(X, (np.asarray(y) == 1).astype(int), **kwargs)

        def decision_function(self, X):
            #reorder to the training column order where possible; unlike LinearSVC,
            #xgboost validates feature names, and callers select columns by membership
            #rather than by position.
            feature_names = getattr(self, 'feature_names_in_', None)
            if feature_names is not None and hasattr(X, 'columns'):
                X = X[list(feature_names)]
            return self.predict(X, output_margin=True)

    _XGB_CLASS = XGBMarginClassifier
    return _XGB_CLASS
#########################################################################################################


def build_class_weights(Cs):
    '''

    Parameters
    ----------
    Cs : List
        Candidate class weights.

    Returns
    -------
    The class_weight grid for the SVM, restricted to C_neg >= C_pos.

    '''

    return [{-1: C_neg, 1: C_pos}
            for C_neg in Cs for C_pos in Cs if C_neg >= C_pos]
#########################################################################################################


def build_search(model_type, scorer, folds, Cs=[0.1, 1, 10], kernel='linear', degree=2,
                 randomized=False, search_iter=20, seed=None, n_jobs=-1):
    '''

    Parameters
    ----------
    model_type : String
        One of MODEL_TYPES.
    scorer : Callable
        The scorer produced by sklearn.metrics.make_scorer.
    folds : Int
        Number of folds for k-fold cross-validation.
    Cs : List, optional
        Candidate SVM class weights. The default is [0.1, 1, 10].
    kernel : String, optional
        SVM kernel. The default is 'linear'.
    degree : Int, optional
        Degree used if a polynomial kernel is specified. The default is 2.
    randomized : Bool, optional
        Whether the non-linear SVM search should be randomized rather than exhaustive.
        Only consulted for the SVM; xgboost is always searched randomly. The default is False.
    search_iter : Int, optional
        Number of candidates sampled for a randomized search. The default is 20.
    seed : Int, optional
        Random seed, for reproducible candidate sampling and boosting. The default is None.
    n_jobs : Int, optional
        Threads used by the xgboost booster. The default is -1.

    Returns
    -------
    An unfitted search object exposing fit, cv_results_ and decision_function.

    '''

    if model_type not in MODEL_TYPES:
        sys.exit("--model %s not recognised. Choose one of: %s. \n" %
                 (model_type, ', '.join(MODEL_TYPES)))

    if model_type == XGBOOST:
        XGBMarginClassifier = get_xgb_class()
        estimator = XGBMarginClassifier(
            random_state=seed, n_jobs=n_jobs, **XGB_FIXED_PARAMS)
        return RandomizedSearchCV(estimator, param_distributions=XGB_PARAM_SPACE,
                                  n_iter=search_iter, cv=folds, scoring=scorer,
                                  random_state=seed)

    class_weight = build_class_weights(Cs)

    if kernel == 'linear':
        param_grid = dict(class_weight=class_weight)
        return GridSearchCV(svm.LinearSVC(max_iter=int(1e7), dual=True),
                            param_grid=param_grid, cv=folds, scoring=scorer)

    if kernel == 'rbf':
        gamma_range = np.logspace(-3, 5, 10)
        param_grid = dict(gamma=gamma_range, class_weight=class_weight)
    else:
        gamma_range = [0.1, 1, 10]
        coef0_range = [0.1, 1, 10]
        degree = [degree]
        param_grid = dict(gamma=gamma_range, degree=degree, coef0=coef0_range,
                          class_weight=class_weight)

    if randomized:
        return RandomizedSearchCV(svm.SVC(kernel=kernel), param_distributions=param_grid,
                                  n_iter=10, cv=folds, scoring=scorer)

    return GridSearchCV(svm.SVC(), param_grid=param_grid, cv=folds, scoring=scorer)
#########################################################################################################


def unwrap_estimator(model):
    '''

    Parameters
    ----------
    model : A fitted search object or a fitted estimator.

    Returns
    -------
    The underlying estimator. do_svm returns a search object on rounds where the
    hyperparameters were tuned, and a bare estimator on rounds where they were frozen.

    '''

    return getattr(model, 'best_estimator_', model)
#########################################################################################################


def describe_model(model, columns_trained, model_type=None):
    '''

    Parameters
    ----------
    model : A fitted search object or a fitted estimator.
    columns_trained : Pandas Index
        Names of the columns used during training.
    model_type : String, optional
        One of MODEL_TYPES. If omitted, the description is chosen by inspecting the
        fitted estimator. The default is None.

    Returns
    -------
    A (header, pandas Series) pair summarising the learnt model, for logging. Linear
    models are described by their coefficients, tree ensembles by their feature
    importances.

    '''

    estimator = unwrap_estimator(model)
    columns_trained = pd.Index(columns_trained)

    if model_type is None:
        #xgboost only exposes coef_ for the (unused) gblinear booster, so this correctly
        #falls through to feature importances for the gbtree default
        linear = hasattr(estimator, 'coef_')
    else:
        linear = (model_type == SVM)

    if linear:
        coefficients = np.concatenate(
            (estimator.coef_[0], estimator.intercept_))
        coefficients = pd.Series(coefficients)
        coefficients.index = columns_trained.append(pd.Index(['intercept']))
        return ('Final SVM feature coefficients:', coefficients)

    importances = pd.Series(
        np.asarray(estimator.feature_importances_, dtype='float64'), index=columns_trained)
    return ('Final XGBoost feature importances (gain):',
            importances.sort_values(ascending=False))
#########################################################################################################
