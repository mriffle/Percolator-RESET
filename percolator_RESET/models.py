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
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV

SVM = 'svm'
XGBOOST = 'xgboost'
RBFSVM = 'rbfsvm'
EXTRATREES = 'extratrees'
MLP = 'mlp'
MODEL_TYPES = [SVM, XGBOOST, RBFSVM, EXTRATREES, MLP]

#model types that select hyperparameters by an expensive search, and so are searched once
#and then held fixed across the remaining Percolator iterations (unlike the linear SVM,
#whose class-weight grid is cheap enough to re-run every iteration)
SEARCH_ONCE = [XGBOOST, RBFSVM, EXTRATREES, MLP]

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

#An RBF SVM via a Nystroem feature map feeding a LinearSVC. Exact svm.SVC is O(n^2)-O(n^3)
#and infeasible at 6k-25k training PSMs; the Nystroem approximation keeps training linear in
#the sample count while still giving a non-linear, smooth (tie-free) decision function. gamma
#is the RBF bandwidth; the class weights mirror the linear SVM's C_neg >= C_pos convention.
#
#gamma is capped at 1.0. A large bandwidth makes the kernel so local that every training PSM
#is similar only to itself, so the SVM memorises the training data and returns a near-binary
#self-ranking; the Percolator loop derives the next iteration's positive set from that ranking,
#so it collapses (observed as a drop to near-zero discoveries on the open search). sklearn's
#'scale' default is ~0.05, so this range brackets it without entering the memorising regime.
RBF_N_COMPONENTS = 300
RBF_PARAM_SPACE = {
    'nys__gamma': list(np.logspace(-3, 0, 7)),
    'svc__class_weight': None,   # filled in build_search from build_class_weights(Cs)
}

#ExtraTrees averages over many randomised trees, so variance - the main obstacle for a boosted
#ensemble on this problem - is reduced by growing more of them. class_weight is the analogue of
#the SVM's asymmetric weighting; 'balanced_subsample'/'balanced' downweight the (contaminated)
#positive class, and the explicit dict mirrors C_neg >= C_pos.
#
#min_samples_leaf is floored above 1 and max_depth is bounded on purpose. The Percolator loop
#derives each iteration's positive training set from the model's ranking of the training data
#itself, so trees allowed to grow leaves down to single samples memorise that data and return a
#near-binary self-ranking, which collapses the positive set after the first iteration (observed
#as a sudden drop to zero discoveries). Keeping leaves large forces generalisation, which both
#fixes that degeneracy and regularises variance.
EXTRATREES_PARAM_SPACE = {
    'n_estimators': [200, 400, 800],
    'max_features': ['sqrt', 0.5, 1.0],
    'min_samples_leaf': [5, 20, 50, 100],
    'max_depth': [10, 20, 30],
    'class_weight': [None, 'balanced', 'balanced_subsample',
                     {-1: 1, 1: 1}, {-1: 1, 1: 0.5}, {-1: 1, 1: 0.25}],
}

#A multi-layer perceptron. Smooth non-linear scores (tie-free), with precedent for this exact
#problem (Q-ranker). Capacity is kept modest and L2 regularisation (alpha) and early stopping
#are searched over: an over-parameterised network would memorise the training data and hand the
#Percolator loop a degenerate self-ranking, the same failure seen with deep trees and a large
#RBF bandwidth. Features are already standardised upstream by do_scale, which the MLP optimiser
#needs. class_weight is not exposed by MLPClassifier, so the positive/negative balance is left
#to the RESET decoy split rather than a per-class weight.
MLP_PARAM_SPACE = {
    'hidden_layer_sizes': [(32,), (64,), (32, 16), (64, 32)],
    'alpha': [1e-4, 1e-3, 1e-2, 1e-1],
    'learning_rate_init': [1e-3, 3e-3, 1e-2],
}
MLP_FIXED_PARAMS = dict(
    activation='relu',
    solver='adam',
    max_iter=300,
    early_stopping=True,
    n_iter_no_change=10,
)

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


class _ProbaMarginMixin:
    '''

    Exposes predict_proba as decision_function for scikit-learn classifiers that lack one, so
    that an ExtraTrees ensemble or an MLP is a drop-in replacement for the SVM. Unlike xgboost,
    these accept the -1/+1 label convention natively (via scikit-learn's label encoding), so
    only decision_function needs supplying. Averaging class probabilities also yields a
    finer-grained, smoother score than a single boosted margin, which is the property we want.

    '''

    def decision_function(self, X):
        #select the training columns by name where possible, mirroring the xgboost adapter
        feature_names = getattr(self, 'feature_names_in_', None)
        if feature_names is not None and hasattr(X, 'columns'):
            X = X[list(feature_names)]
        proba = self.predict_proba(X)
        pos = list(self.classes_).index(1)
        return proba[:, pos]
#########################################################################################################


class ExtraTreesMargin(_ProbaMarginMixin, ExtraTreesClassifier):
    '''ExtraTreesClassifier exposing predict_proba(+1) as decision_function.'''
#########################################################################################################


class MLPMarginClassifier(_ProbaMarginMixin, MLPClassifier):
    '''MLPClassifier exposing predict_proba(+1) as decision_function.'''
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

    if model_type == RBFSVM:
        pipe = Pipeline([
            ('nys', Nystroem(n_components=RBF_N_COMPONENTS, random_state=seed)),
            ('svc', svm.LinearSVC(max_iter=int(1e7), dual=True)),
        ])
        param_space = dict(RBF_PARAM_SPACE)
        param_space['svc__class_weight'] = build_class_weights(Cs)
        return RandomizedSearchCV(pipe, param_distributions=param_space,
                                  n_iter=search_iter, cv=folds, scoring=scorer,
                                  random_state=seed)

    if model_type == EXTRATREES:
        estimator = ExtraTreesMargin(random_state=seed, n_jobs=n_jobs)
        return RandomizedSearchCV(estimator, param_distributions=EXTRATREES_PARAM_SPACE,
                                  n_iter=search_iter, cv=folds, scoring=scorer,
                                  random_state=seed)

    if model_type == MLP:
        estimator = MLPMarginClassifier(random_state=seed, **MLP_FIXED_PARAMS)
        return RandomizedSearchCV(estimator, param_distributions=MLP_PARAM_SPACE,
                                  n_iter=search_iter, cv=folds, scoring=scorer,
                                  random_state=seed)

    class_weight = build_class_weights(Cs)

    #dual=False solves the primal. liblinear's dual has one variable per sample and its primal
    #one per feature, so the dual is the wrong side to be on whenever n_samples >> n_features --
    #which is the normal shape here (33,964 x 16 on the metaproteomics benchmark, a ratio of
    #2,123:1). sklearn's own guidance for LinearSVC is "prefer dual=False when n_samples >
    #n_features". Measured over one pass of the class-weight grid on that training matrix: the
    #dual needs 5,519-634,133 coordinate-descent epochs and 114.4 s, the primal 9-10 Newton
    #steps and 0.1 s. End to end that is 2282 s -> 9 s.
    #
    #The two formulations share an optimum (strong duality), so this is a solver change and not
    #a model change, but it is NOT bit-identical: both stop at a finite tol and the iterative
    #loop in _fit_round amplifies the difference, since each round derives its positive set from
    #the previous round's ranking. Measured against the stock dual path at a fixed seed:
    #Spearman 0.999895 over 107,982 rows, 6401 -> 6423 discoveries at 1% FDR, against a
    #seed-to-seed spread of 6222-6935. See the invariant note in CLAUDE.md.
    #
    #max_iter is left at 1e7 deliberately. It no longer binds (the primal converges in ~10
    #iterations) but SVM training runs under warnings.filterwarnings("error"), so a slack cap
    #costs nothing while a tight one would turn any future non-convergence into a hard exit.
    if kernel == 'linear':
        param_grid = dict(class_weight=class_weight)
        return GridSearchCV(svm.LinearSVC(max_iter=int(1e7), dual=False),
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


def describe_hyperparameters(model, model_type=None):
    '''

    Parameters
    ----------
    model : A fitted search object or a fitted estimator.
    model_type : String, optional
        One of MODEL_TYPES.

    Returns
    -------
    A (header, pandas Series) pair giving the hyperparameters the randomized search
    selected, or None when there is nothing to report.

    The non-linear models tune on the first training iteration and then freeze, so the
    chosen values are not otherwise recoverable from the run: describe_model reports
    feature importances, which say which features mattered but not how the model was
    configured. That matters most for the memorization guard rails -- bounded max_depth,
    floored min_samples_leaf, capped gamma -- since a search sitting against a bound is
    the signal that the space is mis-specified, and it is invisible without this.

    Deliberately returns None for SVM. That is the published linear path, and leaving its
    log output untouched keeps it byte-comparable with published runs.

    '''

    if model_type == SVM:
        return None

    #best_params_ is only present while the search object is alive. The non-linear
    #models tune on the first training iteration and then hand back a bare frozen
    #estimator, so by the time the run finishes there is usually no search object
    #left -- read the values back off the fitted estimator in that case.
    params = getattr(model, 'best_params_', None)

    if not params:
        estimator = unwrap_estimator(model)
        if estimator is None:
            return None
        searched = _searched_param_names(model_type)
        if not searched:
            return None
        try:
            fitted = estimator.get_params(deep=True)
        except (AttributeError, TypeError):
            return None
        params = {k: fitted[k] for k in searched if k in fitted}

    if not params:
        return None

    summary = pd.Series({str(k): str(v) for k, v in sorted(params.items())})
    return ('Hyperparameters selected by randomized search:', summary)


def _searched_param_names(model_type):
    '''

    The parameter names build_search actually searches over, for a given model type.
    Used to pick the tuned values back out of a fitted estimator's full get_params(),
    which otherwise buries them among dozens of untouched defaults.

    '''

    if model_type == XGBOOST:
        return sorted(XGB_PARAM_SPACE)
    if model_type == EXTRATREES:
        return sorted(EXTRATREES_PARAM_SPACE)
    if model_type == MLP:
        return sorted(MLP_PARAM_SPACE)
    if model_type == RBFSVM:
        #build_search adds svc__class_weight to a copy of RBF_PARAM_SPACE
        return sorted(list(RBF_PARAM_SPACE) + ['svc__class_weight'])
    return []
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

    if model_type == RBFSVM:
        #the LinearSVC operates in the Nystroem feature space, so its coefficients do not
        #map back to the input features; report the chosen bandwidth instead
        gamma = getattr(getattr(estimator, 'named_steps', {}).get('nys', None), 'gamma', None)
        summary = pd.Series({'nystroem_components': RBF_N_COMPONENTS, 'gamma': gamma})
        return ('Final RBF-SVM (Nystroem) settings:', summary)

    if model_type == MLP:
        #a network has no per-feature summary; report its architecture instead
        summary = pd.Series({'hidden_layer_sizes': str(estimator.hidden_layer_sizes),
                             'alpha': estimator.alpha,
                             'n_iter': getattr(estimator, 'n_iter_', None)})
        return ('Final MLP settings:', summary)

    if model_type is None:
        #xgboost only exposes coef_ for the (unused) gblinear booster, so this correctly
        #falls through to feature importances for the gbtree default. note MLPClassifier
        #exposes coefs_ (plural), not coef_, so it does not collide here.
        linear = hasattr(estimator, 'coef_')
    else:
        linear = (model_type == SVM)

    if linear:
        coefficients = np.concatenate(
            (estimator.coef_[0], estimator.intercept_))
        coefficients = pd.Series(coefficients)
        coefficients.index = columns_trained.append(pd.Index(['intercept']))
        return ('Final SVM feature coefficients:', coefficients)

    labels = {XGBOOST: 'Final XGBoost feature importances (gain):',
              EXTRATREES: 'Final extra-trees feature importances:'}
    header = labels.get(model_type, 'Final feature importances:')

    importances = pd.Series(
        np.asarray(estimator.feature_importances_, dtype='float64'), index=columns_trained)
    return (header, importances.sort_values(ascending=False))
#########################################################################################################
