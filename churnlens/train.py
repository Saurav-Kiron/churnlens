"""Train-only CV, validation-only threshold selection, and held-out evaluation."""
import argparse
import json
import platform
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, fbeta_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churnlens.data import CATEGORIES, DATA_URL, FEATURES, NUMERIC, ROOT, load_data, sha256, split_data


def make_pipeline(classifier):
    numeric = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    categorical = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    preprocess = ColumnTransformer([('numeric', numeric, NUMERIC), ('categorical', categorical, list(CATEGORIES))])
    return Pipeline([('preprocess', preprocess), ('model', classifier)])


def choose_threshold(y, probabilities):
    # A fixed validation criterion; never read test labels here.
    thresholds = np.linspace(.05, .95, 91)
    scores = [fbeta_score(y, probabilities >= t, beta=2, zero_division=0) for t in thresholds]
    index = int(np.argmax(scores))
    return round(float(thresholds[index]), 2), float(scores[index])


def metrics(y, probabilities, threshold):
    predicted = probabilities >= threshold
    return {
        'roc_auc': float(roc_auc_score(y, probabilities)),
        'average_precision': float(average_precision_score(y, probabilities)),
        'accuracy': float(accuracy_score(y, predicted)),
        'precision': float(precision_score(y, predicted, zero_division=0)),
        'recall': float(recall_score(y, predicted, zero_division=0)),
        'f1': float(fbeta_score(y, predicted, beta=1, zero_division=0)),
        'f2': float(fbeta_score(y, predicted, beta=2, zero_division=0)),
        'brier_score': float(brier_score_loss(y, probabilities)),
        'confusion_matrix_tn_fp_fn_tp': confusion_matrix(y, predicted, labels=[0, 1]).ravel().tolist(),
    }


def train(data_path, out_dir=ROOT / 'artifacts', report_dir=ROOT / 'reports'):
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    X, y = load_data(data_path)
    Xtrain, Xval, Xtest, ytrain, yval, ytest = split_data(X, y)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    candidates = {
        'logistic_regression': (LogisticRegression(max_iter=2000, random_state=42), {'model__C': [.1, 1., 10.]}),
        'random_forest': (RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=1),
                          {'model__max_depth': [6, None], 'model__min_samples_leaf': [5, 15]}),
    }
    searches, cv_results = {}, {}
    for name, (estimator, params) in candidates.items():
        search = GridSearchCV(make_pipeline(estimator), params, cv=cv, scoring='average_precision', n_jobs=1, error_score='raise')
        search.fit(Xtrain, ytrain)
        searches[name] = search
        cv_results[name] = {'mean_cv_average_precision': float(search.best_score_), 'params': search.best_params_}
        print(name, cv_results[name], flush=True)
    selected = max(cv_results, key=lambda name: cv_results[name]['mean_cv_average_precision'])
    model = searches[selected].best_estimator_
    threshold, validation_f2 = choose_threshold(yval, model.predict_proba(Xval)[:, 1])
    baseline = make_pipeline(DummyClassifier(strategy='prior')).fit(Xtrain, ytrain)
    probabilities = model.predict_proba(Xtest)[:, 1]
    test_metrics = metrics(ytest, probabilities, threshold)
    baseline_metrics = metrics(ytest, baseline.predict_proba(Xtest)[:, 1], .5)
    provenance = {
        'source': DATA_URL, 'dataset_sha256': sha256(data_path),
        'python': platform.python_version(), 'sklearn': sklearn.__version__,
        'seed': 42, 'features': FEATURES, 'selected_model': selected,
        'threshold': threshold, 'validation_f2': validation_f2,
        'model_selection': '3-fold stratified train-only CV by average precision',
        'threshold_selection': 'Validation-only F2 maximum over 0.05 to 0.95 in 0.01 steps',
        'rows': {'all': len(X), 'train': len(Xtrain), 'validation': len(Xval), 'test': len(Xtest)},
        'churn_prevalence': {'train': float(ytrain.mean()), 'validation': float(yval.mean()), 'test': float(ytest.mean())},
        'cross_validation': cv_results, 'test': test_metrics, 'baseline_test': baseline_metrics,
    }
    # The persisted estimator remains fitted on train only, matching the reported test.
    joblib.dump({'pipeline': model, 'threshold': threshold, 'metadata': provenance}, out_dir / 'model.joblib')
    (report_dir / 'metrics.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    assignments = pd.concat([pd.Series(part, index=frame.index) for part, frame in [('train', Xtrain), ('validation', Xval), ('test', Xtest)]])
    assignments.rename('split').to_csv(report_dir / 'splits.csv', index_label='customerID')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    RocCurveDisplay.from_predictions(ytest, probabilities, ax=axes[0], name=selected)
    PrecisionRecallDisplay.from_predictions(ytest, probabilities, ax=axes[1], name=selected)
    ConfusionMatrixDisplay.from_predictions(ytest, probabilities >= threshold, display_labels=['Retained', 'Churn'], ax=axes[2], colorbar=False)
    fig.suptitle(f'ChurnLens held-out evaluation; threshold {threshold:.2f}')
    fig.tight_layout(); fig.savefig(report_dir / 'evaluation.png', dpi=160); plt.close(fig)
    importance = permutation_importance(model, Xtest, ytest, scoring='average_precision', n_repeats=5, random_state=42, n_jobs=1)
    pd.DataFrame({'feature': FEATURES, 'mean_ap_drop': importance.importances_mean, 'std': importance.importances_std}).sort_values('mean_ap_drop', ascending=False).to_csv(report_dir / 'importance.csv', index=False)
    # EDA uses training rows, and does not influence evaluation partitions.
    summary = Xtrain.describe(include='all').astype(object).fillna('').astype(str)
    summary.to_csv(report_dir / 'training_profile.csv')
    print(json.dumps({'selected_model': selected, 'threshold': threshold, 'test': test_metrics}, indent=2), flush=True)
    return provenance


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=ROOT / 'data/telco.csv')
    args = parser.parse_args()
    train(args.data)
