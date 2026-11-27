"""Reproducible, family-separated training and evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.naive_bayes import GaussianNB

from features import RAW, FEATURES, valid_rows, transform
ROOT = Path(__file__).resolve().parent
SEED = 42


def prepare(path):
    df = pd.read_csv(path, na_values=['.', 'NA', ''])
    required = set(RAW + ['fam', 'zyg'])
    if not required.issubset(df.columns):
        raise ValueError(f'Missing columns: {sorted(required - set(df.columns))}')
    code = pd.to_numeric(df.zyg, errors='coerce')
    eligible = code.isin([1, 2, 3, 4, 6, 7, 8, 9]) & df.fam.notna() & valid_rows(df)
    clean = df.loc[eligible].copy()
    clean['target'] = code.loc[eligible].isin([1, 2, 6, 7]).astype(int)
    clean = clean.drop_duplicates(subset=['fam'] + RAW + ['target'])
    if clean.groupby('fam').target.nunique().gt(1).any():
        raise ValueError('Conflicting zygosity labels within a family.')
    if clean.groupby('target').fam.nunique().reindex([0, 1], fill_value=0).min() < 10:
        raise ValueError('Need at least 10 distinct families per class.')
    return clean, len(df)


def partitions(X, y, groups, n):
    folds = list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SEED).split(X, y, groups))
    for a, b in folds:
        if set(groups.iloc[a]) & set(groups.iloc[b]):
            raise RuntimeError('Family leakage detected.')
        if y.iloc[a].nunique() != 2 or y.iloc[b].nunique() != 2:
            raise ValueError('Both classes must occur in every fold; provide more families.')
    return folds


def evaluate(model, X, y):
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, list(model.classes_).index(1)]
    return {'accuracy': accuracy_score(y, pred), 'balanced_accuracy': balanced_accuracy_score(y, pred),
            'precision': precision_score(y, pred, zero_division=0), 'recall': recall_score(y, pred, zero_division=0),
            'f1': f1_score(y, pred, zero_division=0), 'roc_auc': roc_auc_score(y, prob),
            'confusion_matrix': confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def fit(path, out, demo=False, source=None):
    df, total = prepare(path)
    X, y, g = transform(df), df.target, df.fam
    a, b = partitions(X, y, g, 5)[0]
    Xt, yt, gt = X.iloc[a], y.iloc[a], g.iloc[a]
    inner = partitions(Xt, yt, gt, 4)
    models = {'Gaussian Naive Bayes': GaussianNB(),
              'Random Forest': RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=SEED, n_jobs=1)}
    result = {'dataset': 'SYNTHETIC DEMO — software testing only' if demo else (source or 'Imported dataset — provenance must be verified'),
              'demo': demo, 'source_rows': total, 'eligible_rows': len(df), 'excluded_rows': total-len(df),
              'train_rows': len(a), 'test_rows': len(b), 'train_families': int(gt.nunique()),
              'test_families': int(g.iloc[b].nunique()), 'seed': SEED, 'cv_folds': 4,
              'class_counts': {'DZ': int((y==0).sum()), 'MZ': int((y==1).sum())},
              'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
              'sklearn_version': sklearn.__version__, 'features': FEATURES, 'models': {}}
    baseline = DummyClassifier(strategy='most_frequent').fit(Xt, yt)
    result['baseline'] = evaluate(baseline, X.iloc[b], y.iloc[b])
    for name, model in models.items():
        cv = cross_validate(model, Xt, yt, cv=inner, scoring=['balanced_accuracy', 'roc_auc'], error_score='raise')
        result['models'][name] = {'cv_balanced_accuracy': float(np.mean(cv['test_balanced_accuracy'])),
                                 'cv_balanced_accuracy_sd': float(np.std(cv['test_balanced_accuracy'])),
                                 'cv_roc_auc': float(np.mean(cv['test_roc_auc']))}
    result['selected_model'] = max(models, key=lambda name: result['models'][name]['cv_balanced_accuracy'])
    for name, model in models.items():
        model.fit(Xt, yt)
        result['models'][name].update(evaluate(model, X.iloc[b], y.iloc[b]))
    result['rf_feature_importance'] = dict(zip(FEATURES, models['Random Forest'].feature_importances_.tolist()))
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    temp = out / 'twins.tmp'
    joblib.dump({'models': models, 'report': result}, temp)
    temp.replace(out / 'twins.joblib')
    (out / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--csv', type=Path, required=True)
    p.add_argument('--out', type=Path, default=ROOT/'models'/'real')
    args = p.parse_args()
    fit(args.csv, args.out)
