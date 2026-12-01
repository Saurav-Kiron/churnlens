import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from churnlens.api import create_app
from churnlens.data import FEATURES, ROOT, load_data, split_data
from churnlens.train import choose_threshold, make_pipeline


@pytest.fixture(scope='module')
def data():
    return load_data(ROOT / 'data/telco.csv')


def test_disjoint_reproducible_stratified_partitions(data):
    X, y = data
    a, b, c, ya, yb, yc = split_data(X, y)
    assert set(a.index).isdisjoint(b.index)
    assert set(a.index).isdisjoint(c.index)
    assert set(b.index).isdisjoint(c.index)
    assert len(a) + len(b) + len(c) == len(X)
    assert a.index.equals(split_data(X, y)[0].index)
    assert all(abs(part.mean() - y.mean()) < .002 for part in [ya, yb, yc])
    assert 'customerID' not in a and 'Churn' not in a


def test_pipeline_fits_imputer_only_on_training_and_handles_unknowns(data, tmp_path):
    X, y = data
    a, b, _, ya, _, _ = split_data(X, y)
    model = make_pipeline(LogisticRegression(max_iter=2000)).fit(a, ya)
    stats = model.named_steps['preprocess'].named_transformers_['numeric'].named_steps['impute'].statistics_
    assert np.allclose(stats, a[['tenure', 'MonthlyCharges', 'TotalCharges']].median())
    sample = b.iloc[:2].copy()
    sample.loc[:, 'Contract'] = 'Previously unseen category'
    sample.loc[:, 'TotalCharges'] = np.nan
    before = model.predict_proba(sample)
    joblib.dump(model, tmp_path / 'test.joblib')
    after = joblib.load(tmp_path / 'test.joblib').predict_proba(sample)
    assert np.isfinite(before).all() and np.allclose(before, after)


def test_threshold_objective():
    threshold, score = choose_threshold([0, 0, 1, 1], np.array([.1, .2, .6, .8]))
    assert .2 < threshold <= .6
    assert score == 1.


def test_rejects_duplicate_customer_ids(data, tmp_path):
    frame = pd.read_csv(ROOT / 'data/telco.csv')
    frame.loc[1, 'customerID'] = frame.loc[0, 'customerID']
    frame.to_csv(tmp_path / 'bad.csv', index=False)
    with pytest.raises(ValueError, match='unique'):
        load_data(tmp_path / 'bad.csv')


@pytest.fixture
def payload(data):
    X, _ = data
    return json.loads(X.iloc[0].to_json())


def test_real_artifact_api_prediction_matches_pipeline(payload):
    bundle = joblib.load(ROOT / 'artifacts/model.joblib')
    with TestClient(create_app()) as client:
        assert client.get('/health').json()['model_ready']
        response = client.post('/predict', json=payload)
        assert response.status_code == 200, response.text
        result = response.json()
        expected = bundle['pipeline'].predict_proba(pd.DataFrame([payload], columns=FEATURES))[0, 1]
        assert result['churn_probability'] == pytest.approx(expected)
        assert result['predicted_churn'] == bool(expected >= bundle['threshold'])
        assert client.get('/model').json()['dataset_sha256']


@pytest.mark.parametrize('changes', [{'tenure': -1}, {'Contract': 'unknown'}, {'Churn': 'Yes'}, {'PhoneService': 'No', 'MultipleLines': 'Yes'}, {'InternetService': 'No', 'OnlineSecurity': 'Yes'}])
def test_api_rejects_invalid_input(payload, changes):
    with TestClient(create_app()) as client:
        assert client.post('/predict', json={**payload, **changes}).status_code == 422


def test_missing_model_reports_unavailable(payload, tmp_path):
    with TestClient(create_app(tmp_path / 'missing.joblib')) as client:
        assert not client.get('/health').json()['model_ready']
        assert client.post('/predict', json=payload).status_code == 503
