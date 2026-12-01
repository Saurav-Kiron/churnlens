import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_URL = 'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv'
DATA_SHA256 = '16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91'
NUMERIC = ['tenure', 'MonthlyCharges', 'TotalCharges']
CATEGORIES = {
    'gender': ['Female', 'Male'],
    'SeniorCitizen': [0, 1],
    'Partner': ['No', 'Yes'], 'Dependents': ['No', 'Yes'],
    'PhoneService': ['No', 'Yes'],
    'MultipleLines': ['No', 'Yes', 'No phone service'],
    'InternetService': ['DSL', 'Fiber optic', 'No'],
    'OnlineSecurity': ['No', 'Yes', 'No internet service'],
    'OnlineBackup': ['No', 'Yes', 'No internet service'],
    'DeviceProtection': ['No', 'Yes', 'No internet service'],
    'TechSupport': ['No', 'Yes', 'No internet service'],
    'StreamingTV': ['No', 'Yes', 'No internet service'],
    'StreamingMovies': ['No', 'Yes', 'No internet service'],
    'Contract': ['Month-to-month', 'One year', 'Two year'],
    'PaperlessBilling': ['No', 'Yes'],
    'PaymentMethod': ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'],
}
FEATURES = NUMERIC + list(CATEGORIES)


def load_data(path):
    frame = pd.read_csv(path)
    required = {'customerID', 'Churn', *FEATURES}
    if not required.issubset(frame.columns):
        raise ValueError(f'Missing columns: {sorted(required - set(frame.columns))}')
    if frame.customerID.isna().any() or frame.customerID.duplicated().any():
        raise ValueError('Customer identifiers must be present and unique')
    if not frame.Churn.isin(['Yes', 'No']).all():
        raise ValueError('Churn must contain Yes or No labels')
    for column in NUMERIC:
        raw = frame[column].astype(str).str.strip()
        clean = pd.to_numeric(raw.replace('', np.nan), errors='raise')
        if (clean.dropna() < 0).any() or not np.isfinite(clean.dropna()).all():
            raise ValueError(f'Invalid numeric values in {column}')
        frame[column] = clean
    for column, allowed in CATEGORIES.items():
        if not frame[column].isin(allowed).all():
            raise ValueError(f'Invalid categories in {column}')
    frame = frame.set_index('customerID')
    return frame[FEATURES], frame.Churn.eq('Yes').astype(int)


def split_data(X, y, seed=42):
    Xdev, Xtest, ydev, ytest = train_test_split(X, y, test_size=.2, stratify=y, random_state=seed)
    Xtrain, Xval, ytrain, yval = train_test_split(Xdev, ydev, test_size=.25, stratify=ydev, random_state=seed)
    return Xtrain, Xval, Xtest, ytrain, yval, ytest


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
