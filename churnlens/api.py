"""Validated local inference using the same persisted preprocessing pipeline."""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from churnlens.data import FEATURES, ROOT


class Customer(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    tenure: int = Field(ge=0, le=120)
    MonthlyCharges: float = Field(ge=0, le=1000)
    TotalCharges: float | None = Field(default=None, ge=0, le=100000)
    gender: Literal['Female', 'Male']
    SeniorCitizen: Literal[0, 1]
    Partner: Literal['No', 'Yes']
    Dependents: Literal['No', 'Yes']
    PhoneService: Literal['No', 'Yes']
    MultipleLines: Literal['No', 'Yes', 'No phone service']
    InternetService: Literal['DSL', 'Fiber optic', 'No']
    OnlineSecurity: Literal['No', 'Yes', 'No internet service']
    OnlineBackup: Literal['No', 'Yes', 'No internet service']
    DeviceProtection: Literal['No', 'Yes', 'No internet service']
    TechSupport: Literal['No', 'Yes', 'No internet service']
    StreamingTV: Literal['No', 'Yes', 'No internet service']
    StreamingMovies: Literal['No', 'Yes', 'No internet service']
    Contract: Literal['Month-to-month', 'One year', 'Two year']
    PaperlessBilling: Literal['No', 'Yes']
    PaymentMethod: Literal['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)']

    @model_validator(mode='after')
    def service_consistency(self):
        if (self.PhoneService == 'No') != (self.MultipleLines == 'No phone service'):
            raise ValueError('PhoneService and MultipleLines are inconsistent')
        for key in ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']:
            if (self.InternetService == 'No') != (getattr(self, key) == 'No internet service'):
                raise ValueError(f'InternetService and {key} are inconsistent')
        return self


def create_app(model_path=None):
    path = Path(model_path or os.getenv('CHURN_MODEL_PATH', ROOT / 'artifacts/model.joblib'))

    @asynccontextmanager
    async def lifespan(app):
        # Only load a locally generated trusted artifact; joblib is executable serialization.
        app.state.bundle = joblib.load(path) if path.is_file() else None
        yield

    app = FastAPI(title='ChurnLens', description='Educational sample-data churn inference. Interactive API at /docs.', lifespan=lifespan)

    @app.get('/health')
    def health():
        return {'status': 'ok', 'model_ready': app.state.bundle is not None}

    @app.get('/model')
    def info():
        if app.state.bundle is None:
            raise HTTPException(503, 'Train the model first: python -m churnlens.train')
        return app.state.bundle['metadata']

    @app.post('/predict')
    def predict(customer: Customer):
        bundle = app.state.bundle
        if bundle is None:
            raise HTTPException(503, 'Train the model first: python -m churnlens.train')
        frame = pd.DataFrame([customer.model_dump()], columns=FEATURES).fillna(float('nan'))
        probability = float(bundle['pipeline'].predict_proba(frame)[0, 1])
        return {'churn_probability': probability, 'predicted_churn': probability >= bundle['threshold'],
                'threshold': bundle['threshold'], 'model': bundle['metadata']['selected_model'],
                'dataset': 'IBM Telco sample; probability is a model estimate, not a guaranteed outcome'}

    return app


app = create_app()
