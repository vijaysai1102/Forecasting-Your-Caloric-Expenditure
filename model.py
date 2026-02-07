"""XGBoost model for Calories Burnt Prediction."""

import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import XGBOOST_PARAMS


def build_model(**kwargs):
    """Build XGBoost regressor with default or overridden params."""
    params = {**XGBOOST_PARAMS, **kwargs}
    return xgb.XGBRegressor(**params)


def train_model(X_train, y_train, X_val=None, y_val=None, **model_kwargs):
    """
    Train XGBoost and optionally evaluate on validation set.
    Returns fitted model.
    """
    model = build_model(**model_kwargs)
    if X_val is not None and y_val is not None:
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
    else:
        model.fit(X_train, y_train)
    return model


def evaluate(model, X, y):
    """Return dict of MAE, RMSE, R2."""
    pred = model.predict(X)
    return {
        "MAE": mean_absolute_error(y, pred),
        "RMSE": np.sqrt(mean_squared_error(y, pred)),
        "R2": r2_score(y, pred),
    }
