"""Price prediction models.

Target: log(price) - house prices are right-skewed, so a log target gives
better-behaved errors; predictions are converted back to lakhs.

Compares 4 models with 5-fold cross-validation, then fits the best one
(Linear Regression on log-price with log-sqft: a classic "hedonic" pricing
model where price ~ location premium x size^beta) and derives an 80% price
range from its cross-validated errors.

Usage:  python -m src.model      # prints model comparison, saves metrics
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "houses_clean.csv"
METRICS = ROOT / "data" / "processed" / "model_metrics.json"

CAT = ["location", "area_type"]
NUM = ["total_sqft", "log_sqft", "bhk", "bath", "balcony", "ready_to_move"]
FEATURES = CAT + NUM


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_sqft"] = np.log(df["total_sqft"])
    return df
SEED = 42


def _prep(scale: bool):
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        ("num", StandardScaler() if scale else "passthrough", NUM),
    ])


def candidate_models() -> dict:
    return {
        "Linear Regression": Pipeline([("prep", _prep(True)), ("m", LinearRegression())]),
        "Ridge Regression": Pipeline([("prep", _prep(True)), ("m", Ridge(alpha=1.0))]),
        "Random Forest": Pipeline([("prep", _prep(False)), ("m", RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=SEED))]),
        "Gradient Boosting": Pipeline([("prep", _prep(False)), ("m", HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, random_state=SEED))]),
    }


def _metrics(y_true_lakhs, y_pred_lakhs) -> dict:
    err = y_pred_lakhs - y_true_lakhs
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y_true_lakhs - y_true_lakhs.mean()) ** 2)
    return {
        "R2": float(1 - ss_res / ss_tot),
        "MAE_lakhs": float(np.mean(np.abs(err))),
        "MAPE": float(np.mean(np.abs(err) / y_true_lakhs)),
        "within_10pct": float(np.mean(np.abs(err) / y_true_lakhs <= 0.10)),
    }


def compare_models(df: pd.DataFrame) -> pd.DataFrame:
    """5-fold CV for every candidate. Metrics are on the price scale (lakhs)."""
    df = add_features(df)
    X, y = df[FEATURES], np.log(df["price"])
    cv = KFold(5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in candidate_models().items():
        pred = np.exp(cross_val_predict(model, X, y, cv=cv))
        rows.append({"model": name, **_metrics(df["price"].to_numpy(), pred)})
    return pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)


def fit_final(df: pd.DataFrame, best: str = "Linear Regression") -> dict:
    """Fit the chosen model on all data. The price range comes from the model's own
    cross-validated errors: 80% of past predictions fell between the 10th and 90th
    percentile of the error ratio, so we apply those ratios to new predictions."""
    df = add_features(df)
    X, y = df[FEATURES], np.log(df["price"])
    model = candidate_models()[best]
    cv_pred = cross_val_predict(model, X, y, cv=KFold(5, shuffle=True, random_state=SEED))
    resid = y - cv_pred                                   # log(actual / predicted)
    return {
        "name": best,
        "point": model.fit(X, y),
        "lo_ratio": float(np.exp(np.quantile(resid, 0.10))),
        "hi_ratio": float(np.exp(np.quantile(resid, 0.90))),
    }


def predict(models: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Predicted price (lakhs) with an 80% range (10th-90th percentile)."""
    pred = np.exp(models["point"].predict(add_features(rows)[FEATURES]))
    return pd.DataFrame({"pred": pred,
                         "low": pred * models["lo_ratio"],
                         "high": pred * models["hi_ratio"]}, index=rows.index)


def main():
    df = pd.read_csv(CLEAN)
    print(f"Comparing models on {len(df):,} listings (5-fold CV)...")
    res = compare_models(df)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    METRICS.write_text(json.dumps({"n_listings": len(df), "results": res.to_dict("records")},
                                  indent=2))
    print(f"Saved -> {METRICS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
