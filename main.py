"""Freight-rate model with date-based validation and fold-safe preprocessing.

Expected input files (either location/name is accepted):
  data/train_test.csv or data/train-test.csv
  data/validation.csv
  data/validation_predictions_template.csv (optional)
  data/december_chart_inputs.csv or data/december-chart-inputs.csv (optional)

Install dependencies with:
  python -m pip install pandas numpy scikit-learn lightgbm xgboost catboost

Run from the project folder with:
  python main.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None


ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "validation_predictions.csv"
DECEMBER_OUTPUT_PATH = ROOT / "december_predictions.csv"
HOLDOUT_START = pd.Timestamp("2025-09-01")
N_SPLITS = 4
RANDOM_STATE = 42
MAX_ESTIMATORS = 1200
EARLY_STOPPING_ROUNDS = 100
EXTRA_TREES_ESTIMATORS = 500
XGBOOST_ESTIMATORS = 1200
CATBOOST_ESTIMATORS = 1200
MODEL_SELECTION_METRIC = "cv_mae"

RAW_CAT_FEATURES = ["pickup", "delivery", "equipment"]
CAT_FEATURES = [
    "pickup",
    "delivery",
    "equipment",
    "lane",
    "orig_cluster",
    "dest_cluster",
    "cluster_lane",
]
RAW_NUMERIC_FEATURES = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "weight",
    "market_index",
    "quote_signal",
    "month",
    "day_of_week",
]
ENGINEERED_NUMERIC_FEATURES = [
    "haversine_miles",
    "circuity",
    "bearing_sin",
    "bearing_cos",
    "weight_per_mile",
    "is_heavy_load",
    "market_x_quote",
    "is_month_end",
    "is_weekend",
    "month_sin",
    "month_cos",
    "dow_sin",
    "dow_cos",
]
MISSING_FLAG_FEATURES = ["weight", "market_index"]
FEATURES = CAT_FEATURES + RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES + [
    f"{column}_was_missing" for column in MISSING_FLAG_FEATURES
]
N_SPATIAL_CLUSTERS = 20

REQUIRED_BASE_COLUMNS = [
    "load_id",
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "date",
]
OPTIONAL_NUMERIC_COLUMNS = ["market_index", "quote_signal"]
RAW_NUMERIC_COLUMNS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "weight",
    "market_index",
    "quote_signal",
]


def find_file(candidates: Iterable[str], required: bool = True) -> Path | None:
    """Find a data file in the conventional data/ folder or project root."""
    for candidate in candidates:
        path = ROOT / candidate
        if path.exists():
            return path
    if required:
        tried = "\n  ".join(str(ROOT / candidate) for candidate in candidates)
        raise FileNotFoundError(f"Could not find an input file. Tried:\n  {tried}")
    return None


def load_and_clean(path: Path, labeled: bool) -> pd.DataFrame:
    """Load data and apply only deterministic, well-justified corrections."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    missing_required = [column for column in REQUIRED_BASE_COLUMNS if column not in df]
    if missing_required:
        raise ValueError(f"{path.name} is missing required columns: {missing_required}")
    if df["load_id"].isna().any():
        raise ValueError(f"{path.name} contains missing load_id values.")

    # These signals may be absent in a future input file; preprocessing will
    # impute them using values learned from the corresponding training fold.
    for column in OPTIONAL_NUMERIC_COLUMNS:
        if column not in df:
            df[column] = np.nan

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        bad = int(df["date"].isna().sum())
        raise ValueError(f"{path.name} contains {bad} missing or invalid dates.")

    for column in RAW_NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in RAW_CAT_FEATURES:
        df[column] = df[column].astype("string").str.strip()
        df[column] = df[column].replace("", pd.NA)

    # Investigation found negative weights with plausible positive magnitudes;
    # treat these as sign errors. Missing weights are retained for fold imputation.
    df["weight"] = df["weight"].abs()

    # These are deterministic date features; no dataset statistics are learned.
    df["month"] = df["date"].dt.month.astype(float)
    df["day_of_week"] = df["date"].dt.dayofweek.astype(float)

    if labeled:
        if "posted_rate" not in df:
            raise ValueError(f"{path.name} must contain the target column posted_rate.")
        df["posted_rate"] = pd.to_numeric(df["posted_rate"], errors="coerce")
        invalid_target = df["posted_rate"].isna() | (df["posted_rate"] <= 0)
        if invalid_target.any():
            print(f"Dropping {int(invalid_target.sum())} training rows with missing/nonpositive posted_rate.")
            df = df.loc[~invalid_target].copy()

    invalid_distance = df["distance"].isna() | (df["distance"] <= 0)
    if invalid_distance.any():
        raise ValueError(
            f"{path.name} contains {int(invalid_distance.sum())} rows with missing/nonpositive distance. "
            "Distance is required to define the rate-per-mile target."
        )

    duplicate_ids = int(df["load_id"].duplicated().sum())
    if duplicate_ids:
        raise ValueError(f"{path.name} contains {duplicate_ids} duplicate load_id values.")

    return df.sort_values("date").reset_index(drop=True)


def add_static_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create row-level route, geometry, load, market, and calendar features."""
    out = df.copy()
    out["lane"] = out["pickup"].astype(str) + "__" + out["delivery"].astype(str)

    # Straight-line distance and road-distance ratio (circuity).
    radius_miles = 3958.8
    lat1 = np.radians(out["pickup_lat"].to_numpy(dtype=float))
    lon1 = np.radians(out["pickup_lon"].to_numpy(dtype=float))
    lat2 = np.radians(out["delivery_lat"].to_numpy(dtype=float))
    lon2 = np.radians(out["delivery_lon"].to_numpy(dtype=float))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    hav_a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    )
    hav_a = np.clip(hav_a, 0.0, 1.0)
    haversine = 2.0 * radius_miles * np.arctan2(np.sqrt(hav_a), np.sqrt(1.0 - hav_a))
    out["haversine_miles"] = haversine
    out["circuity"] = out["distance"].to_numpy(dtype=float) / np.maximum(haversine, 1.0)

    # Bearing encoded cyclically so 359 degrees is close to 0 degrees.
    bearing_y = np.sin(dlon) * np.cos(lat2)
    bearing_x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    bearing_rad = np.arctan2(bearing_y, bearing_x)
    out["bearing_sin"] = np.sin(bearing_rad)
    out["bearing_cos"] = np.cos(bearing_rad)

    out["weight_per_mile"] = out["weight"] / out["distance"]
    out["is_heavy_load"] = (out["weight"] >= 42000).astype("int8")
    out["market_x_quote"] = out["market_index"] * out["quote_signal"]

    month_angle = 2.0 * np.pi * out["month"] / 12.0
    dow_angle = 2.0 * np.pi * out["day_of_week"] / 7.0
    out["month_sin"] = np.sin(month_angle)
    out["month_cos"] = np.cos(month_angle)
    out["dow_sin"] = np.sin(dow_angle)
    out["dow_cos"] = np.cos(dow_angle)
    out["is_month_end"] = out["date"].dt.is_month_end.astype("int8")
    # Pandas uses Monday=0; weekend is Saturday/Sunday.
    out["is_weekend"] = out["day_of_week"].isin([5, 6]).astype("int8")
    return out


def fit_fold_preprocessing(
    train_df: pd.DataFrame, other_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit imputers and spatial clusters on train_df, then transform both sets."""
    train = train_df.copy()
    other = other_df.copy()

    # Distance is required and is never imputed. It defines the transformed target.
    for name, frame in [("training", train), ("prediction", other)]:
        if frame["distance"].isna().any() or (frame["distance"] <= 0).any():
            raise ValueError(f"{name} data has missing or nonpositive distance values.")

    for column in MISSING_FLAG_FEATURES:
        train[f"{column}_was_missing"] = train[column].isna().astype("int8")
        other[f"{column}_was_missing"] = other[column].isna().astype("int8")

    # Equipment-specific weight medians, with the training median as fallback.
    weight_global_median = train["weight"].median()
    if pd.isna(weight_global_median):
        weight_global_median = 0.0
    weight_by_equipment = train.groupby("equipment", dropna=False)["weight"].median()
    for frame in (train, other):
        mapped = frame["equipment"].map(weight_by_equipment)
        frame["weight"] = frame["weight"].fillna(mapped).fillna(weight_global_median)

    # Other numeric medians are learned from this training fold only.
    for column in RAW_NUMERIC_FEATURES:
        if column == "distance":
            continue
        median = train[column].median()
        if pd.isna(median):
            median = 0.0
        train[column] = train[column].fillna(median)
        other[column] = other[column].fillna(median)

    # Route and static engineered features use only row-level inputs.
    train = add_static_features(train)
    other = add_static_features(other)

    # Fit spatial zones on training coordinates only; apply those same zones to
    # the fold's validation rows and to future prediction rows.
    coordinates = np.vstack(
        [
            train[["pickup_lat", "pickup_lon"]].to_numpy(),
            train[["delivery_lat", "delivery_lon"]].to_numpy(),
        ]
    )
    unique_coordinates = np.unique(coordinates, axis=0)
    n_clusters = min(N_SPATIAL_CLUSTERS, len(unique_coordinates))
    if n_clusters < 1:
        raise ValueError("No valid coordinates available for spatial clustering.")
    kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10)
    kmeans.fit(coordinates)

    for frame in (train, other):
        frame["orig_cluster"] = kmeans.predict(
            frame[["pickup_lat", "pickup_lon"]].to_numpy()
        )
        frame["dest_cluster"] = kmeans.predict(
            frame[["delivery_lat", "delivery_lon"]].to_numpy()
        )
        frame["cluster_lane"] = (
            frame["orig_cluster"].astype(str) + "__" + frame["dest_cluster"].astype(str)
        )

    # Identical categorical levels in train and prediction data. Unseen values
    # are assigned to the missing bucket rather than given a new arbitrary code.
    for column in CAT_FEATURES:
        train_values = train[column].fillna("__MISSING__").astype(str)
        other_values = other[column].fillna("__MISSING__").astype(str)
        categories = sorted(set(train_values.tolist()) | {"__MISSING__"})
        other_values = other_values.where(other_values.isin(categories), "__MISSING__")
        train[column] = pd.Categorical(train_values, categories=categories)
        other[column] = pd.Categorical(other_values, categories=categories)

    return train[FEATURES], other[FEATURES]


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denominator = np.abs(y_true).sum()
    return float(np.abs(y_true - y_pred).sum() / denominator) if denominator else float("nan")


def rates_from_rate_per_mile(predicted_rpm: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Convert model output to valid positive dollar rates."""
    predictions = np.asarray(predicted_rpm, dtype=float) * np.asarray(distance, dtype=float)
    if not np.isfinite(predictions).all():
        raise ValueError("The model produced non-finite rate predictions.")
    # Freight rates cannot be negative. A $1 floor also satisfies the scorer's
    # positive-rate requirement while only affecting pathological predictions.
    return np.maximum(predictions, 1.0)


def make_model(n_estimators: int = MAX_ESTIMATORS) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=n_estimators,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=30,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        verbosity=-1,
    )


def run_rolling_cv(development: pd.DataFrame) -> tuple[list[int], pd.DataFrame]:
    """Cross-validate by unique dates so a date never straddles a fold."""
    dates = np.array(sorted(development["date"].unique()))
    if len(dates) <= N_SPLITS:
        raise ValueError(
            f"Rolling CV needs more than {N_SPLITS} unique dates; found {len(dates)}."
        )
    splitter = TimeSeriesSplit(n_splits=N_SPLITS)
    best_iterations: list[int] = []
    results: list[dict[str, float | int | str]] = []

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(dates), start=1):
        train_dates = dates[train_idx]
        valid_dates = dates[valid_idx]
        fold_train = development[development["date"].isin(train_dates)].copy()
        fold_valid = development[development["date"].isin(valid_dates)].copy()

        x_train, x_valid = fit_fold_preprocessing(fold_train, fold_valid)
        # Train the model on rate per mile, then convert predictions back to dollars.
        y_train_rpm = (
            fold_train["posted_rate"].to_numpy()
            / fold_train["distance"].to_numpy()
        )
        y_valid_rpm = (
            fold_valid["posted_rate"].to_numpy()
            / fold_valid["distance"].to_numpy()
        )

        model = make_model()
        model.fit(
            x_train,
            y_train_rpm,
            categorical_feature=CAT_FEATURES,
            eval_X=x_valid,
            eval_y=y_valid_rpm,
            eval_metric="l1",
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )

        predicted_rpm = model.predict(x_valid, num_iteration=model.best_iteration_)
        predictions = rates_from_rate_per_mile(
            predicted_rpm, fold_valid["distance"].to_numpy()
        )
        y_valid = fold_valid["posted_rate"].to_numpy()
        best_iteration = int(model.best_iteration_ or model.n_estimators)
        best_iterations.append(best_iteration)
        results.append(
            {
                "fold": fold,
                "train_end": str(pd.Timestamp(train_dates[-1]).date()),
                "valid_start": str(pd.Timestamp(valid_dates[0]).date()),
                "valid_end": str(pd.Timestamp(valid_dates[-1]).date()),
                "mae": mean_absolute_error(y_valid, predictions),
                "wape": wape(y_valid, predictions),
                "best_iteration": best_iteration,
            }
        )

    results_df = pd.DataFrame(results)
    print("\nRolling date-based CV results:")
    print(results_df.to_string(index=False, formatters={"mae": "${:,.2f}".format, "wape": "{:.4f}".format}))
    print(f"Mean CV MAE: ${results_df['mae'].mean():,.2f}")
    print(f"Mean CV WAPE: {results_df['wape'].mean():.4f}")
    cap_hits = sum(iteration >= MAX_ESTIMATORS for iteration in best_iterations)
    if cap_hits:
        print(
            f"Warning: {cap_hits} CV fold(s) reached MAX_ESTIMATORS={MAX_ESTIMATORS}; "
            "consider raising the cap again."
        )
    return best_iterations, results_df


def fit_model(
    train_df: pd.DataFrame, predict_df: pd.DataFrame, n_estimators: int
) -> tuple[lgb.LGBMRegressor, np.ndarray]:
    x_train, x_predict = fit_fold_preprocessing(train_df, predict_df)
    model = make_model(n_estimators=n_estimators)
    y_train_rpm = train_df["posted_rate"].to_numpy() / train_df["distance"].to_numpy()
    model.fit(
        x_train,
        y_train_rpm,
        categorical_feature=CAT_FEATURES,
    )
    predicted_rpm = model.predict(x_predict)
    predictions = rates_from_rate_per_mile(
        predicted_rpm, predict_df["distance"].to_numpy()
    )
    return model, predictions


def make_one_hot_encoder() -> ColumnTransformer:
    """One-hot encode categorical fields for scikit-learn/XGBoost models."""
    numeric_features = [column for column in FEATURES if column not in CAT_FEATURES]
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
            ("numeric", "passthrough", numeric_features),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


def make_extra_trees_model() -> Pipeline:
    """Build ExtraTrees with one-hot encoded categorical fields."""
    regressor = ExtraTreesRegressor(
        n_estimators=EXTRA_TREES_ESTIMATORS,
        min_samples_leaf=5,
        max_features=0.8,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    return Pipeline([("encode", make_one_hot_encoder()), ("regressor", regressor)])


def make_xgboost_model() -> Pipeline:
    if XGBRegressor is None:
        raise ImportError("Install XGBoost with: python -m pip install xgboost")
    regressor = XGBRegressor(
        objective="reg:squarederror",
        eval_metric="mae",
        n_estimators=XGBOOST_ESTIMATORS,
        learning_rate=0.04,
        max_depth=8,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline([("encode", make_one_hot_encoder()), ("regressor", regressor)])


def make_catboost_model() -> CatBoostRegressor:
    if CatBoostRegressor is None:
        raise ImportError("Install CatBoost with: python -m pip install catboost")
    return CatBoostRegressor(
        iterations=CATBOOST_ESTIMATORS,
        depth=8,
        learning_rate=0.04,
        loss_function="MAE",
        random_seed=RANDOM_STATE,
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
    )


def fit_extra_trees_model(
    train_df: pd.DataFrame, predict_df: pd.DataFrame
) -> tuple[Pipeline, np.ndarray]:
    """Fit ExtraTrees on rate per mile and return predictions in dollars."""
    x_train, x_predict = fit_fold_preprocessing(train_df, predict_df)
    y_train_rpm = train_df["posted_rate"].to_numpy() / train_df["distance"].to_numpy()
    model = make_extra_trees_model()
    model.fit(x_train, y_train_rpm)
    predicted_rpm = model.predict(x_predict)
    predictions = rates_from_rate_per_mile(
        predicted_rpm, predict_df["distance"].to_numpy()
    )
    return model, predictions


def catboost_ready(features: pd.DataFrame) -> pd.DataFrame:
    """Convert categorical columns to strings as required by CatBoost."""
    out = features.copy()
    for column in CAT_FEATURES:
        out[column] = out[column].astype("string").fillna("__MISSING__").astype(str)
    return out


def fit_xgboost_model(
    train_df: pd.DataFrame, predict_df: pd.DataFrame
) -> tuple[Pipeline, np.ndarray]:
    x_train, x_predict = fit_fold_preprocessing(train_df, predict_df)
    y_train_rpm = train_df["posted_rate"].to_numpy() / train_df["distance"].to_numpy()
    model = make_xgboost_model()
    model.fit(x_train, y_train_rpm)
    predicted_rpm = model.predict(x_predict)
    predictions = rates_from_rate_per_mile(
        predicted_rpm, predict_df["distance"].to_numpy()
    )
    return model, predictions


def fit_catboost_model(
    train_df: pd.DataFrame, predict_df: pd.DataFrame
) -> tuple[CatBoostRegressor, np.ndarray]:
    x_train, x_predict = fit_fold_preprocessing(train_df, predict_df)
    y_train_rpm = train_df["posted_rate"].to_numpy() / train_df["distance"].to_numpy()
    x_train = catboost_ready(x_train)
    x_predict = catboost_ready(x_predict)
    model = make_catboost_model()
    model.fit(x_train, y_train_rpm, cat_features=CAT_FEATURES)
    predicted_rpm = model.predict(x_predict)
    predictions = rates_from_rate_per_mile(
        predicted_rpm, predict_df["distance"].to_numpy()
    )
    return model, predictions


def fit_candidate_model(
    train_df: pd.DataFrame,
    predict_df: pd.DataFrame,
    model_kind: str,
    lgb_n_estimators: int,
) -> tuple[object, np.ndarray]:
    """Fit the requested candidate and return predictions in dollars."""
    if model_kind == "lightgbm":
        return fit_model(train_df, predict_df, lgb_n_estimators)
    if model_kind == "extra_trees":
        return fit_extra_trees_model(train_df, predict_df)
    if model_kind == "xgboost":
        return fit_xgboost_model(train_df, predict_df)
    if model_kind == "catboost":
        return fit_catboost_model(train_df, predict_df)
    raise ValueError(f"Unknown model kind: {model_kind}")


def run_fixed_model_cv(development: pd.DataFrame, model_kind: str) -> pd.DataFrame:
    """Evaluate a fixed-size candidate on the same expanding date folds."""
    dates = np.array(sorted(development["date"].unique()))
    if len(dates) <= N_SPLITS:
        raise ValueError(
            f"Rolling CV needs more than {N_SPLITS} unique dates; found {len(dates)}."
        )
    splitter = TimeSeriesSplit(n_splits=N_SPLITS)
    results: list[dict[str, float | int | str]] = []

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(dates), start=1):
        train_dates = dates[train_idx]
        valid_dates = dates[valid_idx]
        fold_train = development[development["date"].isin(train_dates)].copy()
        fold_valid = development[development["date"].isin(valid_dates)].copy()

        _, predictions = fit_candidate_model(
            fold_train, fold_valid, model_kind, lgb_n_estimators=MAX_ESTIMATORS
        )
        actual = fold_valid["posted_rate"].to_numpy()
        results.append(
            {
                "fold": fold,
                "train_end": str(pd.Timestamp(train_dates[-1]).date()),
                "valid_start": str(pd.Timestamp(valid_dates[0]).date()),
                "valid_end": str(pd.Timestamp(valid_dates[-1]).date()),
                "mae": mean_absolute_error(actual, predictions),
                "wape": wape(actual, predictions),
            }
        )

    results_df = pd.DataFrame(results)
    print(f"\n{model_kind} rolling date-based CV results:")
    print(results_df.to_string(index=False, formatters={"mae": "${:,.2f}".format, "wape": "{:.4f}".format}))
    print(f"{model_kind} mean CV MAE: ${results_df['mae'].mean():,.2f}")
    print(f"{model_kind} mean CV WAPE: {results_df['wape'].mean():.4f}")
    return results_df


def save_validation_predictions(
    validation_df: pd.DataFrame, predictions: np.ndarray
) -> None:
    predictions = np.asarray(predictions, dtype=float)
    if len(predictions) != len(validation_df):
        raise ValueError("Validation prediction count does not match validation rows.")
    if not np.isfinite(predictions).all() or (predictions <= 0).any():
        raise ValueError("Validation predictions must be finite and positive.")
    predicted = pd.DataFrame(
        {"load_id": validation_df["load_id"].to_numpy(), "predicted_rate": predictions}
    )

    template_path = find_file(
        [
            "data/validation_predictions_template.csv",
            "data/validation-predictions-template.csv",
            "validation_predictions_template.csv",
            "validation-predictions-template.csv",
        ],
        required=False,
    )
    if template_path:
        template = pd.read_csv(template_path)
        if "load_id" not in template:
            raise ValueError("The prediction template must contain load_id.")
        if template["load_id"].isna().any() or template["load_id"].duplicated().any():
            raise ValueError("The prediction template contains missing or duplicate load_id values.")
        missing_ids = set(template["load_id"]) - set(predicted["load_id"])
        extra_ids = set(predicted["load_id"]) - set(template["load_id"])
        if missing_ids or extra_ids:
            raise ValueError(
                "Template IDs do not match validation IDs "
                f"(missing={len(missing_ids)}, extra={len(extra_ids)})."
            )
        output = template[["load_id"]].merge(
            predicted, on="load_id", how="left", validate="one_to_one"
        )
        if output["predicted_rate"].isna().any():
            raise ValueError("Some template load_id values did not receive predictions.")
    else:
        output = predicted

    output[["load_id", "predicted_rate"]].to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved {len(output):,} predictions to: {OUTPUT_PATH}")


def load_december_inputs(path: Path, labeled: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the fixed December rows and derive fields absent from that template.

    Returns (original_template, model_input). Coordinates are recovered from
    the labeled city-coordinate lookup when the December template omits them.
    Missing market signals are left for the training-fitted imputer.
    """
    original = pd.read_csv(path)
    original.columns = original.columns.str.strip()
    frame = original.copy()

    required = ["date", "pickup", "delivery", "distance", "equipment", "weight"]
    missing_required = [column for column in required if column not in frame]
    if missing_required:
        raise ValueError(f"{path.name} is missing required December fields: {missing_required}")

    # Build one city -> coordinates lookup from the labeled data.
    pickup_coords = labeled[["pickup", "pickup_lat", "pickup_lon"]].rename(
        columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
    )
    delivery_coords = labeled[["delivery", "delivery_lat", "delivery_lon"]].rename(
        columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
    )
    city_coords = pd.concat([pickup_coords, delivery_coords], ignore_index=True)
    city_coords = city_coords.dropna(subset=["city", "lat", "lon"])
    city_coords = city_coords.groupby("city")[["lat", "lon"]].median()

    for city_col, lat_col, lon_col in [
        ("pickup", "pickup_lat", "pickup_lon"),
        ("delivery", "delivery_lat", "delivery_lon"),
    ]:
        frame[city_col] = frame[city_col].astype("string").str.strip()
        if lat_col not in frame:
            frame[lat_col] = np.nan
        if lon_col not in frame:
            frame[lon_col] = np.nan
        frame[lat_col] = pd.to_numeric(frame[lat_col], errors="coerce")
        frame[lon_col] = pd.to_numeric(frame[lon_col], errors="coerce")
        frame[lat_col] = frame[lat_col].fillna(frame[city_col].map(city_coords["lat"]))
        frame[lon_col] = frame[lon_col].fillna(frame[city_col].map(city_coords["lon"]))

    unknown_cities = frame.loc[
        frame[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].isna().any(axis=1),
        ["pickup", "delivery"],
    ]
    if not unknown_cities.empty:
        raise ValueError(
            "Could not find coordinates for these December cities:\n"
            f"{unknown_cities.drop_duplicates().to_string(index=False)}"
        )

    for column in OPTIONAL_NUMERIC_COLUMNS:
        if column not in frame:
            frame[column] = np.nan
    for column in RAW_NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].isna().any():
        raise ValueError(f"{path.name} contains missing or invalid dates.")
    frame["weight"] = frame["weight"].abs()
    frame["month"] = frame["date"].dt.month.astype(float)
    frame["day_of_week"] = frame["date"].dt.dayofweek.astype(float)

    for column in RAW_CAT_FEATURES:
        frame[column] = frame[column].astype("string").str.strip().replace("", pd.NA)

    invalid_distance = frame["distance"].isna() | (frame["distance"] <= 0)
    if invalid_distance.any():
        raise ValueError(f"{path.name} contains missing or nonpositive distances.")

    return original, frame


def save_december_predictions(
    original_template: pd.DataFrame, predictions: np.ndarray
) -> None:
    """Write a scorer-ready copy, preserving all supplied December columns."""
    output = original_template.copy()
    if len(output) != len(predictions):
        raise ValueError("December prediction count does not match the input row count.")
    predictions = np.asarray(predictions, dtype=float)
    if not np.isfinite(predictions).all() or (predictions <= 0).any():
        raise ValueError("December predictions must be finite and positive.")
    output["predicted_rate"] = predictions
    output.to_csv(DECEMBER_OUTPUT_PATH, index=False)
    print(f"Saved {len(output):,} December predictions to: {DECEMBER_OUTPUT_PATH}")


def main() -> None:
    train_path = find_file(
        ["data/train_test.csv", "data/train-test.csv", "train_test.csv", "train-test.csv"]
    )
    validation_path = find_file(["data/validation.csv", "validation.csv"])
    december_path = find_file(
        [
            "data/december_chart_inputs.csv",
            "data/december-chart-inputs.csv",
            "december_chart_inputs.csv",
            "december-chart-inputs.csv",
        ],
        required=False,
    )

    labeled = load_and_clean(train_path, labeled=True)
    validation = load_and_clean(validation_path, labeled=False)

    print(f"Labeled rows: {len(labeled):,} | validation rows: {len(validation):,}")
    print(f"Labeled date range: {labeled['date'].min().date()} to {labeled['date'].max().date()}")

    # Reserve Sep-Oct for final diagnostic evaluation. CV uses only Jan-Aug.
    development = labeled[labeled["date"] < HOLDOUT_START].copy()
    holdout = labeled[labeled["date"] >= HOLDOUT_START].copy()
    if development.empty or holdout.empty:
        raise ValueError(
            "Expected labeled data spanning Jan-Aug and Sep-Oct 2025. "
            "Check the input path and HOLDOUT_START."
        )

    print(
        f"Development: {development['date'].min().date()} to {development['date'].max().date()} "
        f"({len(development):,} rows)"
    )
    print(
        f"Holdout: {holdout['date'].min().date()} to {holdout['date'].max().date()} "
        f"({len(holdout):,} rows)"
    )

    best_iterations, lgb_cv = run_rolling_cv(development)
    lgb_n_estimators = max(50, int(np.median(best_iterations)))
    cv_results = {"lightgbm": lgb_cv}
    candidate_kinds = ["extra_trees"]
    if XGBRegressor is not None:
        candidate_kinds.append("xgboost")
    else:
        print("\nXGBoost is not installed; skipping that candidate.")
    if CatBoostRegressor is not None:
        candidate_kinds.append("catboost")
    else:
        print("\nCatBoost is not installed; skipping that candidate.")
    for kind in candidate_kinds:
        if kind != "lightgbm":
            cv_results[kind] = run_fixed_model_cv(development, kind)

    tree_counts = {
        "lightgbm": lgb_n_estimators,
        "extra_trees": EXTRA_TREES_ESTIMATORS,
        "xgboost": XGBOOST_ESTIMATORS,
        "catboost": CATBOOST_ESTIMATORS,
    }
    display_names = {
        "lightgbm": "LightGBM",
        "extra_trees": "ExtraTrees",
        "xgboost": "XGBoost",
        "catboost": "CatBoost",
    }
    comparison = pd.DataFrame(
        [
            {
                "model": display_names[kind],
                "trees": tree_counts[kind],
                "cv_mae": results["mae"].mean(),
                "cv_wape": results["wape"].mean(),
            }
            for kind, results in cv_results.items()
        ]
    ).sort_values("cv_mae").reset_index(drop=True)
    print("\nModel comparison (ranked by rolling-CV MAE; lower is better):")
    print(
        comparison.to_string(
            index=False,
            formatters={
                "cv_mae": "${:,.2f}".format,
                "cv_wape": "{:.4f}".format,
            },
        )
    )

    # Select from Jan-Aug rolling CV only; use Sep-Oct afterward as a diagnostic.
    selected_name = comparison.iloc[0]["model"]
    selected_kind = {value: key for key, value in display_names.items()}[selected_name]
    selected_trees = tree_counts[selected_kind]
    selected_lgb_trees = lgb_n_estimators if selected_kind == "lightgbm" else MAX_ESTIMATORS
    print(
        f"\nSelected by {MODEL_SELECTION_METRIC}: {selected_name} "
        f"({selected_trees} trees/iterations)."
    )

    selected_model, holdout_predictions = fit_candidate_model(
        development, holdout, selected_kind, lgb_n_estimators=selected_lgb_trees
    )
    holdout_actual = holdout["posted_rate"].to_numpy()
    print("Sep-Oct holdout diagnostic for selected model:")
    print(f"MAE:  ${mean_absolute_error(holdout_actual, holdout_predictions):,.2f}")
    print(f"WAPE: {wape(holdout_actual, holdout_predictions):.4f}")

    # Refit the CV-selected model on all labeled dates (Jan-Oct) for both outputs.
    final_model, validation_predictions = fit_candidate_model(
        labeled, validation, selected_kind, lgb_n_estimators=selected_lgb_trees
    )
    print(f"\nFinal output model: {selected_name}")
    save_validation_predictions(validation, validation_predictions)

    if december_path:
        december_original, december = load_december_inputs(december_path, labeled)
        _, december_features = fit_fold_preprocessing(labeled, december)
        if selected_kind == "catboost":
            december_features = catboost_ready(december_features)
        december_rpm = final_model.predict(december_features)
        december_predictions = rates_from_rate_per_mile(
            december_rpm, december["distance"].to_numpy()
        )
        save_december_predictions(december_original, december_predictions)
    else:
        print(
            "\nNo December chart input file found. Add data/december_chart_inputs.csv "
            "to generate december_predictions.csv."
        )


if __name__ == "__main__":
    main()
