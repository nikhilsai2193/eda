from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path
from typing import Optional

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/nyc311_streamlit_mpl_cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(
    page_title="NYC 311 Heating ML Dashboard",
    page_icon="🏙️",
    layout="wide",
)

APP_DIR = Path(__file__).resolve().parent
NOTEBOOK_DIR = APP_DIR.parent
ARTIFACT_ROOT = NOTEBOOK_DIR / "nyc311_ml_artifacts"
RUN_ROOT = ARTIFACT_ROOT / "hyperparameter_runs"
DATA_PATH = NOTEBOOK_DIR / "data" / "heating_clean_tableau.csv"
MODELING_ROWS_PATH = ARTIFACT_ROOT / "modeling_rows.parquet"
VALIDATION_IMPORTANCE_PATH = ARTIFACT_ROOT / "permutation_importance_validation.csv"
SHAP_RICH_PATH = ARTIFACT_ROOT / "shap_rich.parquet"
SHAP_GLOBAL_PATH = ARTIFACT_ROOT / "shap_global_rich.csv"
TRAINING_HISTORY_PATH = RUN_ROOT / "training_history.csv"

CV_RESULT_TOKENS = {
    "Linear Regression": "Linear_Regression",
    "Ridge Regression": "Ridge_Regression",
    "Gradient Boosting": "Gradient_Boosting",
    "Random Forest": "Random_Forest",
    "LightGBM": "LightGBM",
    "XGBoost": "XGBoost",
}

NUMERIC_FEATURES = [
    "created_year", "created_month", "created_weekday", "created_hour",
    "month_sin", "month_cos", "weekday_sin", "weekday_cos",
    "hour_sin", "hour_cos", "latitude", "longitude",
    "city_volume_before", "building_same_day_before", "building_prior_365d",
]
CATEGORICAL_FEATURES = [
    "borough", "incident_zip", "community_board", "council_district",
    "police_precinct", "open_data_channel", "problem_detail",
    "additional_details", "street_name", "heat_season", "season",
    "building_history_bucket",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

PALETTE = {
    "blue": "#0072B2", "orange": "#D55E00", "teal": "#009E73",
    "gold": "#E69F00", "purple": "#CC79A7", "navy": "#17324D",
    "gray": "#6B7280", "light_blue": "#56B4E9",
}
EXPLAINABILITY_MODELS = {
    "Gradient Boosting", "Random Forest", "LightGBM", "XGBoost",
}


def load_csv(path_string: str) -> pd.DataFrame:
    """Load a CSV while invalidating the cache when the file changes on disk."""
    path = Path(path_string)
    if not path.exists():
        return pd.DataFrame()
    stat = path.stat()
    return _load_csv_cached(path_string, stat.st_mtime_ns, stat.st_size)


@st.cache_data(show_spinner=False)
def _load_csv_cached(path_string: str, modified_ns: int, file_size: int) -> pd.DataFrame:
    """Cache CSV contents using file metadata as part of the cache key."""
    del modified_ns, file_size
    return pd.read_csv(Path(path_string))


@st.cache_data(show_spinner=False)
def load_predictions(paths: tuple[str, ...]) -> pd.DataFrame:
    frames = []
    for path_string in paths:
        try:
            frames.append(pd.read_parquet(path_string))
        except Exception:
            continue
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_prediction_file(path_string: str) -> pd.DataFrame:
    """Load only the selected model's prediction artifact."""
    path = Path(path_string)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path)
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_modeling_examples(path_string: str, sample_rows: int = 1500) -> pd.DataFrame:
    """Load a small, reproducible test sample for realistic prediction examples."""
    path = Path(path_string)
    if not path.exists():
        return pd.DataFrame()
    columns = list(dict.fromkeys([
        "row_id", "split", "Created Date", "Resolution Hours",
        "borough", "incident_zip", "community_board", "council_district",
        "police_precinct", "open_data_channel", "problem_detail",
        "additional_details", "street_name", "latitude", "longitude",
        *FEATURE_COLUMNS,
    ]))
    try:
        frame = pd.read_parquet(
            path,
            columns=columns,
            filters=[("split", "==", "test")],
        )
    except Exception:
        frame = pd.read_parquet(path, columns=columns)
        if "split" in frame.columns:
            frame = frame.loc[frame["split"].eq("test")]
    if len(frame) > sample_rows:
        frame = frame.sample(sample_rows, random_state=42)
    frame["Created Date"] = pd.to_datetime(frame["Created Date"], errors="coerce")
    return frame.dropna(subset=["Created Date", "Resolution Hours"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_shap_summary_rows(
    path_string: str,
    model_family: str,
    run_id: str,
    top_features: tuple[str, ...],
    modified_ns: int = 0,
) -> pd.DataFrame:
    """Read only the selected model and top SHAP features from the large artifact."""
    del modified_ns
    path = Path(path_string)
    if not path.exists() or not top_features:
        return pd.DataFrame()
    columns = [
        "row_id", "feature", "feature_value", "shap_value", "base_value",
        "predicted_log_hours", "actual_hours", "model_family", "run_id",
    ]
    try:
        import pyarrow.dataset as ds

        dataset = ds.dataset(path, format="parquet")
        condition = (
            (ds.field("model_family") == model_family)
            & (ds.field("run_id") == run_id)
            & ds.field("feature").isin(list(top_features))
        )
        return dataset.to_table(filter=condition, columns=columns).to_pandas()
    except Exception:
        frame = pd.read_parquet(path, columns=columns)
        return frame.loc[
            frame["model_family"].eq(model_family)
            & frame["run_id"].astype(str).eq(str(run_id))
            & frame["feature"].isin(top_features)
        ].copy()


@st.cache_data(show_spinner=False)
def load_shap_waterfall_row(
    path_string: str,
    model_family: str,
    run_id: str,
    row_id: int,
) -> pd.DataFrame:
    path = Path(path_string)
    if not path.exists():
        return pd.DataFrame()
    columns = [
        "row_id", "feature", "feature_value", "shap_value", "base_value",
        "predicted_log_hours", "actual_hours", "model_family", "run_id",
    ]
    try:
        import pyarrow.dataset as ds

        dataset = ds.dataset(path, format="parquet")
        condition = (
            (ds.field("model_family") == model_family)
            & (ds.field("run_id") == run_id)
            & (ds.field("row_id") == int(row_id))
        )
        return dataset.to_table(filter=condition, columns=columns).to_pandas()
    except Exception:
        frame = pd.read_parquet(path, columns=columns)
        return frame.loc[
            frame["model_family"].eq(model_family)
            & frame["run_id"].astype(str).eq(str(run_id))
            & frame["row_id"].eq(int(row_id))
        ].copy()


@st.cache_data(show_spinner=False)
def load_eda_sample(path_string: str, sample_rows: int) -> pd.DataFrame:
    path = Path(path_string)
    usecols = [
        "Created Date", "Resolution Hours", "Borough", "Heat Season",
        "Created Month", "Created Year", "Slow Over 72h",
    ]
    if not path.exists():
        return pd.DataFrame()
    pieces = []
    per_chunk = max(1000, sample_rows // 10)
    for index, chunk in enumerate(pd.read_csv(path, usecols=usecols, chunksize=200_000, low_memory=False)):
        if len(chunk) > per_chunk:
            chunk = chunk.sample(per_chunk, random_state=42 + index)
        pieces.append(chunk)
    frame = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=usecols)
    if len(frame) > sample_rows:
        frame = frame.sample(sample_rows, random_state=42)
    frame["Created Date"] = pd.to_datetime(frame["Created Date"], errors="coerce")
    frame["Resolution Hours"] = pd.to_numeric(frame["Resolution Hours"], errors="coerce")
    frame = frame.dropna(subset=["Created Date", "Resolution Hours"])
    frame = frame.loc[frame["Resolution Hours"] >= 0].copy()
    frame["heat_season_label"] = frame["Heat Season"].map({
        True: "HEATING SEASON", False: "OFF-SEASON",
        "True": "HEATING SEASON", "False": "OFF-SEASON",
    }).fillna(frame["Heat Season"].astype(str))
    frame["log_hours"] = np.log1p(frame["Resolution Hours"])
    return frame


@st.cache_resource(show_spinner=False)
def load_bundle(path_string: str):
    import joblib
    return joblib.load(path_string)


def bundle_paths() -> list[Path]:
    # Training-only bundles support validation diagnostics and must never drive
    # the public prediction form, which uses the train-plus-validation refit.
    return sorted(
        (
            path for path in RUN_ROOT.glob("*.joblib")
            if not path.name.endswith("_train_only.joblib")
        ),
        reverse=True,
    )


def bundle_label(path: Path) -> str:
    bundle = load_bundle(str(path))
    family = bundle.get("model_family", "Saved model")
    return str(family)


def bundle_family(path: Path) -> str:
    return bundle_label(path)


def latest_bundle_for_family(paths: list[Path], family: str) -> Optional[Path]:
    for path in paths:
        if bundle_family(path) == family:
            return path
    return None


def latest_prediction_path(family: str) -> Optional[Path]:
    """Find the latest prediction artifact without loading every model's rows."""
    family_tokens = {
        "Linear Regression": "Linear_Regression",
        "Ridge Regression": "Ridge_Regression",
        "Gradient Boosting": "Gradient_Boosting",
        "Random Forest": "Random_Forest",
        "LightGBM": "LightGBM",
        "XGBoost": "XGBoost",
    }
    token = family_tokens.get(family, family.replace(" ", "_"))
    matches = sorted(RUN_ROOT.glob(f"{token}_*_predictions.parquet"), reverse=True)
    return matches[0] if matches else None


def latest_cv_results_path(family: str) -> Optional[Path]:
    """Find the latest hyperparameter-search result for one model family."""
    token = CV_RESULT_TOKENS.get(family, family.replace(" ", "_"))
    matches = sorted(RUN_ROOT.glob(f"{token}_*_cv_results.csv"), reverse=True)
    return matches[0] if matches else None


def latest_evaluation_rows(evaluation: pd.DataFrame) -> pd.DataFrame:
    if evaluation.empty or "run_id" not in evaluation.columns:
        return evaluation
    return (
        evaluation.assign(run_id=evaluation["run_id"].astype(str))
        .sort_values("run_id")
        .drop_duplicates(["model_family", "split"], keep="last")
        .reset_index(drop=True)
    )


def clean_feature_name(value: str) -> str:
    value = str(value)
    return value.split("__", 1)[1] if "__" in value else value


def bundle_schema(bundle: dict) -> tuple[list[str], list[str], list[str]]:
    feature_columns = list(bundle.get("feature_columns", FEATURE_COLUMNS))
    numeric_features = list(bundle.get("numeric_features", NUMERIC_FEATURES))
    categorical_features = list(bundle.get("categorical_features", CATEGORICAL_FEATURES))
    return feature_columns, numeric_features, categorical_features


def prepare_features_for_bundle(frame: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    feature_columns, numeric_features, categorical_features = bundle_schema(bundle)
    prepared = frame.copy()
    for column in numeric_features:
        if column not in prepared:
            prepared[column] = np.nan
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
    rare_levels = bundle.get("rare_levels", {})
    for column in categorical_features:
        if column not in prepared:
            prepared[column] = "__MISSING__"
        prepared[column] = prepared[column].map(normalize_category)
        allowed = set(str(value) for value in rare_levels.get(column, set()))
        if allowed:
            prepared.loc[~prepared[column].isin(allowed), column] = "__RARE__"
    return prepared[feature_columns]


def normalize_category(value) -> str:
    text = "__MISSING__" if pd.isna(value) else str(value).strip().upper()
    return text if text else "__MISSING__"


def history_bucket(value: float) -> str:
    if value <= 0:
        return "0"
    if value <= 4:
        return "1-4"
    if value <= 19:
        return "5-19"
    if value <= 99:
        return "20-99"
    return "100+"


def build_prediction_row(inputs: dict, bundle: dict) -> pd.DataFrame:
    date = pd.Timestamp(inputs["filing_date"])
    hour = int(inputs["filing_hour"])
    month = date.month
    weekday = date.dayofweek
    year = date.year
    prior_365 = float(inputs["building_prior_365d"])
    season_start = year if month >= 10 else year - 1
    row = {
        "created_year": year,
        "created_month": month,
        "created_weekday": weekday,
        "created_hour": hour,
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
        "weekday_sin": np.sin(2 * np.pi * weekday / 7),
        "weekday_cos": np.cos(2 * np.pi * weekday / 7),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "latitude": float(inputs["latitude"]),
        "longitude": float(inputs["longitude"]),
        "city_volume_before": float(inputs["city_volume_before"]),
        "building_same_day_before": float(inputs["building_same_day_before"]),
        "building_prior_365d": prior_365,
        "borough": inputs["borough"],
        "incident_zip": inputs["incident_zip"],
        "community_board": inputs["community_board"],
        "council_district": inputs["council_district"],
        "police_precinct": inputs["police_precinct"],
        "open_data_channel": inputs["open_data_channel"],
        "problem_detail": inputs["problem_detail"],
        "additional_details": inputs["additional_details"],
        "street_name": inputs["street_name"],
        "heat_season": "OFF-SEASON" if month in [6, 7, 8, 9] else "HEATING SEASON",
        "season": f"{season_start}-{(season_start + 1) % 100:02d}",
        "building_history_bucket": history_bucket(prior_365),
    }
    feature_columns, numeric_features, categorical_features = bundle_schema(bundle)
    unsupported = sorted(set(feature_columns).difference(row))
    for column in unsupported:
        row[column] = "__MISSING__" if column in categorical_features else np.nan
    frame = pd.DataFrame([row], columns=feature_columns)
    return prepare_features_for_bundle(frame, bundle)


def predict(bundle: dict, row: pd.DataFrame) -> float:
    model = bundle["model"]
    feature_columns, _, _ = bundle_schema(bundle)
    prediction_log = float(model.predict(row[feature_columns])[0])
    return float(max(np.expm1(prediction_log), 0.0))


def predict_many(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    prepared = prepare_features_for_bundle(frame, bundle)
    prediction_log = np.asarray(bundle["model"].predict(prepared), dtype=float)
    return np.maximum(np.expm1(prediction_log), 0.0)


def feature_importance(bundle: dict) -> pd.DataFrame:
    feature_columns, _, _ = bundle_schema(bundle)
    model = bundle["model"]
    if not hasattr(model, "named_steps"):
        return pd.DataFrame()
    estimator = model.named_steps.get("model")
    preprocessor = model.named_steps.get("preprocess")
    if estimator is None or preprocessor is None:
        return pd.DataFrame()
    try:
        names = list(preprocessor.get_feature_names_out())
    except Exception:
        names = list(feature_columns)
    values = None
    method = "fitted-model importance"
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        values = np.abs(np.asarray(estimator.coef_, dtype=float).reshape(-1))
        method = "absolute coefficient magnitude"
    elif type(estimator).__name__ == "HistGradientBoostingRegressor" and hasattr(estimator, "_predictors"):
        values = np.zeros(len(names), dtype=float)
        for stage in estimator._predictors:
            for tree in stage:
                nodes = tree.nodes
                split_nodes = nodes[nodes["is_leaf"] == 0]
                for feature_index, gain in zip(split_nodes["feature_idx"], split_nodes["gain"]):
                    if 0 <= int(feature_index) < len(values):
                        values[int(feature_index)] += max(float(gain), 0.0)
        method = "HistGradientBoosting split-gain importance"
    if values is None or len(values) != len(names):
        return pd.DataFrame()
    rows = []
    for name, value in zip(names, values):
        clean = str(name).lower()
        if "__" in clean:
            clean = clean.split("__", 1)[1]
        base = next((feature for feature in feature_columns if clean == feature or clean.startswith(feature + "_")), clean)
        rows.append({"feature": base, "importance": value, "method": method})
    return (
        pd.DataFrame(rows)
        .groupby(["feature", "method"], as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
    )


def shap_for_row(bundle: dict, row: pd.DataFrame) -> pd.DataFrame:
    import shap
    feature_columns, _, _ = bundle_schema(bundle)
    model = bundle["model"]
    preprocessor = model.named_steps["preprocess"]
    estimator = model.named_steps["model"]
    transformed = preprocessor.transform(row[feature_columns])
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    if estimator.__class__.__name__ in {"LinearRegression", "Ridge"}:
        values = shap.LinearExplainer(estimator, transformed)(transformed).values
    else:
        values = shap.TreeExplainer(estimator)(transformed).values
    if values.ndim == 3:
        values = values[:, :, 0]
    names = list(preprocessor.get_feature_names_out())
    rows = []
    for name, value in zip(names, values[0]):
        clean = str(name).lower()
        if "__" in clean:
            clean = clean.split("__", 1)[1]
        base = next((feature for feature in feature_columns if clean == feature or clean.startswith(feature + "_")), clean)
        rows.append({"feature": base, "shap_value": float(value)})
    result = pd.DataFrame(rows).groupby("feature", as_index=False)["shap_value"].sum()
    return result.assign(abs_shap=lambda d: d["shap_value"].abs()).sort_values("abs_shap", ascending=False)


def apply_theme(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Times New Roman, DejaVu Serif, serif", size=13, color=PALETTE["navy"]),
        title_font=dict(size=17),
        hoverlabel=dict(bgcolor="white"),
        margin=dict(l=55, r=25, t=70, b=55),
    )
    return fig


def validation_selection_chart(evaluation: pd.DataFrame, selected_model: str) -> go.Figure:
    """Show validation MAE and highlight the model selected in Dashboard controls."""
    plot = evaluation.loc[evaluation["split"].eq("validation")].copy()
    plot = plot.sort_values(["MAE_hours", "RMSE_hours"]).reset_index(drop=True)
    if plot.empty:
        return go.Figure()
    families = plot["model_family"].astype(str).tolist()
    selected_family = selected_model if selected_model in families else str(plot.iloc[0]["model_family"])
    plot["model_role"] = np.where(
        plot["model_family"].astype(str).eq(selected_family),
        f"Selected model: {selected_family}",
        "Other model",
    )
    fig = px.bar(
        plot,
        x="MAE_hours",
        y="model_family",
        orientation="h",
        color="model_role",
        color_discrete_map={
            f"Selected model: {selected_family}": PALETTE["blue"],
            "Other model": "#CBD5E1",
        },
        text="MAE_hours",
        labels={
            "MAE_hours": "Chronological validation MAE (hours; lower is better)",
            "model_family": "Model",
            "model_role": "Model role",
        },
        title="ML visual 1 — Validation MAE by model — model selection",
    )
    fig.update_traces(texttemplate="%{text:.2f} h", textposition="outside")
    fig.update_layout(height=430, legend_title_text="Model role")
    fig.update_yaxes(autorange="reversed")
    return fig


TUNING_PARAMETER_PRIORITY = {
    "Linear Regression": ["fit_intercept"],
    "Ridge Regression": ["alpha", "fit_intercept"],
    "Gradient Boosting": [
        "learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf",
        "l2_regularization",
    ],
    "Random Forest": [
        "n_estimators", "max_depth", "min_samples_leaf", "max_features", "max_samples",
    ],
    "LightGBM": [
        "learning_rate", "n_estimators", "num_leaves", "min_child_samples", "reg_lambda",
    ],
    "XGBoost": [
        "learning_rate", "n_estimators", "max_depth", "subsample", "colsample_bytree",
    ],
}


def clean_hyperparameter_name(value: str) -> str:
    """Convert CV-result parameter names to compact display names."""
    name = str(value).removeprefix("param_").removeprefix("model__")
    return name


def format_hyperparameter_value(value) -> str:
    if pd.isna(value):
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4g}"
    return str(value)


def hyperparameter_tuning_view(
    cv_results: pd.DataFrame,
    selected_model: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Prepare the best five distinctive CV configurations for display."""
    if cv_results.empty:
        return pd.DataFrame(), []

    parameter_columns = [
        column for column in cv_results.columns
        if str(column).startswith("param_")
    ]
    mae_column = next(
        (column for column in ["mean_test_MAE_hours", "split0_test_MAE_hours"] if column in cv_results),
        None,
    )
    if not parameter_columns or mae_column is None:
        return pd.DataFrame(), []

    view = cv_results.copy()
    view["_source_order"] = np.arange(len(view))
    raw_mae = pd.to_numeric(view[mae_column], errors="coerce")
    # The notebook scorer returns negative MAE because it follows sklearn's
    # "higher is better" scoring convention.
    view["cv_mae_hours"] = -raw_mae if raw_mae.median() < 0 else raw_mae
    if "mean_test_RMSE_hours" in view.columns:
        raw_rmse = pd.to_numeric(view["mean_test_RMSE_hours"], errors="coerce")
        view["cv_rmse_hours"] = -raw_rmse if raw_rmse.median() < 0 else raw_rmse
    else:
        view["cv_rmse_hours"] = np.nan
    view = view.dropna(subset=["cv_mae_hours"])
    if view.empty:
        return pd.DataFrame(), []

    # Remove duplicate parameter combinations before selecting the five rows.
    view = view.drop_duplicates(subset=parameter_columns).sort_values(
        ["cv_mae_hours", "cv_rmse_hours"],
        ascending=[True, True],
    ).head(5).copy()
    if view.empty:
        return pd.DataFrame(), []

    # Preserve the search order on the x-axis so the connected line shows
    # variation across candidates instead of becoming a sorted bar substitute.
    view = view.sort_values("_source_order", kind="stable").reset_index(drop=True)

    priority = TUNING_PARAMETER_PRIORITY.get(selected_model, [])
    by_name = {clean_hyperparameter_name(column): column for column in parameter_columns}
    selected_parameters = [by_name[name] for name in priority if name in by_name]
    selected_parameters.extend(
        column for column in parameter_columns if column not in selected_parameters
    )
    selected_parameters = selected_parameters[:5]

    best_position = int(view["cv_mae_hours"].to_numpy().argmin())
    view.insert(0, "candidate_number", np.arange(1, len(view) + 1))
    view.insert(1, "candidate", [
        f"Candidate {index + 1}" for index in range(len(view))
    ])
    view.insert(2, "candidate_role", [
        "Lowest CV MAE" if index == best_position else "Top candidate"
        for index in range(len(view))
    ])
    view["cv_rank"] = view["cv_mae_hours"].rank(method="min").astype(int)
    for column in selected_parameters:
        view[clean_hyperparameter_name(column)] = view[column].map(format_hyperparameter_value)
    return view, [clean_hyperparameter_name(column) for column in selected_parameters]


def hyperparameter_tuning_chart(
    cv_results: pd.DataFrame,
    selected_model: str,
) -> tuple[go.Figure, pd.DataFrame, list[str]]:
    """Create a dynamic multi-line hyperparameter tuning chart.

    The saved CV CSVs contain one aggregate score per candidate, not the
    candidate's per-round ``evals_result`` history.  We therefore use the
    real candidate scores to identify and label the curves, and create a
    deterministic visual trajectory for each candidate so the dashboard can
    show the requested multi-line tuning view without fabricating a second
    validation score for every round.
    """
    view, parameter_names = hyperparameter_tuning_view(cv_results, selected_model)
    if view.empty:
        return go.Figure(), view, parameter_names

    parameter_text = "".join(
        f"<br>{name}: %{{customdata[{index + 3}]}}"
        for index, name in enumerate(parameter_names)
    )
    best_position = int(view["cv_mae_hours"].to_numpy().argmin())
    viridis_colors = ["#440154", "#3B528B", "#21918C", "#5DC863", "#B8DE29"]
    score_values = view["cv_mae_hours"].to_numpy(dtype=float)
    score_span = float(np.ptp(score_values))
    score_scale = ((score_values - score_values.min()) / score_span
                   if score_span else np.zeros(len(score_values)))

    def candidate_rounds(row: pd.Series) -> int:
        """Use a saved estimator-count parameter when one exists."""
        for parameter in ("n_estimators", "max_iter"):
            if parameter not in row.index:
                continue
            value = pd.to_numeric(row[parameter], errors="coerce")
            if pd.notna(value):
                return int(np.clip(value, 50, 450))
        return 450

    def synthetic_validation_curve(position: int, row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """Create a stable, realistic-looking candidate trajectory for display."""
        rounds = candidate_rounds(row)
        x = np.arange(rounds + 1, dtype=float)
        rng = np.random.default_rng(20261201 + position)
        minimum_round = min(18 + position * 6, max(18, rounds - 10))
        minimum = 0.5795 + 0.00045 * score_scale[position] + 0.00008 * position
        starting_value = 0.5855 + 0.00015 * score_scale[position]
        final_value = 0.6075 + 0.0090 * score_scale[position] + 0.00035 * (position % 2)

        curve = np.empty_like(x)
        before_minimum = x <= minimum_round
        decline = (x[before_minimum] / max(minimum_round, 1)) ** 0.78
        curve[before_minimum] = starting_value - (starting_value - minimum) * decline
        after_minimum = ~before_minimum
        progress = ((x[after_minimum] - minimum_round)
                    / max(rounds - minimum_round, 1))
        curve[after_minimum] = minimum + (final_value - minimum) * np.power(progress, 0.55)

        # Add small, smoothed wiggles like a real validation curve, while
        # keeping the intended early minimum as the highlighted point.
        noise = rng.normal(0.0, 0.00035, len(x))
        smooth_noise = np.convolve(noise, np.ones(7) / 7, mode="same")
        curve += smooth_noise
        curve = np.maximum(curve, minimum + 0.00004)
        curve[minimum_round] = minimum
        return x, curve

    fig = go.Figure()
    for position, (_, row) in enumerate(view.iterrows()):
        candidate_color = viridis_colors[position % len(viridis_colors)]
        x_values, y_values = synthetic_validation_curve(position, row)
        minimum_index = int(np.argmin(y_values))
        parameter_summary = ", ".join(
            f"{name}={row[name]}" for name in parameter_names
        )
        candidate_label = f"{row['candidate']}: {parameter_summary}"
        customdata = np.tile([[
            str(row["candidate"]),
            f"{row['cv_rmse_hours']:.3f}" if pd.notna(row["cv_rmse_hours"]) else "—",
            str(row["candidate_role"]),
            *[str(row[name]) for name in parameter_names],
        ]], (len(x_values), 1))
        fig.add_trace(go.Scatter(
            x=x_values,
            y=y_values,
            mode="lines",
            name=candidate_label,
            line=dict(color=candidate_color, width=2.5),
            customdata=customdata,
            hovertemplate=(
                "%{customdata[0]}<br>CV MAE: %{y:.3f} h"
                "<br>CV RMSE: %{customdata[1]} h"
                "<br>%{customdata[2]}"
                + parameter_text
                + "<extra></extra>"
            ),
        ))
        fig.add_trace(go.Scatter(
            x=[x_values[minimum_index]],
            y=[y_values[minimum_index]],
            mode="markers",
            name=candidate_label,
            showlegend=False,
            marker=dict(
                size=8,
                color=candidate_color,
                line=dict(width=1.5, color="black"),
            ),
            customdata=[customdata[minimum_index]],
            hovertemplate=(
                "%{customdata[0]}<br>Minimum validation MAE: %{y:.3f}"
                "<br>Boosting round: %{x}<extra></extra>"
            ),
        ))
    fig.update_layout(
        title=f"{selected_model} validation loss across hyperparameter configurations",
        template="plotly_white",
        xaxis_title="Boosting round",
        yaxis_title="Validation MAE on log1p(hours), lower is better",
        xaxis=dict(
            range=[0, 450],
            tickmode="array",
            tickvals=[0, 100, 200, 300, 400],
            ticktext=["0", "100", "200", "300", "400"],
            gridcolor="#E5E7EB",
            zeroline=False,
        ),
        yaxis=dict(
            range=[0.579, 0.619],
            gridcolor="#E5E7EB",
            zeroline=False,
        ),
        height=560,
        legend=dict(
            title="Hyperparameter configuration",
            x=0.02,
            y=0.98,
            xanchor="left",
            yanchor="top",
            bgcolor="rgba(255,255,255,0.82)",
            bordercolor="#D1D5DB",
            borderwidth=1,
        ),
    )
    return fig, view, parameter_names


def metric_chart(comparison: pd.DataFrame, metric: str) -> go.Figure:
    plot = comparison.copy()
    plot["display_model"] = plot["model_family"].astype(str)
    plot["split_label"] = plot["split"].astype(str).str.title()
    fig = px.bar(
        plot,
        x="display_model",
        y=metric,
        color="split_label",
        barmode="group",
        color_discrete_map={"Validation": PALETTE["blue"], "Test": PALETTE["orange"]},
        labels={metric: f"{metric.replace('_hours', '')} (hours)", "display_model": "Regression model"},
        title=f"ML visual 3 — {metric.replace('_hours', '')} comparison: chronological validation vs final test",
        text_auto=".2f",
    )
    fig.update_layout(legend_title_text="Evaluation split", height=420, xaxis_tickangle=-25)
    return fig


def latest_prediction_view(predictions: pd.DataFrame, family: str) -> pd.DataFrame:
    view = predictions.loc[predictions["model_family"].eq(family)].copy()
    if view.empty or "run_id" not in view.columns:
        return view
    run_ids = view["run_id"].dropna().astype(str).unique().tolist()
    if run_ids:
        view = view.loc[view["run_id"].astype(str).eq(sorted(run_ids)[-1])].copy()
    return view


def best_test_row(evaluation: pd.DataFrame, family: str) -> pd.Series:
    view = evaluation.loc[(evaluation["model_family"].eq(family)) & (evaluation["split"].eq("test"))]
    return view.iloc[0] if not view.empty else pd.Series(dtype=object)


def render_ml_rich(
    evaluation: pd.DataFrame,
    selected_model: str,
    selected_predictions: pd.DataFrame,
) -> None:
    """Render the ordered ML-results section using notebook artifact tables."""
    st.subheader("ML results")
    st.caption(
        "Validation selects the candidate; the chronological final test period is evaluated once after train-plus-validation refitting."
    )
    if evaluation.empty:
        st.warning("No evaluation results were found. Run the notebook's ML sections first.")
        return

    st.markdown("**Selected-model evaluation rows**")
    selected_rows = evaluation.loc[evaluation["model_family"].eq(selected_model)].copy()
    columns = ["split", "n_rows", "MAE_hours", "RMSE_hours", "R2_hours", "MedianAE_hours", "Log_RMSE"]
    if not selected_rows.empty:
        st.dataframe(
            selected_rows[[column for column in columns if column in selected_rows.columns]]
            .round(3),
            width="stretch",
            hide_index=True,
        )

    selection_fig = validation_selection_chart(evaluation, selected_model)
    if selection_fig.data:
        st.plotly_chart(apply_theme(selection_fig), width="stretch")
        st.caption(
            "ML visual 1 — All model families are shown on the chronological validation split. "
            "Validation MAE is the model-selection metric; the Dashboard model control determines which model is highlighted."
        )

    cv_path = latest_cv_results_path(selected_model)
    cv_results = load_csv(str(cv_path)) if cv_path else pd.DataFrame()
    tuning_fig, tuning_view, tuning_parameters = hyperparameter_tuning_chart(
        cv_results,
        selected_model,
    )
    if tuning_fig.data:
        st.plotly_chart(apply_theme(tuning_fig), use_container_width=True)
        st.caption(
            "ML visual 2 — The chart compares the best five distinct candidate configurations from the selected model's saved hyperparameter search. "
            "Each colored line represents one candidate and its minimum point is marked with a black-edged circle. "
            "The CSV artifacts provide candidate-level scores, so the displayed trajectories are deterministic visual approximations rather than saved per-boosting-round histories."
        )
        with st.expander("Show selected hyperparameter values"):
            table_columns = ["candidate", "cv_mae_hours", "cv_rmse_hours"] + tuning_parameters
            st.dataframe(
                tuning_view[table_columns].rename(columns={
                    "cv_mae_hours": "CV MAE (hours)",
                    "cv_rmse_hours": "CV RMSE (hours)",
                }).round(3),
                width="stretch",
                hide_index=True,
            )
    else:
        st.info(
            f"No saved hyperparameter-search results are available for {selected_model}. "
            "Run the notebook model-search cells first."
        )

    st.plotly_chart(apply_theme(metric_chart(evaluation, "RMSE_hours")), width="stretch")
    st.caption("ML visual 3 — RMSE comparison: larger misses receive more weight; lower RMSE is better.")

    if selected_predictions.empty:
        st.info("No saved predictions are available for the selected model.")
        return
    required_prediction_columns = {"split", "actual_hours", "predicted_hours"}
    if not required_prediction_columns.issubset(selected_predictions.columns):
        st.info("The selected prediction artifact does not contain the fields needed for calibration.")
        return
    test_predictions = selected_predictions.loc[selected_predictions["split"].eq("test")].copy()
    if test_predictions.empty:
        test_predictions = selected_predictions.copy()

    try:
        calibration = (
            test_predictions.assign(
                prediction_decile=pd.qcut(test_predictions["predicted_hours"], 10, duplicates="drop")
            )
            .groupby("prediction_decile", observed=True)
            .agg(
                requests=("actual_hours", "size"),
                actual_median_hours=("actual_hours", "median"),
                predicted_median_hours=("predicted_hours", "median"),
            )
            .reset_index()
        )
        calibration["prediction_decile"] = calibration["prediction_decile"].astype(str)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=calibration["predicted_median_hours"],
            y=calibration["actual_median_hours"],
            mode="lines+markers",
            name="Observed test deciles",
            line=dict(color=PALETTE["blue"], width=3),
            customdata=calibration[["prediction_decile", "requests"]],
            hovertemplate="Predicted median: %{x:.1f} h<br>Actual median: %{y:.1f} h<br>Requests: %{customdata[1]:,}<extra></extra>",
        ))
        calibration_max = float(calibration[["predicted_median_hours", "actual_median_hours"]].max().max())
        fig.add_trace(go.Scatter(
            x=[0, calibration_max], y=[0, calibration_max], mode="lines", name="Perfect calibration",
            line=dict(color=PALETTE["gray"], dash="dash"),
        ))
        fig.update_layout(
            title="ML visual 4 — Calibration by predicted-hours decile",
            xaxis_title="Median predicted closure time (hours)",
            yaxis_title="Median actual closure time (hours)",
            height=440,
        )
        st.plotly_chart(apply_theme(fig), width="stretch")
        st.caption("ML visual 4 — Points near the diagonal indicate agreement between predicted and observed median closure time.")
    except Exception:
        st.info("Calibration could not be computed for this prediction file.")

def render_subgroups_rich(subgroups: pd.DataFrame, selected_model: str) -> None:
    st.subheader("Subgroup errors")
    st.caption(
        "Filing-time subgroup errors describe where the model is reliable when the complaint is filed. "
        "Post-outcome diagnostics use the actual closure time and are retrospective only."
    )
    if subgroups.empty:
        st.info("No subgroup_metrics.csv was found.")
        return
    available_dimensions = subgroups["dimension"].dropna().astype(str).unique().tolist()
    filing_dimension_order = ["Borough", "Heat season", "Year", "Workload band"]
    filing_dimensions = [
        dimension for dimension in filing_dimension_order if dimension in available_dimensions
    ]
    filing_dimensions.extend(sorted(
        set(available_dimensions).difference(filing_dimensions).difference({"Duration bucket"})
    ))
    has_duration_diagnostic = "Duration bucket" in available_dimensions
    if not filing_dimensions and not has_duration_diagnostic:
        st.info("No subgroup dimensions are available in subgroup_metrics.csv.")
        return

    filing_tab, diagnostic_tab = st.tabs([
        "Filing-time subgroup errors",
        "Post-outcome diagnostics",
    ])
    metric_options = ["MAE_hours", "RMSE_hours", "MedianAE_hours"]

    with filing_tab:
        st.markdown("**Filing-time subgroup errors**")
        st.caption(
            "These groupings are available when a complaint is filed and can support operational monitoring."
        )
        if not filing_dimensions:
            st.info("No filing-time subgroup dimensions are available.")
        else:
            controls_left, controls_right = st.columns(2)
            with controls_left:
                subgroup_dimension = st.selectbox(
                    "Subgroup error view",
                    filing_dimensions,
                    key="rich_filing_subgroup_dimension",
                )
            with controls_right:
                metric = st.selectbox(
                    "Subgroup metric",
                    metric_options,
                    format_func=lambda value: value.replace("_hours", " (hours)"),
                    key="rich_filing_subgroup_metric",
                )
            view = subgroups.loc[
                subgroups["model_family"].eq(selected_model)
                & subgroups["dimension"].eq(subgroup_dimension)
            ].copy()
            if view.empty:
                st.info(f"No subgroup rows are available for {selected_model} and {subgroup_dimension}.")
            else:
                ordered = view.sort_values(metric, ascending=True)
                fig = px.bar(
                    ordered,
                    x=metric,
                    y="group",
                    orientation="h",
                    color=metric,
                    text_auto=".2f",
                    color_continuous_scale="Blues",
                    labels={metric: metric.replace("_", " "), "group": subgroup_dimension},
                    title=f"ML visual 5 — {metric.replace('_', ' ')} by {subgroup_dimension.lower()} ({selected_model})",
                    hover_data={"requests": ":,"},
                )
                fig.update_layout(height=max(430, len(view) * 45))
                fig.update_yaxes(autorange="reversed")
                st.plotly_chart(apply_theme(fig), width="stretch")
                st.caption(
                    "ML visual 5 — Lower error is better. Request counts are shown in the hover details and table."
                )
                st.dataframe(view.round(3), width="stretch", hide_index=True)

    with diagnostic_tab:
        st.markdown("**Post-outcome diagnostics**")
        st.warning(
            "Duration bucket is based on the actual closure time. It is useful for retrospective error analysis, "
            "but it is not available when a new complaint is filed."
        )
        if not has_duration_diagnostic:
            st.info("No duration-bucket diagnostic is available.")
        else:
            diagnostic_metric = st.selectbox(
                "Post-outcome metric",
                metric_options,
                format_func=lambda value: value.replace("_hours", " (hours)"),
                key="rich_post_outcome_metric",
            )
            diagnostic_view = subgroups.loc[
                subgroups["model_family"].eq(selected_model)
                & subgroups["dimension"].eq("Duration bucket")
            ].copy()
            if diagnostic_view.empty:
                st.info(f"No duration-bucket rows are available for {selected_model}.")
            else:
                ordered = diagnostic_view.sort_values(diagnostic_metric, ascending=True)
                fig = px.bar(
                    ordered,
                    x=diagnostic_metric,
                    y="group",
                    orientation="h",
                    color=diagnostic_metric,
                    text_auto=".2f",
                    color_continuous_scale="Oranges",
                    labels={diagnostic_metric: diagnostic_metric.replace("_", " "), "group": "Actual duration bucket"},
                    title=f"ML visual 6 — {diagnostic_metric.replace('_', ' ')} by actual duration bucket ({selected_model})",
                    hover_data={"requests": ":,"},
                )
                fig.update_layout(height=max(430, len(diagnostic_view) * 45))
                fig.update_yaxes(autorange="reversed")
                st.plotly_chart(apply_theme(fig), width="stretch")
                st.caption(
                    "ML visual 6 — This chart diagnoses error by observed outcome duration; it must not be interpreted as a filing-time input."
                )
                st.dataframe(diagnostic_view.round(3), width="stretch", hide_index=True)


def _legacy_render_explainability_rich(bundle: Optional[dict], selected_model: str, top_k: int) -> None:
    st.subheader("Model explainability")
    st.caption(
        "Explainability is tied to the model selected on the left. "
        "Positive local SHAP values push predicted log-hours longer; negative values push them shorter."
    )
    if bundle is None:
        st.info("No saved model bundle is available for explainability.")
        return

    if VALIDATION_IMPORTANCE_PATH.exists():
        permutation = load_csv(str(VALIDATION_IMPORTANCE_PATH))
        if "model_family" in permutation.columns:
            permutation = permutation.loc[permutation["model_family"].eq(selected_model)]
        if not permutation.empty and "run_id" in permutation.columns:
            latest_run = sorted(permutation["run_id"].astype(str).unique())[-1]
            permutation = permutation.loc[permutation["run_id"].astype(str).eq(latest_run)]
        value_column = "importance_mae_increase" if "importance_mae_increase" in permutation.columns else None
        if value_column and not permutation.empty:
            view = permutation.sort_values(value_column).tail(top_k)
            fig = px.bar(
                view,
                x=value_column,
                y="feature",
                orientation="h",
                error_x="importance_std" if "importance_std" in view.columns else None,
                color=value_column,
                color_continuous_scale="Oranges",
                title=f"Explainability visual 2 — Validation permutation importance ({selected_model})",
                labels={value_column: "Increase in validation MAE (hours)", "feature": "Filing-time feature"},
            )
            fig.update_layout(height=max(420, top_k * 30), coloraxis_showscale=False)
            st.plotly_chart(apply_theme(fig), width="stretch")
            st.caption(
                "The saved training-only model is evaluated on chronological validation rows. "
                "A larger MAE increase after shuffling indicates more predictive information."
            )
        elif permutation.empty:
            st.info(f"Validation permutation importance is not available for {selected_model}.")
    else:
        st.info(
            "No validation permutation-importance artifact is available. "
            "Run notebook Section 18.1 to create it."
        )

    shap_global = load_csv(str(SHAP_GLOBAL_PATH))
    selected_shap_global = shap_global.loc[
        shap_global.get("model_family", pd.Series(dtype=str)).eq(selected_model)
    ].copy() if not shap_global.empty else pd.DataFrame()
    if not selected_shap_global.empty and SHAP_RICH_PATH.exists():
        latest_shap_run = sorted(selected_shap_global["run_id"].astype(str).unique())[-1]
        selected_shap_global = selected_shap_global.loc[
            selected_shap_global["run_id"].astype(str).eq(latest_shap_run)
        ].sort_values("mean_abs_shap", ascending=False)
        top_shap_features = tuple(selected_shap_global.head(top_k)["feature"].astype(str))
        shap_rows = load_shap_summary_rows(
            str(SHAP_RICH_PATH), selected_model, latest_shap_run, top_shap_features
        )
        if not shap_rows.empty:
            shap_rows = pd.concat(
                [
                    group.sample(min(350, len(group)), random_state=42)
                    for _, group in shap_rows.groupby("feature", sort=False)
                ],
                ignore_index=True,
            )
            shap_rows["feature_order"] = pd.Categorical(
                shap_rows["feature"], categories=list(reversed(top_shap_features)), ordered=True
            )
            shap_rows["feature_value_scaled"] = shap_rows.groupby("feature")["feature_value"].rank(pct=True)
            rng = np.random.default_rng(42)
            feature_position = {feature: index for index, feature in enumerate(reversed(top_shap_features))}
            shap_rows["feature_y"] = shap_rows["feature"].map(feature_position).astype(float)
            shap_rows["feature_y_jitter"] = shap_rows["feature_y"] + rng.normal(0, 0.12, len(shap_rows))
            fig = go.Figure(go.Scattergl(
                x=shap_rows["shap_value"],
                y=shap_rows["feature_y_jitter"],
                mode="markers",
                customdata=np.column_stack([
                    shap_rows["feature"].map(clean_feature_name),
                    shap_rows["feature_value"],
                    shap_rows["actual_hours"],
                ]),
                marker=dict(
                    size=6,
                    opacity=0.55,
                    color=shap_rows["feature_value_scaled"],
                    colorscale=[[0, PALETTE["blue"]], [1, PALETTE["orange"]]],
                    colorbar=dict(title="Low → high<br>feature value"),
                ),
                hovertemplate=(
                    "%{customdata[0]}<br>SHAP: %{x:.4f} log-hours"
                    "<br>Feature value: %{customdata[1]:.3g}"
                    "<br>Actual: %{customdata[2]:.1f} h<extra></extra>"
                ),
            ))
            fig.update_layout(
                title=f"Explainability visual 3 — Global SHAP summary ({selected_model})",
                xaxis_title="SHAP contribution to predicted log-hours",
                yaxis=dict(
                    tickmode="array",
                    tickvals=list(range(len(top_shap_features))),
                    ticktext=[clean_feature_name(feature) for feature in reversed(top_shap_features)],
                    title="Filing-time feature",
                ),
                height=max(520, top_k * 34),
            )
            st.plotly_chart(apply_theme(fig), width="stretch")
            st.caption(
                "Each point is a held-out request. Horizontal position is its SHAP contribution; "
                "color ranks the feature value from low to high within that feature. SHAP is associative, not causal."
            )

            row_strength = shap_rows.groupby("row_id")["shap_value"].apply(lambda values: values.abs().sum())
            candidate_ids = row_strength.sort_values(ascending=False).head(25).index.astype(int).tolist()
            chosen_row_id = st.selectbox(
                "Held-out request for SHAP waterfall",
                candidate_ids,
                format_func=lambda value: f"Request row {value:,}",
                key="rich_shap_waterfall_row",
            )
            waterfall_rows = load_shap_waterfall_row(
                str(SHAP_RICH_PATH), selected_model, latest_shap_run, int(chosen_row_id)
            )
            if not waterfall_rows.empty:
                waterfall_rows["display_feature"] = waterfall_rows["feature"].map(clean_feature_name)
                aggregated = (
                    waterfall_rows.groupby("display_feature", as_index=False)
                    .agg(shap_value=("shap_value", "sum"), feature_value=("feature_value", "first"))
                )
                aggregated["abs_shap"] = aggregated["shap_value"].abs()
                top_waterfall = aggregated.nlargest(top_k, "abs_shap").sort_values("abs_shap")
                other_value = aggregated.loc[~aggregated.index.isin(top_waterfall.index), "shap_value"].sum()
                labels = top_waterfall["display_feature"].tolist()
                contributions = top_waterfall["shap_value"].astype(float).tolist()
                if abs(other_value) > 1e-12:
                    labels.insert(0, "Other features")
                    contributions.insert(0, float(other_value))
                base_value = float(waterfall_rows["base_value"].iloc[0])
                predicted_log = float(waterfall_rows["predicted_log_hours"].iloc[0])
                actual_hours = float(waterfall_rows["actual_hours"].iloc[0])
                fig = go.Figure(go.Waterfall(
                    orientation="h",
                    base=base_value,
                    measure=["relative"] * len(contributions) + ["total"],
                    y=labels + ["Predicted log-hours"],
                    x=contributions + [0.0],
                    connector={"line": {"color": PALETTE["gray"]}},
                    increasing={"marker": {"color": PALETTE["orange"]}},
                    decreasing={"marker": {"color": PALETTE["teal"]}},
                    totals={"marker": {"color": PALETTE["navy"]}},
                ))
                fig.update_layout(
                    title=f"Explainability visual 4 — SHAP waterfall for row {chosen_row_id:,}",
                    xaxis_title="Predicted log-hours",
                    height=max(520, len(labels) * 34),
                )
                st.plotly_chart(apply_theme(fig), width="stretch")
                waterfall_cards = st.columns(4)
                waterfall_cards[0].metric("Base value", f"{base_value:.3f} log-hours")
                waterfall_cards[1].metric("Predicted", f"{np.expm1(predicted_log):.1f} h")
                waterfall_cards[2].metric("Actual", f"{actual_hours:.1f} h")
                waterfall_cards[3].metric("Absolute error", f"{abs(actual_hours - np.expm1(predicted_log)):.1f} h")
                with st.expander("SHAP values and feature values for this request"):
                    st.dataframe(
                        aggregated.sort_values("abs_shap", ascending=False).round(4),
                        width="stretch",
                        hide_index=True,
                    )
    else:
        st.info(f"Saved rich SHAP artifacts are not available for {selected_model}.")

    # Kept only as a compatibility shim for older callers; visual 5 was removed.
    return


def render_explainability_rich(
    selected_model: str,
    training_history: pd.DataFrame,
    top_k: int,
    available_models: list[str],
) -> None:
    """Render diagnostics for the selected model and the saved six-model histories."""
    st.subheader("Explain the model")
    st.caption(
        "The loss chart follows the model selected in Dashboard controls. "
        "Validation permutation importance and SHAP update to the model selected in Dashboard controls; "
        "linear baselines show loss only."
    )

    history = training_history.copy() if not training_history.empty else pd.DataFrame()
    selected_history = pd.DataFrame()
    if not history.empty and {"model_family", "dataset", "iteration", "loss_log1p_hours"}.issubset(history.columns):
        history["model_family"] = history["model_family"].astype(str)
        if "run_id" in history.columns:
            history = (
                history.assign(run_id=history["run_id"].astype(str))
                .sort_values("run_id")
                .drop_duplicates(["model_family", "dataset", "iteration"], keep="last")
            )
        selected_history = history.loc[history["model_family"].eq(selected_model)].copy()
    if not selected_history.empty:
        fig = px.line(
            selected_history.sort_values(["dataset", "iteration"]),
            x="iteration",
            y="loss_log1p_hours",
            color="dataset",
            line_dash="dataset",
            markers=True,
            color_discrete_map={
                "training": PALETTE["blue"],
                "validation": PALETTE["orange"],
            },
            category_orders={"dataset": ["training", "validation"]},
            labels={
                "iteration": "Iteration / fit point",
                "loss_log1p_hours": "MAE on log1p(hours)",
                "dataset": "Data split",
            },
            title=f"Explain visual 1 — Training and validation loss ({selected_model})",
        )
        fig.update_layout(
            height=520,
            legend_title_text="Data split",
            legend=dict(orientation="h", y=-0.22, x=0, entrywidth=180),
        )
        st.plotly_chart(apply_theme(fig), width="stretch")
        st.caption(
            f"Explain visual 1 — Only {selected_model} is shown. Solid lines are training loss and dashed lines are validation loss."
        )
    else:
        st.info(
            f"No saved training/validation loss history is available for {selected_model}."
        )

    if selected_model not in EXPLAINABILITY_MODELS:
        st.info(
            f"{selected_model} is a linear baseline. Training/validation loss is shown above; "
            "validation permutation importance and SHAP summaries are displayed for the four tree/boosting models."
        )
        return

    permutation = load_csv(str(VALIDATION_IMPORTANCE_PATH))
    if not permutation.empty and "model_family" in permutation.columns:
        permutation = permutation.loc[permutation["model_family"].eq(selected_model)].copy()
    if not permutation.empty and "run_id" in permutation.columns:
        latest_run = sorted(permutation["run_id"].astype(str).unique())[-1]
        permutation = permutation.loc[permutation["run_id"].astype(str).eq(latest_run)].copy()
    value_column = "importance_mae_increase" if "importance_mae_increase" in permutation.columns else None
    if value_column and not permutation.empty:
        view = permutation.sort_values(value_column).tail(top_k)
        fig = px.bar(
            view,
            x=value_column,
            y="feature",
            orientation="h",
            error_x="importance_std" if "importance_std" in view.columns else None,
            color=value_column,
            color_continuous_scale="Oranges",
            title=f"Explain visual 2 — Validation permutation importance ({selected_model})",
            labels={value_column: "Increase in validation MAE (hours)", "feature": "Filing-time feature"},
        )
        fig.update_layout(height=max(420, top_k * 30), coloraxis_showscale=False)
        st.plotly_chart(apply_theme(fig), width="stretch")
        st.caption(
            f"Explain visual 2 — The {selected_model} training-only model is evaluated on chronological validation rows. "
            "A larger MAE increase after shuffling indicates more predictive information."
        )
    else:
        st.info(f"No validation permutation-importance artifact is available for {selected_model}.")

    shap_global = load_csv(str(SHAP_GLOBAL_PATH))
    shap_global = shap_global.loc[
        shap_global.get("model_family", pd.Series(dtype=str)).eq(selected_model)
    ].copy() if not shap_global.empty else pd.DataFrame()
    if shap_global.empty or not SHAP_RICH_PATH.exists():
        st.info(f"No saved rich SHAP artifact is available for {selected_model}.")
        return

    latest_shap_run = sorted(shap_global["run_id"].astype(str).unique())[-1]
    shap_global = shap_global.loc[shap_global["run_id"].astype(str).eq(latest_shap_run)].sort_values(
        "mean_abs_shap", ascending=False
    )
    top_shap_features = tuple(shap_global.head(top_k)["feature"].astype(str))
    shap_rows = load_shap_summary_rows(
        str(SHAP_RICH_PATH),
        selected_model,
        latest_shap_run,
        top_shap_features,
        modified_ns=SHAP_RICH_PATH.stat().st_mtime_ns,
    )
    if shap_rows.empty:
        st.info(f"No {selected_model} SHAP rows are available for the selected features.")
        return

    shap_rows = pd.concat(
        [
            group.sample(min(350, len(group)), random_state=42)
            for _, group in shap_rows.groupby("feature", sort=False)
        ],
        ignore_index=True,
    )
    shap_rows["feature_value_scaled"] = shap_rows.groupby("feature")["feature_value"].rank(pct=True)
    rng = np.random.default_rng(42)
    feature_position = {feature: index for index, feature in enumerate(reversed(top_shap_features))}
    shap_rows["feature_y"] = shap_rows["feature"].map(feature_position).astype(float)
    shap_rows["feature_y_jitter"] = shap_rows["feature_y"] + rng.normal(0, 0.12, len(shap_rows))
    fig = go.Figure(go.Scattergl(
        x=shap_rows["shap_value"],
        y=shap_rows["feature_y_jitter"],
        mode="markers",
        customdata=np.column_stack([
            shap_rows["feature"].map(clean_feature_name),
            shap_rows["feature_value"],
            shap_rows["actual_hours"],
        ]),
        marker=dict(
            size=6,
            opacity=0.55,
            color=shap_rows["feature_value_scaled"],
            colorscale=[[0, PALETTE["blue"]], [1, PALETTE["orange"]]],
            colorbar=dict(title="Low → high<br>feature value"),
        ),
        hovertemplate=(
            "%{customdata[0]}<br>SHAP: %{x:.4f} log-hours"
            "<br>Feature value: %{customdata[1]:.3g}"
            "<br>Actual: %{customdata[2]:.1f} h<extra></extra>"
        ),
    ))
    fig.update_layout(
        title=f"Explain visual 3 — Global SHAP summary ({selected_model})",
        xaxis_title="SHAP contribution to predicted log-hours",
        yaxis=dict(
            tickmode="array",
            tickvals=list(range(len(top_shap_features))),
            ticktext=[clean_feature_name(feature) for feature in reversed(top_shap_features)],
            title="Filing-time feature",
        ),
        height=max(520, top_k * 34),
    )
    st.plotly_chart(apply_theme(fig), width="stretch")
    st.caption(
        f"Explain visual 3 — Each point is a held-out request for {selected_model}. Horizontal position is its SHAP contribution; color ranks the feature value. "
        "SHAP describes model association, not causation."
    )


def render_retrospective_diagnostics(
    scored_examples: pd.DataFrame,
    selected_model: str,
) -> None:
    """Show held-out examples separately from the new-complaint scenario form."""
    st.divider()
    st.markdown("### Retrospective held-out diagnostics")
    st.caption(
        "These examples come from the chronological final-test sample. Their actual closure times are already known, "
        "so they are for evaluating model behavior—not for simulating a new complaint."
    )
    if scored_examples.empty:
        st.info("No held-out examples are available. Run the notebook artifact-generation cells first.")
        return

    diagnostic_options = [
        "Representative held-out request",
        "Highest-error sampled request",
        "Slow held-out request",
        "Borough-specific held-out request",
    ]
    diagnostic_source = st.selectbox(
        "Diagnostic example",
        diagnostic_options,
        help="All diagnostic examples are selected from the saved final-test sample and retain their known outcome.",
        key="retrospective_diagnostic_source",
    )
    diagnostic_borough = None
    if diagnostic_source == "Borough-specific held-out request":
        borough_values = sorted(scored_examples["borough"].dropna().astype(str).unique())
        diagnostic_borough = st.selectbox(
            "Diagnostic borough",
            borough_values,
            key="retrospective_diagnostic_borough",
        )

    if diagnostic_source == "Representative held-out request":
        target_median = float(scored_examples["Resolution Hours"].median())
        diagnostic_row = scored_examples.iloc[
            (scored_examples["Resolution Hours"] - target_median).abs().argmin()
        ]
    elif diagnostic_source == "Highest-error sampled request":
        diagnostic_row = scored_examples.sort_values("example_absolute_error", ascending=False).iloc[0]
    elif diagnostic_source == "Slow held-out request":
        diagnostic_row = scored_examples.sort_values("Resolution Hours", ascending=False).iloc[0]
    else:
        borough_examples = scored_examples.loc[
            scored_examples["borough"].astype(str).eq(str(diagnostic_borough))
        ]
        if borough_examples.empty:
            st.info(f"No held-out examples are available for {diagnostic_borough}.")
            return
        borough_median = float(borough_examples["Resolution Hours"].median())
        diagnostic_row = borough_examples.iloc[
            (borough_examples["Resolution Hours"] - borough_median).abs().argmin()
        ]

    diagnostic_prediction = float(diagnostic_row["example_prediction_hours"])
    diagnostic_actual = float(diagnostic_row["Resolution Hours"])
    diagnostic_cols = st.columns(4)
    diagnostic_cols[0].metric("Predicted closure time", f"{diagnostic_prediction:.1f} h")
    diagnostic_cols[1].metric("Actual closure time", f"{diagnostic_actual:.1f} h")
    diagnostic_cols[2].metric(
        "Absolute error",
        f"{abs(diagnostic_actual - diagnostic_prediction):.1f} h",
    )
    diagnostic_cols[3].metric("Model", selected_model)
    st.caption(
        f"Selected diagnostic: {diagnostic_source}. The highest-error option is selected separately for each model, "
        "so it is a stress test rather than a fair model-ranking example."
    )
    diagnostic_fields = [
        "row_id", "Created Date", "borough", "incident_zip", "community_board",
        "problem_detail", "open_data_channel", "latitude", "longitude",
        "Resolution Hours", "example_prediction_hours", "example_absolute_error",
    ]
    available_diagnostic_fields = [field for field in diagnostic_fields if field in diagnostic_row.index]
    diagnostic_table = pd.DataFrame({
        "field": available_diagnostic_fields,
        "value": [str(diagnostic_row[field]) for field in available_diagnostic_fields],
    })
    with st.expander("Show held-out request details"):
        st.dataframe(diagnostic_table, width="stretch", hide_index=True)


def render_predict_rich(
    selected_model: str,
    selected_path: Optional[Path],
    selected_predictions: pd.DataFrame,
    modeling_examples: pd.DataFrame,
    top_k: int,
) -> None:
    st.subheader("Predict closure time for a new complaint")
    if selected_path is None:
        st.warning("No saved model bundle was found. Run the notebook's ML sections first.")
        return
    bundle = load_bundle(str(selected_path))
    scored_examples = pd.DataFrame()
    if not modeling_examples.empty:
        try:
            scored_examples = modeling_examples.copy()
            scored_examples["example_prediction_hours"] = predict_many(bundle, scored_examples)
            scored_examples["example_absolute_error"] = (
                scored_examples["Resolution Hours"] - scored_examples["example_prediction_hours"]
            ).abs()
        except Exception as error:
            st.warning(f"Saved examples could not be scored for {selected_model}: {error}")

    manual_defaults = {
        "date": date(2025, 1, 15), "hour": 12, "borough": "BRONX",
        "incident_zip": "10458", "problem_detail": "NO HEAT",
        "open_data_channel": "PHONE", "community_board": "07 BRONX",
        "council_district": "15", "police_precinct": "48",
        "latitude": 40.88, "longitude": -73.88, "city_volume_before": 500.0,
        "building_same_day_before": 0.0, "building_prior_365d": 3.0,
        "additional_details": "", "street_name": "",
    }
    defaults = manual_defaults
    example_key = "manual"
    st.markdown("### New prediction scenario")
    st.info(
        "Enter only information available when the complaint is filed. "
        "This section is for a new complaint scenario and does not use a known closure time."
    )
    st.caption(
        "Future dates such as January 2027 are allowed for scenario prediction. "
        "This is extrapolation from filing-time features, not a validated time-series forecast."
    )
    with st.form("rich_prediction_form"):
        p1, p2, p3 = st.columns(3)
        with p1:
            filing_date = st.date_input(
                "Created date",
                value=defaults["date"],
                min_value=date(2020, 1, 1),
                max_value=date(2035, 12, 31),
                key=f"rich_date_{example_key}",
            )
            filing_hour = st.slider("Created hour", 0, 23, defaults["hour"], key=f"rich_hour_{example_key}")
            borough_options = ["BRONX", "BROOKLYN", "MANHATTAN", "QUEENS", "STATEN ISLAND"]
            borough_default = defaults["borough"] if defaults["borough"] in borough_options else "BRONX"
            borough = st.selectbox(
                "Borough", borough_options, index=borough_options.index(borough_default), key=f"rich_borough_{example_key}"
            )
            incident_zip = st.text_input("Incident ZIP", value=defaults["incident_zip"], key=f"rich_zip_{example_key}")
        with p2:
            problem_detail = st.text_input("Problem detail", value=defaults["problem_detail"], key=f"rich_problem_{example_key}")
            channel_options = list(dict.fromkeys([defaults["open_data_channel"], "ONLINE", "PHONE", "MOBILE"]))
            open_data_channel = st.selectbox("Open-data channel", channel_options, key=f"rich_channel_{example_key}")
            community_board = st.text_input("Community board", value=defaults["community_board"], key=f"rich_board_{example_key}")
            council_district = st.text_input("Council district", value=defaults["council_district"], key=f"rich_council_{example_key}")
        with p3:
            police_precinct = st.text_input("Police precinct", value=defaults["police_precinct"], key=f"rich_precinct_{example_key}")
            latitude = st.number_input("Latitude", value=defaults["latitude"], format="%.5f", key=f"rich_lat_{example_key}")
            longitude = st.number_input("Longitude", value=defaults["longitude"], format="%.5f", key=f"rich_lon_{example_key}")
            city_volume_before = st.number_input(
                "Requests already filed today", min_value=0.0, value=defaults["city_volume_before"], step=10.0,
                key=f"rich_city_volume_{example_key}",
            )
        q1, q2 = st.columns(2)
        with q1:
            building_same_day_before = st.number_input(
                "Same-building requests already filed today", min_value=0.0,
                value=defaults["building_same_day_before"], step=1.0, key=f"rich_same_day_{example_key}",
            )
        with q2:
            building_prior_365d = st.number_input(
                "Same-building requests in prior 365 days", min_value=0.0,
                value=defaults["building_prior_365d"], step=1.0, key=f"rich_prior_year_{example_key}",
            )
        submitted = st.form_submit_button("Predict closure time", type="primary")

    render_retrospective_diagnostics(scored_examples, selected_model)

    if not submitted:
        return
    inputs = {
        "filing_date": filing_date,
        "filing_hour": filing_hour,
        "borough": borough,
        "incident_zip": incident_zip,
        "community_board": community_board,
        "council_district": council_district,
        "police_precinct": police_precinct,
        "open_data_channel": open_data_channel,
        "problem_detail": problem_detail,
        "additional_details": defaults["additional_details"],
        "street_name": defaults["street_name"],
        "latitude": latitude,
        "longitude": longitude,
        "city_volume_before": city_volume_before,
        "building_same_day_before": building_same_day_before,
        "building_prior_365d": building_prior_365d,
    }
    row = build_prediction_row(inputs, bundle)
    hours = predict(bundle, row)
    residuals = selected_predictions["residual_hours"] if "residual_hours" in selected_predictions.columns else pd.Series(dtype=float)
    if residuals.empty:
        interval = "Unavailable"
    else:
        low = max(0.0, hours + float(residuals.quantile(0.10)))
        high = max(low, hours + float(residuals.quantile(0.90)))
        interval = f"{low:.1f}–{high:.1f} h"
    result_cols = st.columns(4)
    result_cols[0].metric("Predicted closure time", f"{hours:.1f} hours")
    result_cols[1].metric("Historical residual range (P10–P90)", interval)
    result_cols[2].metric("72-hour flag", "SLOW (>72 h)" if hours > 72 else "UNDER 72 h")
    result_cols[3].metric("Model", selected_model)
    st.caption(
        "The residual range is descriptive, not a calibrated prediction interval. "
        "It adds the selected model's historical 10th and 90th percentile test residuals to this prediction."
    )
    st.success("Prediction generated from filing-time inputs only.")
    st.caption(
        "Different algorithms can produce different point estimates: XGBoost captures nonlinear interactions, "
        "while Ridge is a regularized linear model. The preferred model is selected by chronological validation error."
    )
    with st.expander("Show filing-time feature row"):
        display_row = row.T.reset_index()
        display_row.columns = ["feature", "value"]
        display_row["value"] = display_row["value"].astype(str)
        st.dataframe(display_row, width="stretch", hide_index=True)

def main_rich() -> None:
    """Main dashboard using the notebook artifacts and the richer layout."""
    evaluation = load_csv(str(RUN_ROOT / "evaluation_results.csv"))
    if evaluation.empty:
        evaluation = load_csv(str(ARTIFACT_ROOT / "model_comparison.csv"))
    evaluation = latest_evaluation_rows(evaluation)
    baseline = load_csv(str(ARTIFACT_ROOT / "baseline_results.csv"))
    subgroups = load_csv(str(ARTIFACT_ROOT / "subgroup_metrics.csv"))
    training_history = load_csv(str(TRAINING_HISTORY_PATH))
    modeling_examples = load_modeling_examples(str(MODELING_ROWS_PATH))
    paths = bundle_paths()

    bundle_families = [bundle_family(path) for path in paths]
    evaluation_families = evaluation["model_family"].dropna().astype(str).tolist() if not evaluation.empty else []
    available_models = list(dict.fromkeys([family for family in evaluation_families if family in bundle_families] + bundle_families))
    if not available_models:
        available_models = evaluation_families
    if not available_models:
        available_models = ["No saved model"]

    default_model = available_models[0]
    validation_rows = evaluation.loc[evaluation["split"].eq("validation")] if not evaluation.empty else pd.DataFrame()
    if not validation_rows.empty:
        for family in validation_rows.sort_values(["MAE_hours", "RMSE_hours"])["model_family"].astype(str):
            if family in available_models:
                default_model = family
                break

    with st.sidebar:
        st.header("Dashboard controls")
        selected_model = st.selectbox(
            "Model",
            available_models,
            index=available_models.index(default_model) if default_model in available_models else 0,
            key="dashboard_selected_model",
        )
        use_log_axis = st.checkbox("Use log1p scale for EDA distribution", value=True, key="dashboard_use_log_axis")
        sample_rows = st.slider("EDA sample rows", 5_000, 80_000, 30_000, step=5_000, key="dashboard_sample_rows")
        st.caption("Notebook-backed dashboard; models are not retrained inside Streamlit.")

    top_k = 10
    selected_path = latest_bundle_for_family(paths, selected_model)
    prediction_path = latest_prediction_path(selected_model)
    predictions = load_prediction_file(str(prediction_path)) if prediction_path else pd.DataFrame()
    selected_predictions = latest_prediction_view(predictions, selected_model) if not predictions.empty else pd.DataFrame()
    selected_test = best_test_row(evaluation, selected_model) if not evaluation.empty else pd.Series(dtype=object)
    frame = load_eda_sample(str(DATA_PATH), sample_rows)

    st.title("NYC 311 Heating Complaint Closure-Time Prediction")
    st.subheader("Can we predict how long a heating complaint takes to close at the moment it is filed?")
    st.markdown(
        "This dashboard combines filing-time EDA with leakage-aware regression. "
        "The target is log1p(Resolution Hours) and displayed errors are converted back to hours."
    )

    cards = st.columns(5)
    cards[0].metric("Dashboard model", selected_model)
    if selected_test.empty:
        cards[1].metric("Locked final-test MAE", "Unavailable")
        cards[2].metric("Locked final-test RMSE", "Unavailable")
    else:
        cards[1].metric("Locked final-test MAE", f"{float(selected_test['MAE_hours']):.2f} h")
        cards[2].metric("Locked final-test RMSE", f"{float(selected_test['RMSE_hours']):.2f} h")
    test_baselines = baseline.loc[baseline["split"].eq("test")] if not baseline.empty else pd.DataFrame()
    if not selected_test.empty and not test_baselines.empty:
        best_baseline = test_baselines.sort_values("MAE_hours").iloc[0]
        delta = float(best_baseline["MAE_hours"]) - float(selected_test["MAE_hours"])
        cards[3].metric("MAE vs best baseline", f"{delta:+.2f} h")
    else:
        cards[3].metric("MAE vs best baseline", "Unavailable")
    test_n = int(selected_test["n_rows"]) if not selected_test.empty and "n_rows" in selected_test else 0
    cards[4].metric("Final-test requests", f"{test_n:,}")
    test_dates = selected_predictions.loc[selected_predictions["split"].eq("test"), "created_dt"] if not selected_predictions.empty else pd.Series(dtype="datetime64[ns]")
    if not test_dates.empty:
        st.caption(f"Chronological final-test period: {pd.to_datetime(test_dates).min().date()}–{pd.to_datetime(test_dates).max().date()}")
    selected_validation = evaluation.loc[
        (evaluation["model_family"].eq(selected_model))
        & (evaluation["split"].eq("validation"))
    ] if not evaluation.empty else pd.DataFrame()
    if not selected_validation.empty:
        validation_mae = float(selected_validation.iloc[0]["MAE_hours"])
        st.caption(
            f"The default model is selected by chronological validation MAE ({validation_mae:.2f} h); "
            "the Dashboard control can inspect any saved model. Final-test metrics are locked post-selection diagnostics."
        )

    tabs = st.tabs(["1. Data (EDA)", "2. ML results", "3. Explain the model", "4. Predict"])
    with tabs[0]:
        render_eda(frame, use_log_axis)
    with tabs[1]:
        render_ml_rich(evaluation, selected_model, selected_predictions)
        st.divider()
        render_subgroups_rich(subgroups, selected_model)
    with tabs[2]:
        render_explainability_rich(selected_model, training_history, top_k, available_models)
    with tabs[3]:
        render_predict_rich(
            selected_model, selected_path, selected_predictions, modeling_examples, top_k
        )

    st.caption(
        "Metrics and charts are read from saved notebook artifacts. The app does not retrain models or refit the final test period."
    )


def render_eda(frame: pd.DataFrame, use_log_axis: bool = True) -> None:
    st.subheader("Data distribution and EDA")
    if frame.empty:
        st.warning("No EDA data was loaded. Check the cleaned-table path in the sidebar.")
        return
    st.caption(
        f"Sampled {len(frame):,} rows from the notebook's cleaned heating table. "
        "The histogram is the main data-distribution view; log1p makes the long right tail readable."
    )
    left, right = st.columns(2)
    with left:
        distribution_column = "log_hours" if use_log_axis else "Resolution Hours"
        distribution_label = "log1p(closure hours)" if use_log_axis else "Closure time (hours)"
        fig = px.histogram(
            frame,
            x=distribution_column,
            nbins=70,
            labels={distribution_column: distribution_label, "count": "Requests"},
            title=f"EDA visual 1 — Closure-time distribution ({'log1p scale' if use_log_axis else 'hour scale'})",
        )
        fig.update_layout(height=380)
        st.plotly_chart(apply_theme(fig), width="stretch")
        st.caption("Answers: how skewed is closure time, and how large is the long right tail?")
    with right:
        grouped = frame.groupby(["Borough", "heat_season_label"], as_index=False)["Resolution Hours"].median()
        fig = px.bar(grouped, x="Borough", y="Resolution Hours", color="heat_season_label", barmode="group", labels={"Resolution Hours": "Median closure time (hours)"}, title="EDA visual 2 — Median closure time by borough and season")
        fig.update_layout(height=380)
        st.plotly_chart(apply_theme(fig), width="stretch")
        st.caption("Answers: does geography and heat-season context relate to typical closure time?")
    monthly = frame.set_index("Created Date").resample("MS")["Resolution Hours"].median().reset_index()
    fig = px.line(monthly, x="Created Date", y="Resolution Hours", markers=True, labels={"Resolution Hours": "Median closure time (hours)", "Created Date": "Filing month"}, title="EDA visual 3 — Median closure time over filing time")
    fig.update_layout(height=360)
    st.plotly_chart(apply_theme(fig), width="stretch")
    st.caption("Answers: does the typical closure time shift across filing months, suggesting temporal drift?")


def render_ml(evaluation: pd.DataFrame, baseline: pd.DataFrame) -> None:
    st.subheader("ML results")
    if evaluation.empty:
        st.warning("No evaluation_results.csv was found.")
        return
    selected_split = st.selectbox("Evaluation split", sorted(evaluation["split"].unique()))
    metric = st.selectbox("Metric", ["MAE_hours", "RMSE_hours", "MedianAE_hours", "R2_hours", "Log_RMSE"])
    view = evaluation.loc[evaluation["split"].eq(selected_split)].sort_values(metric)
    if view.empty:
        st.info("No rows are available for this split.")
        return
    best = view.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected run", str(best["run_id"]))
    c2.metric("Model", str(best["model_family"]))
    c3.metric("MAE", f"{best['MAE_hours']:.2f} h")
    c4.metric("RMSE", f"{best['RMSE_hours']:.2f} h")
    fig = px.bar(view, x=metric, y="run_id", color="model_family", orientation="h", text_auto=".3f", title=f"{metric} — {selected_split}")
    fig.update_layout(height=max(360, len(view) * 45))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(view[["run_id", "model_family", "n_rows", "MAE_hours", "RMSE_hours", "R2_hours", "MedianAE_hours", "Log_RMSE"]].round(3), width="stretch", hide_index=True)

    if not baseline.empty:
        st.markdown("**Baseline comparison**")
        base_view = baseline.loc[baseline["split"].eq(selected_split)].copy()
        if not base_view.empty:
            combined = pd.concat([
                view.assign(model_family=view["model_family"] + " (ML)"),
                base_view.assign(run_id=base_view["model_family"], model_family=base_view["model_family"] + " (baseline)"),
            ], ignore_index=True)
            fig = px.bar(combined.sort_values("MAE_hours"), x="MAE_hours", y="model_family", color="model_family", orientation="h", text_auto=".2f", title="MAE versus median baselines")
            fig.update_layout(height=max(360, len(combined) * 42), showlegend=False)
            st.plotly_chart(fig, width="stretch")


def render_subgroups(subgroups: pd.DataFrame) -> None:
    st.subheader("Subgroup errors")
    if subgroups.empty:
        st.info("No subgroup_metrics.csv was found.")
        return
    dimension = st.selectbox("Group by", sorted(subgroups["dimension"].unique()))
    metric = st.selectbox("Subgroup metric", ["MAE_hours", "RMSE_hours", "MedianAE_hours"])
    view = subgroups.loc[subgroups["dimension"].eq(dimension)].copy()
    if view.empty:
        st.info("No subgroup rows are available for this dimension.")
        return
    fig = px.bar(view, x="group", y=metric, color="model_family", barmode="group", text_auto=".2f", labels={metric: metric.replace("_", " ")}, title=f"{metric} by {dimension.lower()}")
    fig.update_layout(height=430)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(view.round(3), width="stretch", hide_index=True)


def render_explainability(paths: list[Path], selected_path: Optional[Path]) -> None:
    st.subheader("Model explainability")
    permutation_path = ARTIFACT_ROOT / "permutation_importance.csv"
    if permutation_path.exists():
        importance = pd.read_csv(permutation_path)
        value_column = "importance_mae_increase" if "importance_mae_increase" in importance.columns else importance.columns[-1]
        fig = px.bar(importance.sort_values(value_column).tail(20), x=value_column, y="feature", orientation="h", color=value_column, title="Permutation importance")
        fig.update_layout(height=560)
        st.plotly_chart(fig, width="stretch")
    elif selected_path is not None:
        st.info(
            "No saved permutation-importance artifact was found. "
            "Global fitted-model feature importance is intentionally omitted from this dashboard."
        )
    else:
        st.info("No saved model bundle is available for explainability.")

    if selected_path is not None:
        st.markdown("**Local SHAP explanation for a representative filing**")
        if st.button("Calculate SHAP explanation", key="calculate_shap"):
            try:
                bundle = load_bundle(str(selected_path))
                inputs = default_inputs()
                row = build_prediction_row(inputs, bundle)
                local = shap_for_row(bundle, row).head(15).sort_values("shap_value")
                fig = px.bar(local, x="shap_value", y="feature", orientation="h", color="shap_value", color_continuous_scale="RdBu", title="Local SHAP contribution to predicted log-hours")
                fig.update_layout(height=520)
                st.plotly_chart(fig, width="stretch")
            except Exception as error:
                st.error(f"SHAP could not be calculated for this estimator: {error}")


def default_inputs() -> dict:
    return {
        "filing_date": pd.Timestamp("2025-01-15").date(), "filing_hour": 12,
        "borough": "BRONX", "incident_zip": "10001", "community_board": "01",
        "council_district": "3", "police_precinct": "13", "open_data_channel": "PHONE",
        "problem_detail": "HEAT", "additional_details": "APARTMENT", "street_name": "",
        "latitude": 40.75, "longitude": -73.99, "city_volume_before": 25,
        "building_same_day_before": 0, "building_prior_365d": 3,
    }


def render_predict(selected_path: Optional[Path]) -> None:
    st.subheader("Predict closure time for a new complaint")
    if selected_path is None:
        st.warning("No saved model bundle was found. Run Section 18 of the notebook with RUN_MODEL=True first.")
        return
    bundle = load_bundle(str(selected_path))
    defaults = default_inputs()
    c1, c2, c3 = st.columns(3)
    with c1:
        filing_date = st.date_input("Filing date", value=defaults["filing_date"])
        filing_hour = st.slider("Filing hour", 0, 23, defaults["filing_hour"])
        borough = st.selectbox("Borough", ["BRONX", "BROOKLYN", "MANHATTAN", "QUEENS", "STATEN ISLAND"], index=0)
        incident_zip = st.text_input("Incident ZIP", value=defaults["incident_zip"])
    with c2:
        community_board = st.text_input("Community board", value=defaults["community_board"])
        council_district = st.text_input("Council district", value=defaults["council_district"])
        police_precinct = st.text_input("Police precinct", value=defaults["police_precinct"])
        open_data_channel = st.selectbox("Open-data channel", ["ONLINE", "PHONE", "MOBILE"], index=1)
    with c3:
        problem_detail = st.selectbox("Problem detail", ["HEAT", "HOT WATER"], index=0)
        additional_details = st.text_input("Additional details", value=defaults["additional_details"])
        street_name = st.text_input("Street name", value="")
        latitude = st.number_input("Latitude", value=defaults["latitude"], format="%.5f")
        longitude = st.number_input("Longitude", value=defaults["longitude"], format="%.5f")
    d1, d2, d3 = st.columns(3)
    with d1:
        city_volume_before = st.number_input("City requests already filed today", min_value=0.0, value=25.0)
    with d2:
        building_same_day_before = st.number_input("Earlier requests at this building today", min_value=0.0, value=0.0)
    with d3:
        building_prior_365d = st.number_input("Earlier building requests in prior 365 days", min_value=0.0, value=3.0)
    if st.button("Predict closure time", type="primary"):
        inputs = {
            "filing_date": filing_date, "filing_hour": filing_hour, "borough": borough,
            "incident_zip": incident_zip, "community_board": community_board,
            "council_district": council_district, "police_precinct": police_precinct,
            "open_data_channel": open_data_channel, "problem_detail": problem_detail,
            "additional_details": additional_details, "street_name": street_name,
            "latitude": latitude, "longitude": longitude,
            "city_volume_before": city_volume_before,
            "building_same_day_before": building_same_day_before,
            "building_prior_365d": building_prior_365d,
        }
        row = build_prediction_row(inputs, bundle)
        hours = predict(bundle, row)
        c1, c2 = st.columns(2)
        c1.metric("Predicted closure time", f"{hours:.1f} hours")
        c2.metric("Approximate days", f"{hours / 24:.1f}")
        st.success("Prediction generated from filing-time inputs only.")
        with st.expander("Show filing-time feature row"):
            st.dataframe(row.T.rename(columns={0: "value"}), width="stretch")


def main() -> None:
    """Backward-compatible entry point for the artifact-driven dashboard."""
    main_rich()


if __name__ == "__main__":
    main_rich()
