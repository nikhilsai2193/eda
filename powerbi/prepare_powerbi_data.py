"""Turn the team's ML outputs into tables that Power BI can load directly.

Reads the files written by final_combined_models.ipynb into nyc311_ml_artifacts/
and writes clean CSVs into powerbi/data/:

    model_performance.csv   every model and baseline, validation and test metrics
    models.csv              the models in the predictions table (for the Model slicer)
    requests.csv            one row per test request (Dec 2025 - Oct 2026): when, where, actual hours
    predictions.csv         one row per test request per model: predicted hours and error
    scatter_sample.csv      a random sample of predictions for the predicted-vs-actual scatter
    subgroup_errors.csv     test error by borough, season, year, workload and duration, for every model
    feature_importance.csv  SHAP and permutation importance, with each feature put in a plain-English group

Usage (from the repository root):

    python powerbi/prepare_powerbi_data.py
    python powerbi/prepare_powerbi_data.py --artifacts path/to/nyc311_ml_artifacts

Needs pandas and pyarrow (pip install pandas pyarrow).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACTS = ROOT / "nyc311_ml_artifacts"
DEFAULT_OUT = Path(__file__).resolve().parent / "data"

# The predictions table carries the chosen model (best validation MAE) and the runner-up,
# so a Model slicer in Power BI can switch between the two finalists.
SCATTER_ROWS_PER_MODEL = 4000
RANDOM_SEED = 42

DURATION_ORDER = {"0-24h": 1, "24-48h": 2, "48-72h": 3, "72-168h": 4, "168h+": 5}
WORKLOAD_ORDER = {"Low": 1, "Medium-low": 2, "Medium-high": 3, "High": 4}
SEASON_ORDER = {"HEATING SEASON": 1, "OFF-SEASON": 2}

# Each of the 41 predictors, grouped by what it measures, so the importance page can tell
# a story ("building history matters most") instead of listing 41 technical names.
FEATURE_GROUPS = {
    "Building history": [
        "Building Open Now", "Hours Since Building Last", "Building Prior 24h",
        "Building Past Mean Log Hours", "Building Prior 365d", "Building Past Closed",
        "Building Past Slow Share", "BBL",
    ],
    "City and borough workload": [
        "City Open Backlog", "City Volume Prev 24h", "Borough Recent Log Hours 7d",
        "Borough Open Backlog", "City Recent Log Hours 7d", "City Volume So Far Today",
        "Zip Prev 24h",
    ],
    "Time and calendar": [
        "Created Year", "Hours To Business Time", "Weekday Num", "Weekday Sin", "Weekday Cos",
        "Hour Sin", "Hour Cos", "Created Hour", "Created Month", "Month Sin", "Month Cos",
        "Heat Season", "Near Holiday", "Is Holiday", "Is Weekend",
    ],
    "Location": [
        "Incident Zip", "Street Name", "Police Precinct", "Council District",
        "Community Board", "Borough", "Latitude", "Longitude",
    ],
    "Complaint details": [
        "Problem Detail (formerly Descriptor)", "Additional Details", "Open Data Channel Type",
    ],
}
# Column names used by the 30 Nov 13:xx run (27 predictors, snake_case).
FEATURE_GROUPS["Building history"] += ["building_prior_365d", "building_same_day_before", "building_history_bucket"]
FEATURE_GROUPS["City and borough workload"] += ["city_volume_before"]
FEATURE_GROUPS["Time and calendar"] += [
    "created_weekday", "weekday_sin", "weekday_cos", "created_hour", "hour_sin", "hour_cos",
    "created_month", "month_sin", "month_cos", "heat_season", "season", "created_year",
]
FEATURE_GROUPS["Location"] += [
    "borough", "community_board", "police_precinct", "incident_zip", "latitude", "longitude",
    "council_district", "street_name",
]
FEATURE_GROUPS["Complaint details"] += ["problem_detail", "additional_details", "open_data_channel"]
FEATURE_TO_GROUP = {f: g for g, feats in FEATURE_GROUPS.items() for f in feats}

# Plain-English names shown on the dashboard's importance chart (each must be unique).
FEATURE_LABELS = {
    "city_volume_before": "Citywide requests before filing",
    "building_prior_365d": "Building's complaints, past year",
    "building_same_day_before": "Building's earlier complaints that day",
    "building_history_bucket": "Building complaint level",
    "created_weekday": "Day of week",
    "weekday_sin": "Day of week (sine)",
    "weekday_cos": "Day of week (cosine)",
    "created_hour": "Hour filed",
    "hour_sin": "Hour filed (sine)",
    "hour_cos": "Hour filed (cosine)",
    "created_month": "Month filed",
    "month_sin": "Month filed (sine)",
    "month_cos": "Month filed (cosine)",
    "created_year": "Year filed",
    "heat_season": "Heating season or not",
    "season": "Season",
    "problem_detail": "Problem type",
    "additional_details": "Extra complaint details",
    "open_data_channel": "How it was reported",
    "borough": "Borough",
    "community_board": "Community board",
    "police_precinct": "Police precinct",
    "council_district": "Council district",
    "incident_zip": "ZIP code",
    "street_name": "Street name",
    "latitude": "Latitude",
    "longitude": "Longitude",
}


def model_performance(artifacts: Path) -> tuple[pd.DataFrame, list[str]]:
    models = pd.read_csv(artifacts / "model_comparison.csv")
    models["model_type"] = "ML model"
    baselines = pd.read_csv(artifacts / "baseline_results.csv")
    baselines["model_type"] = "Baseline"
    perf = pd.concat([models, baselines], ignore_index=True)

    perf = perf.rename(columns={
        "model_family": "model", "MAE_hours": "mae_hours", "RMSE_hours": "rmse_hours",
        "R2_hours": "r2", "MedianAE_hours": "median_ae_hours", "Log_RMSE": "log_rmse",
    })
    keep = ["model", "model_type", "split", "n_rows", "mae_hours", "rmse_hours",
            "r2", "median_ae_hours", "log_rmse"]
    perf = perf[keep]

    test = perf[perf["split"] == "test"]
    ml = perf[perf["model_type"] == "ML model"]
    val = ml[ml["split"] == "validation"]
    # The final model is chosen on VALIDATION error (choosing on test would leak the test set).
    # Fall back to test only if the run has no validation scores.
    pick = val if len(val) else ml[ml["split"] == "test"]
    ranked = pick.sort_values("mae_hours")["model"].tolist()
    best_model = ranked[0]
    best_baseline_mae = test[test["model_type"] == "Baseline"]["mae_hours"].min()

    perf["is_best_model"] = perf["model"] == best_model
    perf["improvement_vs_best_baseline_pct"] = np.where(
        perf["split"] == "test",
        (best_baseline_mae - perf["mae_hours"]) / best_baseline_mae * 100,
        np.nan,
    )
    perf["test_mae_rank"] = (
        perf.where(perf["split"] == "test")["mae_hours"].rank(method="min")
    )
    perf["validation_rank"] = perf["model"].map({m: i + 1 for i, m in enumerate(ranked)})
    return perf.round(4), ranked


def find_predictions(artifacts: Path, model: str) -> Path:
    """Match a model name like 'LightGBM (native categories)' to its predictions file."""
    runs = artifacts / "hyperparameter_runs"
    for path in sorted(runs.glob("*_predictions.parquet")):
        family = pd.read_parquet(path, columns=["model_family"]).iloc[0, 0]
        if family == model:
            return path
    raise FileNotFoundError(f"No predictions file for model '{model}' in {runs}")


def predictions(artifacts: Path, models: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    for model in models:
        p = pd.read_parquet(find_predictions(artifacts, model))
        p = p[p["split"] == "test"].reset_index(drop=True)
        # The test rows are in the same order in every file, so the row number is a request ID
        # that lines up across models (checked: same created time, borough and actual hours).
        p.insert(0, "request_id", np.arange(1, len(p) + 1))
        frames.append(p)
    p = pd.concat(frames, ignore_index=True)

    first = p[p["model_family"] == models[0]]
    created = pd.to_datetime(first["created_dt"])
    requests = pd.DataFrame({
        "request_id": first["request_id"],
        "created_date": created.dt.strftime("%Y-%m-%d"),
        "created_month": created.dt.to_period("M").dt.to_timestamp().dt.strftime("%Y-%m-%d"),
        "created_hour": created.dt.hour,
        "weekday": created.dt.day_name().str[:3],
        "weekday_num": created.dt.dayofweek + 1,
        "borough": first["borough"].str.title(),
        "heat_season": first["heat_season"].str.title(),
        "workload_band": first["workload_band"],
        "workload_order": first["workload_band"].map(WORKLOAD_ORDER),
        "duration_bucket": first["duration_bucket"].astype(str),
        "duration_order": first["duration_bucket"].astype(str).map(DURATION_ORDER),
        "city_volume_before": first["city_volume_before"].round().astype(int),
        "building_prior_365d": first["building_prior_365d"].round().astype(int),
        "actual_hours": first["actual_hours"].round(1),
    })

    # In the team's files residual = actual - predicted, so a negative residual means
    # the model predicted a longer wait than really happened.
    preds = pd.DataFrame({
        "request_id": p["request_id"],
        "model": p["model_family"],
        "predicted_hours": p["predicted_hours"].round(1),
        "residual_hours": p["residual_hours"].round(1),
        "absolute_error_hours": p["absolute_error_hours"].round(1),
    })
    preds["direction"] = np.where(p["predicted_hours"] > p["actual_hours"], "Over", "Under")
    preds["error_band"] = pd.cut(
        p["absolute_error_hours"], bins=[-0.01, 12, 24, 48, np.inf],
        labels=["<12 h", "12-24 h", "24-48 h", ">48 h"],
    ).astype(str)
    # One request has no borough; drop it everywhere so slicers show only the five boroughs.
    missing = requests.loc[requests["borough"].str.upper().str.strip("_ ") == "MISSING", "request_id"]
    requests = requests[~requests["request_id"].isin(missing)]
    preds = preds[~preds["request_id"].isin(missing)]
    return requests, preds


def models_table(models: list[str], best_model: str) -> pd.DataFrame:
    """Small dimension table so one Model slicer filters predictions and the scatter sample."""
    return pd.DataFrame({
        "model": models,
        "model_short": [m.split(" (")[0] for m in models],
        "is_best_model": [m == best_model for m in models],
        "model_order": range(1, len(models) + 1),
    })


def scatter_sample(requests: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    pred = preds.merge(requests, on="request_id")
    sample = pd.concat(
        g.sample(min(len(g), SCATTER_ROWS_PER_MODEL), random_state=RANDOM_SEED)
        for _, g in pred.groupby("model")
    )
    cols = ["request_id", "model", "borough", "heat_season", "duration_bucket",
            "actual_hours", "predicted_hours", "absolute_error_hours"]
    sample = sample[cols].copy()
    # A handful of requests take months; capping the plotted value keeps the axis readable.
    sample["actual_hours_capped_240"] = sample["actual_hours"].clip(upper=240)
    return sample


def subgroup_errors(artifacts: Path, best_model: str) -> pd.DataFrame:
    s = pd.read_csv(artifacts / "subgroup_metrics.csv").rename(columns={
        "model_family": "model", "MAE_hours": "mae_hours", "RMSE_hours": "rmse_hours",
        "MedianAE_hours": "median_ae_hours",
    })
    order = {**DURATION_ORDER, **WORKLOAD_ORDER, **SEASON_ORDER}
    s["group_order"] = s["group"].map(order)
    is_year = s["dimension"] == "Year"
    s.loc[is_year, "group_order"] = pd.to_numeric(s.loc[is_year, "group"], errors="coerce")
    s["group_order"] = s["group_order"].fillna(0).astype(int)
    s["group"] = np.where(s["dimension"].isin(["Borough", "Heat season"]), s["group"].str.title(), s["group"])
    s["is_best_model"] = s["model"] == best_model
    return s.round(4)


def feature_importance(artifacts: Path) -> pd.DataFrame:
    shap = pd.read_csv(artifacts / "shap_global.csv").rename(
        columns={"model_family": "model", "mean_abs_shap": "importance"})
    # Some SHAP files have one row per category value of a categorical input; add them up
    # so each input appears once (the usual way to group one-hot SHAP values).
    shap = shap.groupby(["model", "feature"], as_index=False)["importance"].sum()
    shap["method"] = "SHAP (mean |value|, log-hours)"

    perm = pd.read_csv(artifacts / "permutation_importance.csv").rename(
        columns={"model_family": "model", "importance_mae_increase": "importance"})
    perm["method"] = "Permutation (MAE increase, hours)"

    fi = pd.concat([shap[["model", "method", "feature", "importance"]],
                    perm[["model", "method", "feature", "importance", "importance_std"]]],
                   ignore_index=True)
    fi["feature_group"] = fi["feature"].map(FEATURE_TO_GROUP).fillna("Other")
    fi["feature"] = fi["feature"].map(FEATURE_LABELS).fillna(fi["feature"])
    fi["rank"] = fi.groupby(["model", "method"])["importance"].rank(ascending=False, method="first").astype(int)
    fi["top_15"] = np.where(fi["rank"] <= 15, "Top 15", "Other")
    fi["share_of_total_pct"] = fi["importance"] / fi.groupby(["model", "method"])["importance"].transform("sum") * 100
    return fi.round(6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    perf, ranked = model_performance(args.artifacts)
    best_model = ranked[0]
    # Chosen model plus the best-ranked runner-up whose predictions file is available.
    models = [best_model]
    for m in ranked[1:]:
        try:
            find_predictions(args.artifacts, m)
            models.append(m)
            break
        except FileNotFoundError:
            continue
    requests, preds = predictions(args.artifacts, models)

    tables = {
        "model_performance.csv": perf,
        "models.csv": models_table(models, best_model),
        "requests.csv": requests,
        "predictions.csv": preds,
        "scatter_sample.csv": scatter_sample(requests, preds),
        "subgroup_errors.csv": subgroup_errors(args.artifacts, best_model),
        "feature_importance.csv": feature_importance(args.artifacts),
    }
    for name, table in tables.items():
        table.to_csv(args.out / name, index=False)
        size_mb = (args.out / name).stat().st_size / 1e6
        print(f"{name:24s} {len(table):>9,} rows  {size_mb:6.1f} MB")
    print(f"\nChosen model (best validation MAE): {best_model}")
    print(f"Predictions table carries: {', '.join(models)}")


if __name__ == "__main__":
    main()
