"""Final leakage-aware ML pipeline for the NYC heating-resolution project.

This module is called from the executed notebook after the notebook's EDA and
cleaning cells have created ``clean``.  It deliberately keeps all fitting
decisions inside the chronological training/validation workflow and exports
compact artifacts for the Streamlit dashboard.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


RANDOM_STATE = 42
TARGET = 'Resolution Hours'

NUMERIC_FEATURES = [
    'created_year',
    'created_month',
    'created_weekday',
    'created_hour',
    'month_sin',
    'month_cos',
    'weekday_sin',
    'weekday_cos',
    'hour_sin',
    'hour_cos',
    'latitude',
    'longitude',
    'city_volume_before',
    'building_same_day_before',
    'building_prior_365d',
]

CATEGORICAL_FEATURES = [
    'borough',
    'incident_zip',
    'community_board',
    'council_district',
    'police_precinct',
    'open_data_channel',
    'problem_detail',
    'additional_details',
    'street_name',
    'heat_season',
    'season',
    'building_history_bucket',
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

SOURCE_COLUMNS = [
    'Created Date',
    TARGET,
    'Problem Detail (formerly Descriptor)',
    'Additional Details',
    'Incident Zip',
    'Incident Address',
    'Street Name',
    'Community Board',
    'Council District',
    'Police Precinct',
    'BBL',
    'Borough',
    'Open Data Channel Type',
    'Latitude',
    'Longitude',
    'Building ID',
    'Building Prior 365d',
]


def _clean_text(series: pd.Series) -> pd.Series:
    return (
        series.astype('string')
        .fillna('')
        .str.strip()
        .str.upper()
        .replace({'': '__MISSING__', 'NAN': '__MISSING__', 'NONE': '__MISSING__'})
    )


def _normalise_zip(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors='coerce').round()
    return numeric.astype('Int64').astype('string').fillna('__MISSING__')


def _prior_365_counts(frame: pd.DataFrame) -> np.ndarray:
    """Count earlier same-building requests in the preceding 365 days only."""
    result = np.full(len(frame), np.nan, dtype=float)
    span = np.int64(pd.Timedelta(days=365).value)
    for building, positions in frame.groupby('building_id', sort=False).indices.items():
        if building == '__MISSING__':
            continue
        positions = np.asarray(positions, dtype=int)
        times = frame.iloc[positions]['created_dt'].astype('int64').to_numpy()
        left = np.searchsorted(times, times - span, side='left')
        result[positions] = np.arange(len(positions), dtype=float) - left
    return result


def build_model_frame(clean: pd.DataFrame) -> pd.DataFrame:
    """Create only filing-time features; completed-day totals are not reused."""
    available = [column for column in SOURCE_COLUMNS if column in clean.columns]
    frame = clean[available].copy()
    frame = frame.loc[frame[TARGET].notna() & (frame[TARGET] >= 0)].copy()
    frame['created_dt'] = pd.to_datetime(frame['Created Date'], errors='coerce')
    frame = frame.loc[frame['created_dt'].notna()].sort_values('created_dt', kind='mergesort').reset_index(drop=True)

    frame['problem_detail'] = _clean_text(frame['Problem Detail (formerly Descriptor)'])
    frame['additional_details'] = _clean_text(frame['Additional Details'])
    frame['borough'] = _clean_text(frame['Borough'])
    frame['incident_zip'] = _normalise_zip(frame['Incident Zip'])
    frame['community_board'] = _clean_text(frame['Community Board'])
    frame['council_district'] = _clean_text(frame['Council District'])
    frame['police_precinct'] = _clean_text(frame['Police Precinct'])
    frame['open_data_channel'] = _clean_text(frame['Open Data Channel Type'])
    frame['street_name'] = _clean_text(frame['Street Name'])
    frame['building_id'] = _clean_text(frame['Building ID']) if 'Building ID' in frame else '__MISSING__'

    frame['latitude'] = pd.to_numeric(frame['Latitude'], errors='coerce')
    frame['longitude'] = pd.to_numeric(frame['Longitude'], errors='coerce')

    frame['created_day'] = frame['created_dt'].dt.normalize()
    frame['city_volume_before'] = frame.groupby('created_day', sort=False).cumcount().astype(float)
    frame['building_same_day_before'] = (
        frame.groupby(['building_id', 'created_day'], sort=False).cumcount().astype(float)
    )
    frame['building_prior_365d'] = _prior_365_counts(frame)

    month = frame['created_dt'].dt.month
    weekday = frame['created_dt'].dt.dayofweek
    hour = frame['created_dt'].dt.hour
    frame['created_year'] = frame['created_dt'].dt.year.astype(int)
    frame['created_month'] = month.astype(int)
    frame['created_weekday'] = weekday.astype(int)
    frame['created_hour'] = hour.astype(int)
    frame['month_sin'] = np.sin(2 * np.pi * month / 12)
    frame['month_cos'] = np.cos(2 * np.pi * month / 12)
    frame['weekday_sin'] = np.sin(2 * np.pi * weekday / 7)
    frame['weekday_cos'] = np.cos(2 * np.pi * weekday / 7)
    frame['hour_sin'] = np.sin(2 * np.pi * hour / 24)
    frame['hour_cos'] = np.cos(2 * np.pi * hour / 24)
    frame['heat_season'] = np.where(month.isin([6, 7, 8, 9]), 'OFF-SEASON', 'HEATING SEASON')
    season_start = np.where(month >= 10, frame['created_year'], frame['created_year'] - 1)
    frame['season'] = (
        pd.Series(season_start, index=frame.index).astype(str)
        + '-'
        + pd.Series((season_start + 1) % 100, index=frame.index).astype(str).str.zfill(2)
    )
    frame['building_history_bucket'] = pd.cut(
        frame['building_prior_365d'],
        bins=[-1, 0, 4, 19, 99, np.inf],
        labels=['0', '1-4', '5-19', '20-99', '100+'],
    ).astype('string').fillna('__MISSING__')
    return frame


def fit_rare_levels(frame: pd.DataFrame, min_count: int = 50) -> dict[str, set[str]]:
    levels = {}
    for column in CATEGORICAL_FEATURES:
        counts = frame[column].astype('string').fillna('__MISSING__').value_counts()
        levels[column] = set(counts[counts >= min_count].index.astype(str))
    return levels


def apply_rare_levels(frame: pd.DataFrame, levels: dict[str, set[str]]) -> pd.DataFrame:
    result = frame.copy()
    for column in CATEGORICAL_FEATURES:
        result[column] = result[column].astype('string').fillna('__MISSING__').astype(str)
        result.loc[~result[column].isin(levels[column]), column] = '__RARE__'
    return result


def metrics(y_true, prediction) -> dict[str, float]:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.maximum(np.asarray(prediction, dtype=float), 0)
    error = actual - predicted
    return {
        'MAE_hours': float(mean_absolute_error(actual, predicted)),
        'RMSE_hours': float(np.sqrt(np.mean(error ** 2))),
        'MedianAE_hours': float(median_absolute_error(actual, predicted)),
        'P90AE_hours': float(np.quantile(np.abs(error), 0.90)),
    }


def _one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown='ignore', min_frequency=20, sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown='ignore')


def make_sklearn_pipeline(model_name: str, params: dict) -> Pipeline:
    if model_name in {'Linear Regression', 'Ridge Regression'}:
        numeric = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler(with_mean=False)),
        ])
        categorical = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='MISSING')),
            ('onehot', _one_hot_encoder()),
        ])
        preprocessor = ColumnTransformer([
            ('numeric', numeric, NUMERIC_FEATURES),
            ('categorical', categorical, CATEGORICAL_FEATURES),
        ], sparse_threshold=1.0)
        if model_name == 'Linear Regression':
            estimator = LinearRegression(fit_intercept=params.get('fit_intercept', True))
        else:
            estimator = Ridge(alpha=params.get('alpha', 10.0), solver='lsqr')
        return Pipeline([('preprocess', preprocessor), ('model', estimator)])

    numeric = SimpleImputer(strategy='median')
    categorical = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='MISSING')),
        ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)),
    ])
    preprocessor = ColumnTransformer([
        ('numeric', numeric, NUMERIC_FEATURES),
        ('categorical', categorical, CATEGORICAL_FEATURES),
    ], sparse_threshold=0)

    if model_name == 'Gradient Boosting':
        estimator = HistGradientBoostingRegressor(
            max_iter=params.get('max_iter', 140),
            learning_rate=params.get('learning_rate', 0.08),
            max_leaf_nodes=params.get('max_leaf_nodes', 31),
            min_samples_leaf=params.get('min_samples_leaf', 100),
            l2_regularization=params.get('l2_regularization', 1.0),
            early_stopping=False,
            random_state=RANDOM_STATE,
        )
    elif model_name == 'Random Forest':
        estimator = RandomForestRegressor(
            n_estimators=params.get('n_estimators', 50),
            max_depth=params.get('max_depth', 18),
            min_samples_leaf=params.get('min_samples_leaf', 20),
            max_features=params.get('max_features', 1.0),
            max_samples=params.get('max_samples', 0.25),
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    elif model_name == 'LightGBM':
        estimator = LGBMRegressor(
            n_estimators=params.get('n_estimators', 250),
            learning_rate=params.get('learning_rate', 0.05),
            num_leaves=params.get('num_leaves', 31),
            min_child_samples=params.get('min_child_samples', 100),
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=params.get('reg_alpha', 0.0),
            reg_lambda=params.get('reg_lambda', 1.0),
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=-1,
        )
    else:
        raise ValueError(f'No sklearn pipeline for {model_name}')
    return Pipeline([('preprocess', preprocessor), ('model', estimator)])


def make_catboost(params: dict) -> CatBoostRegressor:
    return CatBoostRegressor(
        iterations=params.get('iterations', 300),
        depth=params.get('depth', 8),
        learning_rate=params.get('learning_rate', 0.08),
        loss_function='RMSE',
        eval_metric='RMSE',
        random_seed=RANDOM_STATE,
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
    )


def catboost_frame(frame: pd.DataFrame, numeric_medians: pd.Series) -> pd.DataFrame:
    result = frame[FEATURE_COLUMNS].copy()
    for column in NUMERIC_FEATURES:
        result[column] = pd.to_numeric(result[column], errors='coerce').fillna(numeric_medians[column])
    for column in CATEGORICAL_FEATURES:
        result[column] = result[column].astype(str).fillna('__MISSING__')
    return result


def prediction_for(kind: str, model, frame: pd.DataFrame, cat_info=None):
    if kind == 'catboost':
        x = catboost_frame(frame, cat_info['numeric_medians'])
        return model.predict(x)
    return model.predict(frame[FEATURE_COLUMNS])


def _fit_candidate(spec, train, validation, y_train_log, y_validation_log, rare_levels):
    name = spec['model']
    train_model = apply_rare_levels(train, rare_levels)
    validation_model = apply_rare_levels(validation, rare_levels)
    if name == 'CatBoost':
        medians = train_model[NUMERIC_FEATURES].apply(pd.to_numeric, errors='coerce').median()
        x_train = catboost_frame(train_model, medians)
        x_validation = catboost_frame(validation_model, medians)
        model = make_catboost(spec['params'])
        model.fit(
            x_train,
            y_train_log,
            cat_features=CATEGORICAL_FEATURES,
            eval_set=(x_validation, y_validation_log),
            use_best_model=True,
            verbose=False,
        )
        return model, {'kind': 'catboost', 'numeric_medians': medians.to_dict()}
    model = make_sklearn_pipeline(name, spec['params'])
    model.fit(train_model[FEATURE_COLUMNS], y_train_log)
    return model, {'kind': 'pipeline'}


def _fit_final(spec, fit_frame, test, y_fit_log, rare_levels):
    name = spec['model']
    fit_model = apply_rare_levels(fit_frame, rare_levels)
    test_model = apply_rare_levels(test, rare_levels)
    if name == 'CatBoost':
        medians = fit_model[NUMERIC_FEATURES].apply(pd.to_numeric, errors='coerce').median()
        model = make_catboost(spec['params'])
        model.fit(
            catboost_frame(fit_model, medians),
            y_fit_log,
            cat_features=CATEGORICAL_FEATURES,
            verbose=False,
        )
        return model, {'kind': 'catboost', 'numeric_medians': medians.to_dict()}
    model = make_sklearn_pipeline(name, spec['params'])
    model.fit(fit_model[FEATURE_COLUMNS], y_fit_log)
    return model, {'kind': 'pipeline'}


def _make_prediction_frame(frame, actual, predicted, model_name):
    result = frame[['created_dt', 'created_year', 'borough', 'heat_season', 'city_volume_before', 'building_prior_365d']].copy()
    result['model'] = model_name
    result['actual_hours'] = np.asarray(actual, dtype=float)
    result['predicted_hours'] = np.maximum(np.asarray(predicted, dtype=float), 0)
    result['residual_hours'] = result['actual_hours'] - result['predicted_hours']
    result['absolute_error_hours'] = result['residual_hours'].abs()
    result['duration_bucket'] = pd.cut(
        result['actual_hours'],
        bins=[-0.01, 24, 48, 72, 168, np.inf],
        labels=['0-24 h', '24-48 h', '48-72 h', '72-168 h', '>168 h'],
    ).astype(str)
    return result


def _subgroup_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    dimensions = {
        'Heat season': 'heat_season',
        'Year': 'created_year',
        'Borough': 'borough',
        'Workload band': 'workload_band',
        'Duration bucket': 'duration_bucket',
    }
    for model_name, model_frame in predictions.groupby('model', sort=False):
        for dimension, column in dimensions.items():
            for group, subset in model_frame.groupby(column, observed=True, dropna=False):
                score = metrics(subset['actual_hours'], subset['predicted_hours'])
                rows.append({
                    'model': model_name,
                    'dimension': dimension,
                    'group': str(group),
                    'requests': int(len(subset)),
                    **score,
                })
    return pd.DataFrame(rows)


def _feature_name_to_base(name: str) -> str:
    value = str(name).lower()
    if '__' in value:
        value = value.split('__', 1)[1]
    for feature in FEATURE_COLUMNS:
        if value == feature or value.startswith(feature + '_'):
            return feature
    return value


def _compute_shap(best_name, model, info, test_frame, sample_size=800):
    sample = test_frame.sample(min(sample_size, len(test_frame)), random_state=RANDOM_STATE)
    if info['kind'] == 'catboost':
        x = catboost_frame(sample, pd.Series(info['numeric_medians']))
        values = model.get_feature_importance(
            Pool(x, cat_features=CATEGORICAL_FEATURES),
            type='ShapValues',
        )
        values = np.asarray(values)[:, :-1]
        names = FEATURE_COLUMNS
    else:
        x = apply_rare_levels(sample, info['rare_levels'])
        preprocessor = model.named_steps['preprocess']
        estimator = model.named_steps['model']
        transformed = preprocessor.transform(x[FEATURE_COLUMNS])
        names = list(preprocessor.get_feature_names_out())
        if hasattr(transformed, 'toarray'):
            transformed = transformed.toarray()
        background = transformed[: min(80, len(transformed))]
        if isinstance(estimator, (LinearRegression, Ridge)):
            explainer = shap.LinearExplainer(estimator, background)
        else:
            explainer = shap.TreeExplainer(estimator)
        values = explainer(transformed).values
        if values.ndim == 3:
            values = values[:, :, 0]

    base_names = [_feature_name_to_base(name) for name in names]
    shap_long = pd.DataFrame(values, columns=base_names)
    shap_global = (
        shap_long.abs().mean()
        .sort_values(ascending=False)
        .rename('mean_abs_shap')
        .reset_index()
        .rename(columns={'index': 'feature'})
    )
    local = shap_long.iloc[0].sort_values(key=np.abs, ascending=False).rename('shap_value').reset_index()
    local = local.rename(columns={'index': 'feature'})
    local['direction'] = np.where(local['shap_value'] >= 0, 'Increases predicted log-hours', 'Decreases predicted log-hours')
    return shap_global, local, sample.iloc[0]


def run_final_ml(clean: pd.DataFrame, output_root: str | Path = 'streamlit_ml_dashboard_final/artifacts'):
    started = time.time()
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    figure_dir = output_root.parent / 'figures'
    figure_dir.mkdir(parents=True, exist_ok=True)

    frame = build_model_frame(clean)
    n = len(frame)
    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)
    train = frame.iloc[:train_end].copy()
    validation = frame.iloc[train_end:validation_end].copy()
    test = frame.iloc[validation_end:].copy()

    train_cap = float(train[TARGET].quantile(0.995))
    y_train = train[TARGET].to_numpy(float)
    y_validation = validation[TARGET].to_numpy(float)
    y_test = test[TARGET].to_numpy(float)
    y_train_log = np.log1p(y_train)
    y_validation_log = np.log1p(y_validation)

    # Workload bands use training-only thresholds.
    q1, q2, q3 = train['city_volume_before'].quantile([0.25, 0.50, 0.75]).tolist()
    workload_bins = [-np.inf, q1, q2, q3, np.inf]
    workload_labels = ['Low', 'Medium-low', 'Medium-high', 'High']
    for part in (train, validation, test):
        part['workload_band'] = pd.cut(
            part['city_volume_before'], bins=workload_bins, labels=workload_labels,
        ).astype('string').fillna('Unknown')

    rare_levels = fit_rare_levels(train)

    candidates = [
        {'model': 'Linear Regression', 'params': {'fit_intercept': True}},
        {'model': 'Linear Regression', 'params': {'fit_intercept': False}},
        {'model': 'Ridge Regression', 'params': {'alpha': 1.0}},
        {'model': 'Ridge Regression', 'params': {'alpha': 10.0}},
        {'model': 'Ridge Regression', 'params': {'alpha': 100.0}},
        {'model': 'Gradient Boosting', 'params': {'max_leaf_nodes': 15, 'max_iter': 120}},
        {'model': 'Gradient Boosting', 'params': {'max_leaf_nodes': 31, 'max_iter': 160}},
        {'model': 'Random Forest', 'params': {'n_estimators': 50, 'max_depth': 14}},
        {'model': 'Random Forest', 'params': {'n_estimators': 70, 'max_depth': 20}},
        {'model': 'LightGBM', 'params': {'num_leaves': 31, 'n_estimators': 250}},
        {'model': 'LightGBM', 'params': {'num_leaves': 63, 'n_estimators': 300}},
        {'model': 'CatBoost', 'params': {'depth': 6, 'iterations': 250}},
        {'model': 'CatBoost', 'params': {'depth': 8, 'iterations': 350}},
    ]

    tuning_rows = []
    for index, spec in enumerate(candidates):
        print(f'Tuning {index + 1}/{len(candidates)}: {spec["model"]} {spec["params"]}')
        model, info = _fit_candidate(spec, train, validation, y_train_log, y_validation_log, rare_levels)
        if spec['model'] == 'CatBoost':
            x_validation = catboost_frame(
                apply_rare_levels(validation, rare_levels),
                pd.Series(info['numeric_medians']),
            )
            prediction_log = model.predict(x_validation)
        else:
            prediction_log = model.predict(apply_rare_levels(validation, rare_levels)[FEATURE_COLUMNS])
        prediction = np.maximum(np.expm1(prediction_log), 0)
        score = metrics(y_validation, prediction)
        tuning_rows.append({
            'candidate_id': index,
            'model': spec['model'],
            'params': json.dumps(spec['params'], sort_keys=True),
            'validation_target': 'log1p(Resolution Hours)',
            **score,
        })

    tuning_results = pd.DataFrame(tuning_rows)
    tuning_results['MAE_rank'] = tuning_results['MAE_hours'].rank(method='min')
    tuning_results['RMSE_rank'] = tuning_results['RMSE_hours'].rank(method='min')
    tuning_results['selection_score'] = tuning_results[['MAE_rank', 'RMSE_rank']].mean(axis=1)
    # Select the best candidate from three different model families. This keeps
    # the dashboard comparison meaningful: three hyperparameter combinations
    # from CatBoost alone are not three distinct ML approaches.
    top_rows = (
        tuning_results.sort_values(['selection_score', 'MAE_hours', 'RMSE_hours'])
        .drop_duplicates(subset=['model'], keep='first')
        .head(3)
        .copy()
    )
    top_ids = top_rows['candidate_id'].astype(int).tolist()
    selected_specs = [candidates[i] for i in top_ids]

    fit_frame = pd.concat([train, validation], ignore_index=True)
    y_fit = fit_frame[TARGET].to_numpy(float)
    y_fit_log = np.log1p(y_fit)
    fit_levels = fit_rare_levels(fit_frame)
    final_models = {}
    final_predictions = []
    final_rows = []

    for rank, (candidate_id, spec) in enumerate(zip(top_ids, selected_specs), start=1):
        print(f'Refitting selected model {rank}/3: {spec["model"]} {spec["params"]}')
        spec_with_id = {'candidate_id': candidate_id, **spec}
        model, info = _fit_final(spec, fit_frame, test, y_fit_log, fit_levels)
        display_name = f'{rank}. {spec["model"]}'
        info.update({
            'model_name': spec['model'],
            'params': spec['params'],
            'candidate_id': candidate_id,
            'rare_levels': fit_levels,
        })
        if spec['model'] == 'CatBoost':
            prediction_log = model.predict(
                catboost_frame(apply_rare_levels(test, fit_levels), pd.Series(info['numeric_medians']))
            )
        else:
            prediction_log = model.predict(apply_rare_levels(test, fit_levels)[FEATURE_COLUMNS])
        prediction = np.maximum(np.expm1(prediction_log), 0)
        test_score = metrics(y_test, prediction)
        validation_row = tuning_results.loc[tuning_results['candidate_id'].eq(candidate_id)].iloc[0]
        final_rows.extend([
            {
                'model': display_name,
                'base_model': spec['model'],
                'candidate_id': candidate_id,
                'params': json.dumps(spec['params'], sort_keys=True),
                'split': 'validation',
                **{key: float(validation_row[key]) for key in ['MAE_hours', 'RMSE_hours', 'MedianAE_hours', 'P90AE_hours']},
            },
            {
                'model': display_name,
                'base_model': spec['model'],
                'candidate_id': candidate_id,
                'params': json.dumps(spec['params'], sort_keys=True),
                'split': 'test',
                **test_score,
            },
        ])
        final_models[display_name] = {'model': model, 'info': info}
        final_predictions.append(_make_prediction_frame(test, y_test, prediction, display_name))

    predictions = pd.concat(final_predictions, ignore_index=True)
    predictions['workload_band'] = pd.cut(
        predictions['city_volume_before'], bins=workload_bins, labels=workload_labels,
    ).astype('string').fillna('Unknown')
    model_comparison = pd.DataFrame(final_rows)
    baseline_rows = []
    global_train_median = float(train[TARGET].median())
    heat_medians_train = train.groupby('heat_season')[TARGET].median()
    month_medians_train = train.groupby('created_month')[TARGET].median()
    global_fit_median = float(fit_frame[TARGET].median())
    heat_medians_fit = fit_frame.groupby('heat_season')[TARGET].median()
    month_medians_fit = fit_frame.groupby('created_month')[TARGET].median()
    for split_name, part, actual, global_median, heat_medians, month_medians in [
        ('validation', validation, y_validation, global_train_median, heat_medians_train, month_medians_train),
        ('test', test, y_test, global_fit_median, heat_medians_fit, month_medians_fit),
    ]:
        baseline_predictions = {
            'Global median': np.full(len(part), global_median),
            'Heat-season median': part['heat_season'].map(heat_medians).fillna(global_median).to_numpy(),
            'Filing-month median': part['created_month'].map(month_medians).fillna(global_median).to_numpy(),
        }
        for name, prediction in baseline_predictions.items():
            baseline_rows.append({'model': name, 'split': split_name, **metrics(actual, prediction)})
    baseline_results = pd.DataFrame(baseline_rows)

    subgroup_results = _subgroup_metrics(predictions)
    best_model = model_comparison.loc[
        model_comparison['split'].eq('validation')
    ].sort_values(['MAE_hours', 'RMSE_hours']).iloc[0]['model']
    best_test = model_comparison.loc[
        model_comparison['split'].eq('test') & model_comparison['model'].eq(best_model)
    ].iloc[0]
    best_prediction = predictions.loc[predictions['model'].eq(best_model)].copy()
    calibration = (
        best_prediction.assign(prediction_decile=pd.qcut(best_prediction['predicted_hours'], 10, duplicates='drop'))
        .groupby('prediction_decile', observed=True)
        .agg(requests=('actual_hours', 'size'), actual_median_hours=('actual_hours', 'median'), predicted_median_hours=('predicted_hours', 'median'))
        .reset_index()
    )

    # EDA summaries for the dashboard.
    eda_sample = frame.sample(min(50000, len(frame)), random_state=RANDOM_STATE)[
        ['created_dt', TARGET, 'borough', 'heat_season', 'created_year']
    ].rename(columns={TARGET: 'resolution_hours'})
    eda_borough = (
        frame.groupby(['borough', 'heat_season'], observed=True)[TARGET]
        .agg(requests='size', median_hours='median')
        .reset_index()
    )

    # SHAP global and local explanations for the validation-selected model.
    best_bundle = final_models[best_model]
    shap_global, shap_local, shap_example = _compute_shap(
        best_model,
        best_bundle['model'],
        best_bundle['info'],
        apply_rare_levels(test, fit_levels),
    )
    shap_local['model'] = best_model
    shap_global['model'] = best_model

    bundle = {
        'models': final_models,
        'selected_model': best_model,
        'target': TARGET,
        'target_transform': 'log1p; predictions inverse-transformed with expm1',
        'train_target_cap_hours': train_cap,
        'feature_columns': FEATURE_COLUMNS,
        'numeric_features': NUMERIC_FEATURES,
        'categorical_features': CATEGORICAL_FEATURES,
        'rare_levels': fit_levels,
        'feature_defaults': {
            column: (
                float(fit_frame[column].median())
                if column in NUMERIC_FEATURES
                else str(fit_frame[column].mode(dropna=True).iloc[0])
            )
            for column in FEATURE_COLUMNS
        },
        'feature_ranges': {
            column: [float(fit_frame[column].quantile(0.05)), float(fit_frame[column].quantile(0.95))]
            for column in NUMERIC_FEATURES
        },
        'workload_bins': workload_bins,
        'workload_labels': workload_labels,
    }

    joblib.dump(bundle, output_root / 'model_bundle.joblib', compress=3)
    tuning_results.to_csv(output_root / 'tuning_results.csv', index=False)
    model_comparison.to_csv(output_root / 'model_comparison.csv', index=False)
    baseline_results.to_csv(output_root / 'baseline_results.csv', index=False)
    subgroup_results.to_csv(output_root / 'subgroup_metrics.csv', index=False)
    calibration.to_csv(output_root / 'calibration.csv', index=False)
    shap_global.to_csv(output_root / 'shap_global.csv', index=False)
    shap_local.to_csv(output_root / 'shap_local.csv', index=False)
    eda_sample.to_parquet(output_root / 'eda_sample.parquet', index=False)
    eda_borough.to_csv(output_root / 'eda_borough.csv', index=False)
    predictions.to_parquet(output_root / 'test_predictions_all.parquet', index=False)
    best_prediction.to_parquet(output_root / 'test_predictions.parquet', index=False)
    pd.DataFrame({
        'feature': FEATURE_COLUMNS,
        'role': ['filing-time predictor'] * len(FEATURE_COLUMNS),
        'leakage_status': ['allowed at filing time'] * len(FEATURE_COLUMNS),
    }).to_csv(output_root / 'feature_catalog.csv', index=False)

    metadata = {
        'rows_modelled': int(len(frame)),
        'train_rows': int(len(train)),
        'validation_rows': int(len(validation)),
        'test_rows': int(len(test)),
        'train_start': str(train['created_dt'].min()),
        'train_end': str(train['created_dt'].max()),
        'validation_start': str(validation['created_dt'].min()),
        'validation_end': str(validation['created_dt'].max()),
        'test_start': str(test['created_dt'].min()),
        'test_end': str(test['created_dt'].max()),
        'target': TARGET,
        'target_transform': 'log1p(Resolution Hours)',
        'train_only_cap_hours': train_cap,
        'selected_model': best_model,
        'selected_models': list(final_models.keys()),
        'excluded_leaky_columns': [
            'Closed Date', 'Resolution Description', 'Resolution Action Updated Date',
            'Outcome (EDA only)', 'City Daily Volume', 'Building Same Day',
        ],
        'runtime_seconds': time.time() - started,
        'note': 'Validation selected the best candidate from three distinct model families; final test was evaluated once after refitting on train plus validation.',
    }
    (output_root / 'metadata.json').write_text(json.dumps(metadata, indent=2))

    # Static ML-results figure for the notebook and presentation.
    test_comparison = model_comparison.loc[model_comparison['split'].eq('test')].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    x = np.arange(len(test_comparison))
    axes[0].bar(x, test_comparison['MAE_hours'], color='#0072B2')
    axes[0].set_title('Final test MAE: selected three models')
    axes[0].set_ylabel('MAE (hours)')
    axes[0].set_xticks(x, test_comparison['model'], rotation=20, ha='right')
    axes[1].bar(x, test_comparison['RMSE_hours'], color='#D55E00')
    axes[1].set_title('Final test RMSE: selected three models')
    axes[1].set_ylabel('RMSE (hours)')
    axes[1].set_xticks(x, test_comparison['model'], rotation=20, ha='right')
    for axis in axes:
        axis.grid(axis='y', alpha=0.25)
        axis.set_axisbelow(True)
    fig.suptitle('Leakage-aware log-target regression comparison')
    fig.savefig(figure_dir / 'final_model_comparison.png', dpi=350, bbox_inches='tight')
    plt.close(fig)

    print(f'Final ML pipeline completed in {metadata["runtime_seconds"]:.1f} seconds.')
    print(f'Rows: train={len(train):,}, validation={len(validation):,}, test={len(test):,}')
    print(f'Training-only 99.5th percentile cap: {train_cap:.2f} hours')
    print('\nTuning results:')
    print(tuning_results.sort_values(['selection_score', 'MAE_hours']).round(3).to_string(index=False))
    print('\nFinal selected-model comparison:')
    print(model_comparison.round(3).to_string(index=False))
    print('\nMedian baselines:')
    print(baseline_results.round(3).to_string(index=False))
    print(f'\nSelected final model by validation MAE: {best_model}')
    print(f'Test MAE: {best_test["MAE_hours"]:.2f} hours; test RMSE: {best_test["RMSE_hours"]:.2f} hours')

    return {
        'metadata': metadata,
        'tuning_results': tuning_results,
        'model_comparison': model_comparison,
        'baseline_results': baseline_results,
        'subgroup_results': subgroup_results,
        'output_root': output_root,
    }
