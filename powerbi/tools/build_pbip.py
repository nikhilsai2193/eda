"""Generate the NYC311 ML dashboard as a Power BI Project (PBIP: TMDL model + PBIR report).

Run after prepare_powerbi_data.py, from the repo root:
    python powerbi/prepare_powerbi_data.py --artifacts path/to/nyc311_ml_artifacts
    python powerbi/tools/build_pbip.py

Rebuilds NYC311_ML_Dashboard.pbip + its two folders, measures.dax, PRESENTATION_NOTES.md and
report_section.md, with every number taken from powerbi/data. Needs pandas and pyarrow.
"""

from __future__ import annotations

import json
import shutil
import sys
import uuid
from hashlib import md5
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent                       # the powerbi/ folder
BASE_THEME = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "CY24SU10.json"     # Power BI's built-in base theme
CUSTOM_THEME = OUT / "nyc311_theme.json"
NAME = "NYC311_ML_Dashboard"
SM = OUT / f"{NAME}.SemanticModel"
RP = OUT / f"{NAME}.Report"

VC_SCHEMA = "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/visualContainer/2.0.0/schema.json"
PAGE_SCHEMA = "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/page/1.3.0/schema.json"

BLUE, VERMILION, GREEN, ORANGE, GREY = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#8C8C8C"
INK, MUTED, INSIGHT_BG = "#1F2933", "#52606D", "#EAF2FA"


def compute_facts(data: Path) -> dict:
    """Every number quoted in the dashboard text, computed from the data the report loads."""
    import pandas as pd
    perf = pd.read_csv(data / "model_performance.csv")
    models = pd.read_csv(data / "models.csv")
    req = pd.read_csv(data / "requests.csv")
    pred = pd.read_csv(data / "predictions.csv")
    fi = pd.read_csv(data / "feature_importance.csv")
    best, runner = models["model"].iloc[0], models["model"].iloc[1] if len(models) > 1 else None
    test = perf[perf["split"] == "test"].set_index("model")
    val = perf[perf["split"] == "validation"].set_index("model")
    ml_test = test[test["model_type"] == "ML model"]
    base_mae = test.loc[test["model_type"] == "Baseline", "mae_hours"].min()
    imp = (base_mae - ml_test["mae_hours"]) / base_mae * 100
    trees = imp[~imp.index.str.contains("Linear|Ridge", regex=True)]
    d = pred[pred["model"] == best].merge(req, on="request_id")
    dur = d.groupby("duration_bucket").agg(act=("actual_hours", "mean"), pre=("predicted_hours", "mean"),
                                           mae=("absolute_error_hours", "mean"))
    boro = d.groupby("borough")["absolute_error_hours"].mean().sort_values()
    month = d.groupby("created_month")["absolute_error_hours"].mean().sort_values(ascending=False)
    work = d.groupby("workload_band")["absolute_error_hours"].mean()
    fi_model = best if best in set(fi["model"]) else fi["model"].iloc[0]
    perm = fi[(fi["model"] == fi_model) & fi["method"].str.startswith("Permutation")]
    if perm.empty:
        perm = fi[fi["model"] == fi_model]
    grp = perm.groupby("feature_group")["share_of_total_pct"].sum()
    top = perm.sort_values("importance", ascending=False)["feature"].tolist()
    mname = lambda m: pd.Timestamp(m).strftime("%b %Y")
    boro.index = [("the Bronx" if b == "Bronx" else b) for b in boro.index]
    f = {
        "best": best, "best_short": best.split(" (")[0], "runner": runner,
        "runner_short": runner.split(" (")[0] if runner else "",
        "best_test": ml_test.loc[best, "mae_hours"], "best_val": val["mae_hours"].get(best),
        "runner_test": ml_test["mae_hours"].get(runner), "runner_val": val["mae_hours"].get(runner),
        "base_mae": base_mae, "improve": imp[best], "best_r2": ml_test.loc[best, "r2"],
        "tree_min": trees.min(), "tree_max": trees.max(), "all_beat": bool((imp > 0).all()),
        "lowest_test": ml_test["mae_hours"].idxmin(),
        "n_requests": req["request_id"].nunique(), "n_inputs": perm["feature"].nunique(),
        "within24": (d["absolute_error_hours"] <= 24).mean() * 100,
        "within12": (d["absolute_error_hours"] <= 12).mean() * 100,
        "bias": d["residual_hours"].mean(),
        "quick_act": dur.loc["0-24h", "act"], "quick_pre": dur.loc["0-24h", "pre"],
        "long_act": dur.loc["72-168h", "act"], "long_pre": dur.loc["72-168h", "pre"], "long_mae": dur.loc["72-168h", "mae"],
        "boro_lo": boro.index[0], "boro_lo_v": boro.iloc[0], "boro_hi": boro.index[-1], "boro_hi_v": boro.iloc[-1],
        "boro_hi2": boro.index[-2], "boro_hi2_v": boro.iloc[-2],
        "m1": mname(month.index[0]), "m1_v": month.iloc[0], "m2": mname(month.index[1]), "m2_v": month.iloc[1],
        "work_hi": work.get("High"), "fi_model": fi_model,
        "bw_share": grp.get("Building history", 0) + grp.get("City and borough workload", 0),
        "top1": PLAIN.get(top[0], top[0][0].lower() + top[0][1:]), "top2": PLAIN.get(top[1], top[1][0].lower() + top[1][1:]),
    }
    # The three strongest inputs HPD can act on (building history and workload, not calendar or location).
    actionable = perm[perm["feature_group"].isin(["Building history", "City and borough workload"])]
    f["act"] = [PLAIN.get(x, x) for x in actionable.sort_values("importance", ascending=False)["feature"].head(3)]
    # Wording that stays true whether or not the chosen model beats the best simple rule on test.
    base_val = val.loc[val["model_type"] == "Baseline", "mae_hours"].min()
    f["base_val"] = base_val
    f["improve_val"] = (base_val - f["best_val"]) / base_val * 100
    f["beats"] = bool(f["improve"] > 0)
    f["vs"] = f"{f['improve']:.1f}% better" if f["beats"] else f"{-f['improve']:.1f}% worse"
    if trees.min() > 0:
        f["tree_phrase"] = f"Tree models beat the simple rules by {trees.min():.1f}% to {trees.max():.1f}%."
    elif trees.max() <= 0:
        f["tree_phrase"] = (f"On the test months no model beats the best simple rule: tree models are "
                            f"{-trees.max():.1f}% to {-trees.min():.1f}% worse.")
    else:
        f["tree_phrase"] = (f"Only some tree models beat the best simple rule on test "
                            f"({trees.min():+.1f}% to {trees.max():+.1f}%).")
    f["r2_phrase"] = (f"R² is modest ({f['best_r2']:.2f}): much of the wait depends on things not known when the "
                      "complaint is filed." if f["best_r2"] > 0 else
                      f"R² is below zero on test ({f['best_r2']:.2f}): in squared-error terms the model does worse "
                      "than always predicting the average wait.")
    return f


PLAIN = {
    "city_volume_before": "citywide request volume before filing",
    "building_prior_365d": "the building's requests in the past year",
    "building_same_day_before": "the building's earlier requests that day",
    "building_history_bucket": "how complaint-prone the building is",
    "created_weekday": "day of the week",
    "problem_detail": "problem detail",
    "Building Open Now": "requests already open for the building",
    "City Open Backlog": "citywide backlog of open requests",
    "City Volume Prev 24h": "citywide volume in the last 24 hours",
    "Borough Recent Log Hours 7d": "how fast the borough closed requests this week",
}


def gid(seed: str) -> str:
    """Stable 20-hex id (so reruns produce identical files)."""
    return md5(seed.encode()).hexdigest()[:20]


def tag(seed: str) -> str:
    return str(uuid.UUID(md5(("lt" + seed).encode()).hexdigest()))


def write(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, (dict, list)):
        content = json.dumps(content, indent=2, ensure_ascii=False)
    path.write_text(content, encoding="utf-8")


# =====================================================================
# Semantic model (TMDL)
# =====================================================================

# (name, tmdl dataType, M type, formatString or None, summarizeBy, extra lines)
TABLES = {
    "models": [
        ("model", "string", "type text", None, "none", []),
        ("model_short", "string", "type text", None, "none", ["sortByColumn: model_order"]),
        ("is_best_model", "boolean", "bool", None, "none", []),
        ("model_order", "int64", "Int64.Type", "0", "none", ["isHidden"]),
    ],
    "requests": [
        ("request_id", "int64", "Int64.Type", "0", "none", []),
        ("created_date", "dateTime", "type date", "yyyy-mm-dd", "none", []),
        ("created_month", "dateTime", "type date", "mmm yyyy", "none", []),
        ("created_hour", "int64", "Int64.Type", "0", "none", []),
        ("weekday", "string", "type text", None, "none", ["sortByColumn: weekday_num"]),
        ("weekday_num", "int64", "Int64.Type", "0", "none", ["isHidden"]),
        ("borough", "string", "type text", None, "none", []),
        ("heat_season", "string", "type text", None, "none", []),
        ("workload_band", "string", "type text", None, "none", ["sortByColumn: workload_order"]),
        ("workload_order", "int64", "Int64.Type", "0", "none", ["isHidden"]),
        ("duration_bucket", "string", "type text", None, "none", ["sortByColumn: duration_order"]),
        ("duration_order", "int64", "Int64.Type", "0", "none", ["isHidden"]),
        ("city_volume_before", "int64", "Int64.Type", "#,0", "none", []),
        ("building_prior_365d", "int64", "Int64.Type", "#,0", "none", []),
        ("actual_hours", "double", "type number", "0.0", "none", []),
    ],
    "predictions": [
        ("request_id", "int64", "Int64.Type", "0", "none", []),
        ("model", "string", "type text", None, "none", []),
        ("predicted_hours", "double", "type number", "0.0", "none", []),
        ("residual_hours", "double", "type number", "0.0", "none", []),
        ("absolute_error_hours", "double", "type number", "0.0", "none", []),
        ("direction", "string", "type text", None, "none", []),
        ("error_band", "string", "type text", None, "none", []),
    ],
    "scatter_sample": [
        ("request_id", "int64", "Int64.Type", "0", "none", []),
        ("model", "string", "type text", None, "none", []),
        ("borough", "string", "type text", None, "none", []),
        ("heat_season", "string", "type text", None, "none", []),
        ("duration_bucket", "string", "type text", None, "none", []),
        ("actual_hours", "double", "type number", "0.0", "none", []),
        ("predicted_hours", "double", "type number", "0.0", "none", []),
        ("absolute_error_hours", "double", "type number", "0.0", "none", []),
        ("actual_hours_capped_240", "double", "type number", "0.0", "none", []),
    ],
    "model_performance": [
        ("model", "string", "type text", None, "none", []),
        ("model_type", "string", "type text", None, "none", []),
        ("split", "string", "type text", None, "none", []),
        ("n_rows", "int64", "Int64.Type", "#,0", "none", []),
        ("mae_hours", "double", "type number", "0.00", "none", []),
        ("rmse_hours", "double", "type number", "0.00", "none", []),
        ("r2", "double", "type number", "0.000", "none", []),
        ("median_ae_hours", "double", "type number", "0.00", "none", []),
        ("log_rmse", "double", "type number", "0.000", "none", []),
        ("is_best_model", "boolean", "bool", None, "none", []),
        ("improvement_vs_best_baseline_pct", "double", "type number", "0.0", "none", []),
        ("test_mae_rank", "double", "type number", "0", "none", []),
        ("validation_rank", "double", "type number", "0", "none", []),
    ],
    "subgroup_errors": [
        ("model", "string", "type text", None, "none", []),
        ("dimension", "string", "type text", None, "none", []),
        ("group", "string", "type text", None, "none", ["sortByColumn: group_order"]),
        ("requests", "int64", "Int64.Type", "#,0", "none", []),
        ("mae_hours", "double", "type number", "0.00", "none", []),
        ("rmse_hours", "double", "type number", "0.00", "none", []),
        ("median_ae_hours", "double", "type number", "0.00", "none", []),
        ("group_order", "int64", "Int64.Type", "0", "none", ["isHidden"]),
        ("is_best_model", "boolean", "bool", None, "none", []),
    ],
    "feature_importance": [
        ("model", "string", "type text", None, "none", []),
        ("method", "string", "type text", None, "none", []),
        ("feature", "string", "type text", None, "none", []),
        ("importance", "double", "type number", "0.0000", "none", []),
        ("importance_std", "double", "type number", "0.0000", "none", []),
        ("feature_group", "string", "type text", None, "none", []),
        ("rank", "int64", "Int64.Type", "0", "none", []),
        ("top_15", "string", "type text", None, "none", []),
        ("share_of_total_pct", "double", "type number", "0.0", "none", []),
    ],
}

# Columns that are blank on some rows in the CSV (turned into nulls before typing).
NULLABLE = {
    "model_performance": ["improvement_vs_best_baseline_pct", "test_mae_rank", "validation_rank"],
    "feature_importance": ["importance_std"],
}

MEASURES = {
    "predictions": [
        ("Test Requests", "#,0", "DISTINCTCOUNT ( predictions[request_id] )"),
        ("MAE (h)", "0.0", "AVERAGE ( predictions[absolute_error_hours] )"),
        ("RMSE (h)", "0.0", "SQRT ( AVERAGEX ( predictions, predictions[residual_hours] ^ 2 ) )"),
        ("Median Abs Error (h)", "0.0", "MEDIAN ( predictions[absolute_error_hours] )"),
        ("Avg Actual (h)", "0.0", "AVERAGEX ( predictions, RELATED ( requests[actual_hours] ) )"),
        ("Avg Predicted (h)", "0.0", "AVERAGE ( predictions[predicted_hours] )"),
        ("Median Actual (h)", "0.0", "MEDIANX ( predictions, RELATED ( requests[actual_hours] ) )"),
        ("Median Predicted (h)", "0.0", "MEDIAN ( predictions[predicted_hours] )"),
        ("Bias (h)", "0.0", "AVERAGE ( predictions[residual_hours] )"),
        ("% Within 12 h", "0%",
         "DIVIDE (\n    CALCULATE ( COUNTROWS ( predictions ), predictions[absolute_error_hours] <= 12 ),\n    COUNTROWS ( predictions )\n)"),
        ("% Within 24 h", "0%",
         "DIVIDE (\n    CALCULATE ( COUNTROWS ( predictions ), predictions[absolute_error_hours] <= 24 ),\n    COUNTROWS ( predictions )\n)"),
        ("% Under-predicted", "0%",
         "DIVIDE (\n    CALCULATE ( COUNTROWS ( predictions ), predictions[direction] = \"Under\" ),\n    COUNTROWS ( predictions )\n)"),
        ("Share of Requests", "0.0%",
         "DIVIDE (\n    COUNTROWS ( predictions ),\n    CALCULATE ( COUNTROWS ( predictions ), ALLSELECTED ( predictions[error_band] ) )\n)"),
        ("MAE Chosen Model (h)", "0.00", "CALCULATE ( [MAE (h)], models[is_best_model] = TRUE () )"),
        ("MAE Runner-up (h)", "0.00", "CALCULATE ( [MAE (h)], models[is_best_model] = FALSE () )"),
        ("Runner-up minus Chosen (h)", "0.00", "[MAE Runner-up (h)] - [MAE Chosen Model (h)]"),
        ("Title - Accuracy", None,
         "SELECTEDVALUE ( models[model_short], \"Both models\" )\n    & \": within 24 h for \" & FORMAT ( [% Within 24 h], \"0%\" )\n    & \" of requests, average miss \" & FORMAT ( [MAE (h)], \"0.0\" ) & \" h\""),
    ],
    "model_performance": [
        ("Best Model", None,
         "CALCULATE (\n    SELECTEDVALUE ( model_performance[model] ),\n    REMOVEFILTERS ( model_performance ),\n    model_performance[is_best_model] = TRUE (),\n    model_performance[split] = \"test\"\n)"),
        ("Best Model MAE (h)", "0.0",
         "CALCULATE (\n    MIN ( model_performance[mae_hours] ),\n    REMOVEFILTERS ( model_performance ),\n    model_performance[is_best_model] = TRUE (),\n    model_performance[split] = \"test\"\n)"),
        ("Best Model Validation MAE (h)", "0.0",
         "CALCULATE (\n    MIN ( model_performance[mae_hours] ),\n    REMOVEFILTERS ( model_performance ),\n    model_performance[is_best_model] = TRUE (),\n    model_performance[split] = \"validation\"\n)"),
        ("Best Baseline MAE (h)", "0.0",
         "CALCULATE (\n    MIN ( model_performance[mae_hours] ),\n    REMOVEFILTERS ( model_performance ),\n    model_performance[model_type] = \"Baseline\",\n    model_performance[split] = \"test\"\n)"),
        ("Improvement vs Baseline", "0.0%",
         "DIVIDE ( [Best Baseline MAE (h)] - [Best Model MAE (h)], [Best Baseline MAE (h)] )"),
        ("Selected MAE (h)", "0.0", "AVERAGE ( model_performance[mae_hours] )"),
        ("Bar Colour", None,
         f"VAR t = SELECTEDVALUE ( model_performance[model_type] )\nVAR isBest = SELECTEDVALUE ( model_performance[is_best_model] )\nRETURN\n    SWITCH ( TRUE (), t = \"Baseline\", \"{GREY}\", isBest = TRUE (), \"{VERMILION}\", \"{BLUE}\" )"),
        ("Title - Headline", None,
         "[Best Model]\n    & IF ( [Improvement vs Baseline] > 0, \" beats the best simple baseline by \", \" trails the best simple baseline by \" )\n    & FORMAT ( ABS ( [Improvement vs Baseline] ), \"0.0%\" )\n    & \" (\" & FORMAT ( [Best Model MAE (h)], \"0.0\" ) & \" h vs \"\n    & FORMAT ( [Best Baseline MAE (h)], \"0.0\" ) & \" h average error)\""),
    ],
    "subgroup_errors": [
        ("Group MAE (h)", "0.0", "AVERAGE ( subgroup_errors[mae_hours] )"),
    ],
    "feature_importance": [
        ("Total Importance", "0.000", "SUM ( feature_importance[importance] )"),
        ("Importance Share", "0.0%", "DIVIDE ( SUM ( feature_importance[share_of_total_pct] ), 100 )"),
    ],
}


def tmdl_name(n: str) -> str:
    return n if n.replace("_", "").isalnum() and not n[0].isdigit() else "'" + n.replace("'", "''") + "'"


def m_query(table: str) -> str:
    cols = TABLES[table]
    typed = [f'{{"{c}", {mt}}}' for c, _, mt, *_ in cols if mt != "bool"]
    bools = [c for c, _, mt, *_ in cols if mt == "bool"]
    lines = [
        "let",
        f'    Source = Csv.Document(File.Contents(DataFolder & "{table}.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),',
        "    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),",
    ]
    step = "Promoted"
    if table in NULLABLE:
        lst = ", ".join(f'"{c}"' for c in NULLABLE[table])
        lines.append(f'    Blanks = Table.ReplaceValue({step}, "", null, Replacer.ReplaceValue, {{{lst}}}),')
        step = "Blanks"
    lines.append(f'    Typed = Table.TransformColumnTypes({step}, {{{", ".join(typed)}}}, "en-US"),')
    step = "Typed"
    if bools:
        conv = ", ".join(f'{{"{c}", each _ = "True", type logical}}' for c in bools)
        lines.append(f"    Bools = Table.TransformColumns({step}, {{{conv}}}),")
        step = "Bools"
    lines[-1] = lines[-1].rstrip(",")
    lines += ["in", f"    {step}"]
    return "\n".join(lines)


def table_tmdl(table: str) -> str:
    out = [f"table {table}", f"\tlineageTag: {tag(table)}", ""]
    for name, measure_fmt, expr in [(m[0], m[1], m[2]) for m in MEASURES.get(table, [])]:
        body = "\n".join("\t\t\t" + ln for ln in expr.split("\n"))
        out.append(f"\tmeasure {tmdl_name(name)} = ```\n{body}\n\t\t\t```")
        if measure_fmt:
            out.append(f"\t\tformatString: {measure_fmt}")
        out.append(f"\t\tlineageTag: {tag(table + '.' + name)}")
        out.append("")
    for name, dtype, _mt, fmt, summ, extra in TABLES[table]:
        out.append(f"\tcolumn {tmdl_name(name)}")
        out.append(f"\t\tdataType: {dtype}")
        if fmt:
            out.append(f"\t\tformatString: {fmt}")
        out.append(f"\t\tlineageTag: {tag(table + '.' + name + '.col')}")
        out.append(f"\t\tsummarizeBy: {summ}")
        out.append(f"\t\tsourceColumn: {name}")
        out.extend(f"\t\t{e}" for e in extra)
        out.append("")
        out.append("\t\tannotation SummarizationSetBy = User")
        if dtype == "dateTime":
            out.append("")
            out.append("\t\tannotation UnderlyingDateTimeDataType = Date")
        out.append("")
    src = "\n".join("\t\t\t\t" + ln for ln in m_query(table).split("\n"))
    out.append(f"\tpartition {table} = m")
    out.append("\t\tmode: import")
    out.append("\t\tsource =")
    out.append(src)
    out.append("")
    out.append("\tannotation PBI_ResultType = Table")
    out.append("")
    return "\n".join(out)


def build_model() -> None:
    write(SM / "definition.pbism", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/semanticModel/definitionProperties/1.0.0/schema.json",
        "version": "4.0",
        "settings": {},
    })
    write(SM / ".platform", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/gitIntegration/platformProperties/2.0.0/schema.json",
        "metadata": {"type": "SemanticModel", "displayName": NAME},
        "config": {"version": "2.0", "logicalId": tag("sm-logical")},
    })
    d = SM / "definition"
    write(d / "database.tmdl", "database\n\tcompatibilityLevel: 1567\n")
    order = ["DataFolder"] + list(TABLES)
    model = [
        "model Model",
        "\tculture: en-US",
        "\tdefaultPowerBIDataSourceVersion: powerBI_V3",
        "\tsourceQueryCulture: en-US",
        "\tdataAccessOptions",
        "\t\tlegacyRedirects",
        "\t\treturnErrorValuesAsNull",
        "",
        "annotation __PBI_TimeIntelligenceEnabled = 0",
        "",
        f"annotation PBI_QueryOrder = {json.dumps(order)}",
        "",
    ] + [f"ref table {t}" for t in TABLES] + [""]
    write(d / "model.tmdl", "\n".join(model))
    write(d / "expressions.tmdl",
          'expression DataFolder = "C:\\eda\\powerbi\\data\\" meta [IsParameterQuery = true, Type = "Text", IsParameterQueryRequired = true]\n'
          f"\tlineageTag: {tag('DataFolder')}\n\n\tannotation PBI_ResultType = Text\n")
    rels = [
        ("predictions.request_id", "requests.request_id"),
        ("predictions.model", "models.model"),
        ("scatter_sample.model", "models.model"),
    ]
    rel_text = "\n".join(
        f"relationship {tag('rel' + a)}\n\tfromColumn: {a}\n\ttoColumn: {b}\n" for a, b in rels)
    write(d / "relationships.tmdl", rel_text)
    for t in TABLES:
        write(d / "tables" / f"{t}.tmdl", table_tmdl(t))


# =====================================================================
# Report (PBIR)
# =====================================================================

def lit(v: str) -> dict:
    return {"expr": {"Literal": {"Value": v}}}


def s(text: str) -> dict:          # string literal
    return lit("'" + text.replace("'", "''") + "'")


def num(n) -> dict:
    return lit(f"{n}D")


def color(hexv: str) -> dict:
    return {"solid": {"color": s(hexv)}}


def col(e, p):
    return {"Column": {"Expression": {"SourceRef": {"Entity": e}}, "Property": p}}


def meas(e, p):
    return {"Measure": {"Expression": {"SourceRef": {"Entity": e}}, "Property": p}}


def avg(e, p):
    return {"Aggregation": {"Expression": col(e, p), "Function": 1}}


def proj(field: dict, display: str | None = None) -> dict:
    if "Column" in field:
        e, p = field["Column"]["Expression"]["SourceRef"]["Entity"], field["Column"]["Property"]
        qr, nq = f"{e}.{p}", p
    elif "Measure" in field:
        e, p = field["Measure"]["Expression"]["SourceRef"]["Entity"], field["Measure"]["Property"]
        qr, nq = f"{e}.{p}", p
    else:
        c = field["Aggregation"]["Expression"]["Column"]
        e, p = c["Expression"]["SourceRef"]["Entity"], c["Property"]
        qr, nq = f"Avg({e}.{p})", f"Average of {p}"
    out = {"field": field, "queryRef": qr, "nativeQueryRef": nq}
    if display:
        out["displayName"] = display
    return out


def roles(**kw) -> dict:
    return {r: {"projections": [proj(*f) if isinstance(f, tuple) else proj(f) for f in fs]} for r, fs in kw.items()}


def sort(field: dict, direction: str = "Descending") -> dict:
    return {"sort": [{"field": field, "direction": direction}], "isDefaultSort": False}


def in_condition(entity: str, prop: str, values: list[str]) -> dict:
    return {
        "Version": 2,
        "From": [{"Name": "t", "Entity": entity, "Type": 0}],
        "Where": [{"Condition": {"In": {
            "Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "t"}}, "Property": prop}}],
            "Values": [[{"Literal": {"Value": "'" + v.replace("'", "''") + "'"}}] for v in values],
        }}}],
    }


def cat_filter(seed: str, entity: str, prop: str, values: list[str], hidden: bool = False) -> dict:
    f = {
        "name": gid("filter" + seed),
        "field": col(entity, prop),
        "type": "Categorical",
        "filter": in_condition(entity, prop, values),
        "howCreated": "User",
    }
    if hidden:
        f["isHiddenInViewMode"] = True
    return f


def chrome(title: str | None = None, bg: str | None = None, border: bool = True) -> dict:
    vco = {
        "padding": [{"properties": {k: num(12) for k in ("top", "bottom", "left", "right")}}],
        "background": [{"properties": {"show": lit("true"), "color": color(bg or "#FFFFFF"), "transparency": num(0)}}],
        "border": [{"properties": {"show": lit("true" if border else "false"), "color": color("#E4E7EB"), "radius": num(8)}}],
    }
    if title is None:
        vco["title"] = [{"properties": {"show": lit("false")}}]
    else:
        vco["title"] = [{"properties": {"show": lit("true"), "text": s(title), "fontSize": num(11),
                                        "bold": lit("true"), "fontColor": color(INK)}}]
    return vco


class Page:
    def __init__(self, key: str, display: str):
        self.name = gid("page" + key)
        self.key = key
        self.display = display
        self.visuals: list[dict] = []
        self.interactions: list[dict] = []
        self.z = 0

    def add(self, key: str, x, y, w, h, visual: dict, filters: list | None = None) -> str:
        name = gid(self.key + key)
        self.z += 1000
        vc = {
            "$schema": VC_SCHEMA,
            "name": name,
            "position": {"x": x, "y": y, "z": self.z, "height": h, "width": w, "tabOrder": self.z},
            "visual": visual,
        }
        if filters:
            vc["filterConfig"] = {"filters": filters}
        self.visuals.append(vc)
        return name

    # ---------- visual builders ----------
    def text(self, key, x, y, w, h, runs: list[list[tuple]], bg: str | None = None, border=False):
        """runs: list of paragraphs, each a list of (text, size_pt, bold, colour)."""
        paragraphs = []
        for para in runs:
            paragraphs.append({"textRuns": [
                {"value": t, "textStyle": {"fontSize": f"{size}pt", "color": c,
                                           **({"fontWeight": "bold"} if bold else {})}}
                for t, size, bold, c in para]})
        vco = {
            "padding": [{"properties": {k: num(10 if bg else 0) for k in ("top", "bottom", "left", "right")}}],
            "background": [{"properties": {"show": lit("true" if bg else "false"),
                                           **({"color": color(bg), "transparency": num(0)} if bg else {})}}],
            "border": [{"properties": {"show": lit("true" if border else "false"),
                                       **({"color": color("#C9DCF0"), "radius": num(8)} if border else {})}}],
        }
        return self.add(key, x, y, w, h, {
            "visualType": "textbox",
            "objects": {"general": [{"properties": {"paragraphs": paragraphs}}]},
            "visualContainerObjects": vco,
            "drillFilterOtherVisuals": True,
        })

    def header(self, title: str, subtitle: str):
        self.text("title", 24, 12, 840, 40, [[(title, 22, True, INK)]])
        self.text("subtitle", 24, 52, 840, 26, [[(subtitle, 11, False, MUTED)]])
        self.add("nav", 880, 20, 376, 48, {
            "visualType": "pageNavigator",
            "visualContainerObjects": {
                "padding": [{"properties": {k: num(0) for k in ("top", "bottom", "left", "right")}}],
                "background": [{"properties": {"show": lit("false")}}],
                "border": [{"properties": {"show": lit("false")}}],
                "title": [{"properties": {"show": lit("false")}}],
            },
            "drillFilterOtherVisuals": True,
        })

    def insight(self, text: str, h: int = 84):
        self.text("insight", 24, 720 - h - 12, 1232, h,
                  [[("What this means:  ", 12, True, BLUE), (text, 12, False, INK)]],
                  bg=INSIGHT_BG, border=True)

    def cards(self, key, x, y, w, h, fields: list[tuple]):
        return self.add(key, x, y, w, h, {
            "visualType": "cardVisual",
            "query": {"queryState": roles(Data=fields)},
            "objects": {
                "value": [{"properties": {"fontSize": num(26), "fontColor": color(INK)}, "selector": {"id": "default"}}],
                "label": [{"properties": {"fontSize": num(11), "fontColor": color(MUTED)}, "selector": {"id": "default"}}],
            },
            "visualContainerObjects": chrome(None),
            "drillFilterOtherVisuals": True,
        })

    def slicer(self, key, x, y, w, h, entity, prop, header, mode="Basic", single=False,
               default: str | None = None, sync: str | None = None):
        objects = {
            "data": [{"properties": {"mode": s(mode)}}],
            "header": [{"properties": {"show": lit("true"), "text": s(header), "fontColor": color(INK)}}],
        }
        if single:
            objects["selection"] = [{"properties": {"singleSelect": lit("true")}}]
        if default:
            objects["general"] = [{"properties": {"filter": {"filter": in_condition(entity, prop, [default])}}}]
        vis = {
            "visualType": "slicer",
            "query": {"queryState": roles(Values=[col(entity, prop)])},
            "objects": objects,
            "visualContainerObjects": chrome(None),
            "drillFilterOtherVisuals": True,
        }
        if sync:
            vis["syncGroup"] = {"groupName": sync, "fieldChanges": True, "filterChanges": True}
        return self.add(key, x, y, w, h, vis)

    def chart(self, key, x, y, w, h, vtype, title, query_roles: dict, sort_def=None,
              objects=None, filters=None):
        q = {"queryState": roles(**query_roles)}
        if sort_def:
            q["sortDefinition"] = sort_def
        vis = {
            "visualType": vtype,
            "query": q,
            "objects": objects or {},
            "visualContainerObjects": chrome(title),
            "drillFilterOtherVisuals": True,
        }
        return self.add(key, x, y, w, h, vis, filters)

    def dump(self) -> None:
        base = RP / "definition" / "pages" / self.name
        page = {
            "$schema": PAGE_SCHEMA,
            "name": self.name,
            "displayName": self.display,
            "displayOption": "FitToPage",
            "height": 720,
            "width": 1280,
        }
        if self.interactions:
            page["visualInteractions"] = self.interactions
        write(base / "page.json", page)
        for v in self.visuals:
            write(base / "visuals" / v["name"] / "visual.json", v)


def labels_on(decimals: int = 1) -> dict:
    return {"labels": [{"properties": {"show": lit("true"), "labelDisplayUnits": num(1),
                                       "labelPrecision": lit(f"{decimals}L")}}]}


def single_colour(c: str) -> list:
    return [{"properties": {"fill": color(c)}}]


MP, PR, RQ, MD, SC, SG, FI = ("model_performance", "predictions", "requests", "models",
                              "scatter_sample", "subgroup_errors", "feature_importance")


def build_report() -> None:
    F = compute_facts(OUT / "data")
    SUB = (f"Held-out test set: {F['n_requests']:,} NYC heating requests filed Dec 2025 - Oct 2026 "
           "(split by time, never seen in training)")
    write(RP / "definition.pbir", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definitionProperties/2.0.0/schema.json",
        "version": "4.0",
        "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}},
    })
    write(RP / ".platform", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/gitIntegration/platformProperties/2.0.0/schema.json",
        "metadata": {"type": "Report", "displayName": NAME},
        "config": {"version": "2.0", "logicalId": tag("rp-logical")},
    })
    static = RP / "StaticResources"
    (static / "SharedResources" / "BaseThemes").mkdir(parents=True, exist_ok=True)
    shutil.copy(BASE_THEME, static / "SharedResources" / "BaseThemes" / "CY24SU10.json")
    (static / "RegisteredResources").mkdir(parents=True, exist_ok=True)
    shutil.copy(CUSTOM_THEME, static / "RegisteredResources" / "nyc311_theme.json")

    write(RP / "definition" / "version.json", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/versionMetadata/1.0.0/schema.json",
        "version": "2.0.0",
    })
    write(RP / "definition" / "report.json", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/report/1.2.0/schema.json",
        "themeCollection": {
            "baseTheme": {"name": "CY24SU10", "reportVersionAtImport": "5.61", "type": "SharedResources"},
            "customTheme": {"name": "nyc311_theme.json", "reportVersionAtImport": "5.61", "type": "RegisteredResources"},
        },
        "layoutOptimization": "None",
        "resourcePackages": [
            {"name": "RegisteredResources", "type": "RegisteredResources",
             "items": [{"name": "nyc311_theme.json", "path": "nyc311_theme.json", "type": "CustomTheme"}]},
            {"name": "SharedResources", "type": "SharedResources",
             "items": [{"name": "CY24SU10", "path": "BaseThemes/CY24SU10.json", "type": "BaseTheme"}]},
        ],
        "settings": {
            "useStylableVisualContainerHeader": True,
            "defaultDrillFilterOtherVisuals": True,
            "allowChangeFilterTypes": True,
            "useEnhancedTooltips": True,
            "useDefaultAggregateDisplayName": True,
        },
    })

    pages = []

    # ---------------- Page 1 ----------------
    p = Page("p1", "1. Model Performance")
    p.header("Can we predict how long a heating complaint takes to close?", SUB)
    p.cards("cards", 24, 92, 1232, 112, [
        (meas(MP, "Best Model MAE (h)"), f"Chosen model ({F['best_short']}): test error (hours)"),
        (meas(MP, "Best Baseline MAE (h)"), "Best simple rule: average error (hours)"),
        (meas(MP, "Improvement vs Baseline"),
         "Improvement over the simple rule" if F["beats"] else "Improvement over the simple rule (negative = worse)"),
        (meas(PR, "Test Requests"), "Test requests scored"),
    ])
    bar = p.chart("bar", 24, 216, 700, 400, "barChart",
                  "Average error on test requests, hours (lower is better). Grey = simple rules, orange = chosen model (lowest validation error)",
                  {"Category": [col(MP, "model")], "Y": [(meas(MP, "Selected MAE (h)"), "Average error (h)")]},
                  sort_def=sort(meas(MP, "Selected MAE (h)"), "Ascending"),
                  objects={
                      **labels_on(1),
                      "dataPoint": [{"properties": {"fill": {"solid": {"color": {"expr": meas(MP, "Bar Colour")}}}},
                                     "selector": {"data": [{"dataViewWildcard": {"matchingOption": 1}}]}}],
                      "categoryAxis": [{"properties": {"showAxisTitle": lit("false")}}],
                      "valueAxis": [{"properties": {"showAxisTitle": lit("false")}}],
                  },
                  filters=[cat_filter("p1bar", MP, "split", ["test"], hidden=True)])
    table = p.chart("table", 736, 216, 520, 316, "tableEx",
                    "All models and baselines (choose validation or test below)",
                    {"Values": [(col(MP, "model"), "Model"), (col(MP, "model_type"), "Type"),
                                (col(MP, "mae_hours"), "MAE (h)"), (col(MP, "rmse_hours"), "RMSE (h)"),
                                (col(MP, "r2"), "R²"), (col(MP, "median_ae_hours"), "Median error (h)")]},
                    sort_def=sort(col(MP, "mae_hours"), "Ascending"),
                    objects={
                        "columnHeaders": [{"properties": {"columnAdjustment": s("growToFit")}}],
                        "values": [{"properties": {"backColor": {"solid": {"color": {"expr": {"FillRule": {
                            "Input": {"Aggregation": {"Expression": col(MP, "mae_hours"), "Function": 3}},
                            "FillRule": {"linearGradient2": {
                                "min": {"color": {"Literal": {"Value": "'#CFE3F2'"}}},
                                "max": {"color": {"Literal": {"Value": "'#FFFFFF'"}}},
                                "nullColoringStrategy": {"strategy": {"Literal": {"Value": "'asZero'"}}}}}}}}}}},
                            "selector": {"data": [{"dataViewWildcard": {"matchingOption": 1}}],
                                         "metadata": f"{MP}.mae_hours"}}],
                    })
    split = p.slicer("split", 736, 540, 520, 76, MP, "split", "Data split for the table", mode="Dropdown",
                     single=True, default="test")
    p.interactions.append({"source": split, "target": bar, "type": "NoFilter"})
    gap = (F["runner_val"] - F["best_val"]) if F["runner_val"] == F["runner_val"] and F["runner_val"] is not None else None
    tie = (f" {F['runner_short']} is runner-up, {gap:.2f} h behind on validation." if gap is not None else "")
    lowest = ("" if F["lowest_test"] == F["best"] else
              f" ({F['lowest_test']} edges it on the test set, but choosing on test would leak it, so we keep the validation choice.)")
    val_note = ("" if F["beats"] else
                f" On validation it was {F['improve_val']:.1f}% better than the best simple rule, so that edge did not "
                "carry over to the later test months.")
    p.insight(f"We chose {F['best_short']} because it has the lowest validation error ({F['best_val']:.1f} h).{tie} "
              f"On the untouched test set it misses by {F['best_test']:.1f} h on average vs {F['base_mae']:.1f} h for the "
              f"best simple rule, {F['vs']}.{val_note} {F['tree_phrase']}{lowest} {F['r2_phrase']}", h=84)
    pages.append(p)

    # ---------------- Page 2 ----------------
    p = Page("p2", "2. Prediction Errors")
    p.header("How close is a single prediction to the real wait?", SUB)
    p.slicer("model", 24, 92, 220, 124, MD, "model_short", "Model", mode="Basic", single=True,
             default=F["best_short"], sync="ModelSync")
    p.slicer("borough", 24, 224, 220, 80, RQ, "borough", "Borough", mode="Dropdown", sync="BoroughSync")
    p.text("note", 24, 316, 220, 300, [
        [("How to read this page", 12, True, INK)],
        [("The scatter shows a random 4,000 test requests for the selected model. Points on the diagonal "
          "would be perfect predictions.", 10, False, MUTED)],
        [("Actual hours are capped at 240 on the scatter so the axis stays readable; a few requests take months.",
          10, False, MUTED)],
        [("Bias above zero means the model predicts shorter waits than really happen.", 10, False, MUTED)],
    ], bg="#FFFFFF", border=True)
    p.cards("cards", 256, 92, 1000, 112, [
        (meas(PR, "% Within 24 h"), "Predictions within 24 h"),
        (meas(PR, "% Within 12 h"), "Predictions within 12 h"),
        (meas(PR, "MAE (h)"), "Average error (h)"),
        (meas(PR, "Bias (h)"), "Bias: average under-prediction (h)"),
    ])
    p.chart("scatter", 256, 216, 488, 400, "scatterChart",
            "Predicted vs actual hours (sample of 4,000 per model)",
            {"Category": [(col(SC, "request_id"), "Request")],
             "Series": [(col(SC, "duration_bucket"), "Actual wait")],
             "X": [(avg(SC, "actual_hours_capped_240"), "Actual hours (capped at 240)")],
             "Y": [(avg(SC, "predicted_hours"), "Predicted hours")]},
            objects={"legend": [{"properties": {"show": lit("true"), "position": s("Top")}}]})
    p.chart("avgcmp", 756, 216, 500, 196, "clusteredColumnChart",
            "Average actual vs predicted hours, by how long requests really took",
            {"Category": [(col(RQ, "duration_bucket"), "Actual wait")],
             "Y": [(meas(PR, "Avg Actual (h)"), "Actual (h)"), (meas(PR, "Avg Predicted (h)"), "Predicted (h)")]},
            sort_def=sort(col(RQ, "duration_bucket"), "Ascending"),
            objects={**labels_on(0),
                     "dataPoint": [
                         {"properties": {"fill": color(GREY)}, "selector": {"metadata": f"{PR}.Avg Actual (h)"}},
                         {"properties": {"fill": color(BLUE)}, "selector": {"metadata": f"{PR}.Avg Predicted (h)"}}],
                     "categoryAxis": [{"properties": {"showAxisTitle": lit("false")}}],
                     "valueAxis": [{"properties": {"showAxisTitle": lit("false")}}],
                     "legend": [{"properties": {"show": lit("true"), "position": s("Top")}}]})
    p.chart("maedur", 756, 420, 500, 196, "columnChart",
            "Average error grows sharply for the long tail (hours)",
            {"Category": [(col(RQ, "duration_bucket"), "Actual wait")],
             "Y": [(meas(PR, "MAE (h)"), "Average error (h)")]},
            sort_def=sort(col(RQ, "duration_bucket"), "Ascending"),
            objects={**labels_on(1), "dataPoint": single_colour(VERMILION),
                     "categoryAxis": [{"properties": {"showAxisTitle": lit("false")}}],
                     "valueAxis": [{"properties": {"showAxisTitle": lit("false")}}]})
    p.insight(f"{F['within24']:.0f}% of {F['best_short']} predictions land within a day of the real wait, "
              f"{F['within12']:.0f}% within 12 h. But predictions are squeezed toward the middle: requests that close within "
              f"a day are over-predicted ({F['quick_act']:.0f} h actual vs {F['quick_pre']:.0f} h predicted), and 3-7 day "
              f"requests are badly under-predicted ({F['long_act']:.0f} h vs {F['long_pre']:.0f} h, {F['long_mae']:.0f} h "
              "error). The model cannot yet tell at filing time which requests will drag on.", h=84)
    pages.append(p)

    # ---------------- Page 3 ----------------
    p = Page("p3", "3. Error Breakdown")
    p.header("Where and when are the predictions least reliable?", SUB)
    p.slicer("model", 24, 92, 220, 124, MD, "model_short", "Model", mode="Basic", single=True,
             default=F["best_short"], sync="ModelSync")
    p.slicer("borough", 24, 224, 220, 80, RQ, "borough", "Borough", mode="Dropdown", sync="BoroughSync")
    p.slicer("season", 24, 312, 220, 120, RQ, "heat_season", "Heat season", mode="Basic")
    p.text("note", 24, 440, 220, 176, [
        [("Tip", 12, True, INK)],
        [("Click a borough bar to filter the month chart and the heat map. Click it again to clear.",
          10, False, MUTED)],
    ], bg="#FFFFFF", border=True)
    p.chart("boro", 256, 92, 488, 256, "barChart", "Average error by borough (hours)",
            {"Category": [(col(RQ, "borough"), "Borough")], "Y": [(meas(PR, "MAE (h)"), "Average error (h)")]},
            sort_def=sort(meas(PR, "MAE (h)"), "Descending"),
            objects={**labels_on(1), "dataPoint": single_colour(BLUE),
                     "categoryAxis": [{"properties": {"showAxisTitle": lit("false")}}],
                     "valueAxis": [{"properties": {"showAxisTitle": lit("false")}}]})
    p.chart("month", 756, 92, 500, 256, "lineChart", "Average error by month filed (hours)",
            {"Category": [(col(RQ, "created_month"), "Month filed")],
             "Y": [(meas(PR, "MAE (h)"), "Average error (h)")]},
            sort_def=sort(col(RQ, "created_month"), "Ascending"),
            objects={**labels_on(0),
                     "dataPoint": single_colour(VERMILION),
                     "categoryAxis": [{"properties": {"showAxisTitle": lit("false"), "axisType": s("Categorical")}}],
                     "valueAxis": [{"properties": {"showAxisTitle": lit("false")}}]})
    p.chart("heat", 256, 356, 640, 260, "pivotTable", "Heat map: average error by borough and month (hours)",
            {"Rows": [(col(RQ, "borough"), "Borough")], "Columns": [(col(RQ, "created_month"), "Month")],
             "Values": [(meas(PR, "MAE (h)"), "Error (h)")]},
            objects={
                "values": [{"properties": {"backColor": {"solid": {"color": {"expr": {"FillRule": {
                    "Input": meas(PR, "MAE (h)"),
                    "FillRule": {"linearGradient2": {
                        "min": {"color": {"Literal": {"Value": "'#FFF4EC'"}}},
                        "max": {"color": {"Literal": {"Value": f"'{VERMILION}'"}}},
                        "nullColoringStrategy": {"strategy": {"Literal": {"Value": "'asZero'"}}}}}}}}}}},
                    "selector": {"data": [{"dataViewWildcard": {"matchingOption": 1}}],
                                 "metadata": f"{PR}.MAE (h)"}}],
                "columnHeaders": [{"properties": {"columnAdjustment": s("growToFit")}}],
                "subTotals": [{"properties": {"rowSubtotals": lit("false"), "columnSubtotals": lit("false")}}],
            })
    p.chart("work", 908, 356, 348, 260, "columnChart", "Error rises when the city is busiest (hours)",
            {"Category": [(col(RQ, "workload_band"), "Citywide workload")],
             "Y": [(meas(PR, "MAE (h)"), "Average error (h)")]},
            sort_def=sort(col(RQ, "workload_band"), "Ascending"),
            objects={**labels_on(1), "dataPoint": single_colour(ORANGE),
                     "categoryAxis": [{"properties": {"showAxisTitle": lit("false")}}],
                     "valueAxis": [{"properties": {"showAxisTitle": lit("false")}}]})
    p.insight(f"Errors are lowest in {F['boro_lo']} ({F['boro_lo_v']:.1f} h) and highest in {F['boro_hi']} "
              f"({F['boro_hi_v']:.1f} h) and {F['boro_hi2']} ({F['boro_hi2_v']:.1f} h). The worst months are {F['m1']} "
              f"({F['m1_v']:.1f} h) and {F['m2']} ({F['m2_v']:.1f} h), and error rises when citywide workload is high "
              f"({F['work_hi']:.1f} h). These are the places and weeks where HPD should not rely on one predicted number.",
              h=84)
    pages.append(p)

    # ---------------- Page 4 ----------------
    p = Page("p4", "4. Key Drivers")
    p.header("What drives how long a heating complaint takes?", SUB)
    p.slicer("method", 24, 92, 300, 112, FI, "method", "Importance method", mode="Basic", single=True,
             default="Permutation (MAE increase, hours)")
    p.text("note", 24, 212, 300, 404, [
        [("How to read this page", 12, True, INK)],
        [("Permutation importance: how many hours of extra error the model makes when one input is scrambled. "
          "Bigger means the model relies on it more.", 10, False, MUTED)],
        [("SHAP: the average size of each input's push on a single prediction (in log-hours).",
          10, False, MUTED)],
        [(f"Both come from {F['fi_model']}" + (", the chosen model." if F['fi_model'] == F['best'] else "."),
          10, False, MUTED)],
        [(f"Colours group the {F['n_inputs']} inputs into five themes.", 10, False, MUTED)],
    ], bg="#FFFFFF", border=True)
    fi_filters = [cat_filter("p4model", FI, "model", [F["fi_model"]], hidden=True)]
    p.chart("top", 336, 92, 600, 524, "barChart", "Top 15 inputs the model relies on",
            {"Category": [(col(FI, "feature"), "Input")], "Series": [(col(FI, "feature_group"), "Theme")],
             "Y": [(meas(FI, "Total Importance"), "Importance")]},
            sort_def=sort(meas(FI, "Total Importance"), "Descending"),
            objects={"legend": [{"properties": {"show": lit("true"), "position": s("Bottom")}}],
                     "categoryAxis": [{"properties": {"showAxisTitle": lit("false")}}],
                     "valueAxis": [{"properties": {"showAxisTitle": lit("false")}}]},
            filters=fi_filters + [cat_filter("p4top", FI, "top_15", ["Top 15"], hidden=True)])
    p.chart("donut", 948, 92, 308, 300, "donutChart", "Share of importance by theme",
            {"Category": [(col(FI, "feature_group"), "Theme")], "Y": [(meas(FI, "Importance Share"), "Share")]},
            objects={"legend": [{"properties": {"show": lit("false")}}],
                     "labels": [{"properties": {"show": lit("true"), "labelStyle": s("Category, percent of total")}}]},
            filters=[cat_filter("p4model2", FI, "model", [F["fi_model"]], hidden=True)])
    p.text("act", 948, 400, 308, 216, [
        [("What HPD can act on", 12, True, INK)],
        *[[(f"{i}. {a[0].upper()}{a[1:]}", 10, False, INK)] for i, a in enumerate(F["act"], 1)],
        [("Complaint wording and exact location add very little.", 10, False, MUTED)],
    ], bg="#FFFFFF", border=True)
    p.insight(f"Building history and city/borough backlog account for about {F['bw_share']:.0f}% of what the model "
              f"relies on (permutation importance). The strongest inputs are {F['top1']} and {F['top2']}. " +
              ("Decision: use the prediction as a triage signal and prioritise high-backlog buildings in peak winter."
               if F["beats"] else
               "Decision: don't rely on the predicted number yet, but use these drivers to prioritise high-backlog "
               "buildings in peak winter."), h=84)
    pages.append(p)

    for pg in pages:
        pg.dump()
    write(RP / "definition" / "pages" / "pages.json", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/pagesMetadata/1.0.0/schema.json",
        "pageOrder": [pg.name for pg in pages],
        "activePageName": pages[0].name,
    })


def write_notes(F: dict) -> None:
    """Presentation notes and report text, built from the same numbers as the dashboard."""
    gap = F["runner_val"] - F["best_val"] if F["runner_val"] is not None else float("nan")
    leak = ("" if F["lowest_test"] == F["best"] else
            f" On the test set {F['lowest_test']} is slightly lower, but choosing on test would leak the test set into the "
            "decision, so the validation choice stands.")
    if F["beats"]:
        p1_say = f"That's {F['vs']}."
        decision = ("use the prediction as a triage signal, not a promise; prioritise buildings with\n"
                    "several open requests in high-backlog winter weeks.")
        close = ("So yes, we can beat a rule of thumb, reliably for typical requests but not for the\n"
                 "long tail. HPD should use the prediction for triage and prioritise high-backlog buildings in winter.")
        r2_qa = (f"- **Why is R² only {F['best_r2']:.2f}?** Much of the wait depends on things unknown at filing (inspector schedules,\n"
                 f"  landlord response). It still cuts error by {F['improve']:.1f}% and is within 24 h for {F['within24']:.0f}% of requests.")
        report_p1 = (f"{F['base_mae']:.1f} hours for the best simple baseline, a {F['improve']:.1f}% improvement. "
                     f"{F['tree_phrase']}{leak}")
        conclusion = "Resolution time is predictable for typical requests but not for the long tail,\nand"
        decision_rep = "HPD could use the predicted time as a\ntriage signal rather than a promise:"
    else:
        p1_say = (f"So on the test months it is {F['vs']} than the simple rule. On the validation months it was\n"
                  f"{F['improve_val']:.1f}% better ({F['best_val']:.1f} h vs {F['base_val']:.1f} h), so the edge did not carry over\n"
                  "to the later period. That's our honest headline, and the rest of the dashboard shows why.")
        decision = ("don't rely on the predicted number yet; the drivers the model found still say where to\n"
                    "look first: buildings with several open requests in high-backlog winter weeks.")
        close = ("So the honest answer is: not yet. The model beat a rule of thumb on the validation months but\n"
                 "not on the test months, and it misses most on the long tail. What it does tell HPD is where waits run\n"
                 "long: buildings with open requests in high-backlog winter weeks.")
        r2_qa = (f"- **Why is R² below zero ({F['best_r2']:.2f})?** On the test months the model does worse than always predicting\n"
                 "  the average wait, in squared-error terms. Much of the wait depends on things unknown at filing (inspector\n"
                 f"  schedules, landlord response), and the test period behaves differently. It is still within 24 h for {F['within24']:.0f}% of requests.\n"
                 "- **So does the model work?** Not better than a simple monthly rule on the test months. We report that rather\n"
                 "  than switch models after seeing the test set, which would make the test number meaningless.")
        report_p1 = (f"{F['base_mae']:.1f} hours for the best simple baseline (the filing-month median), so it is {F['vs']} on the "
                     f"test months, although it was {F['improve_val']:.1f}% better than the best baseline on validation. "
                     f"{F['tree_phrase']}{leak}")
        conclusion = ("With the current features, resolution time is not reliably predictable at filing time: the\n"
                      "model's validation advantage over a simple rule does not hold on the later test months, and")
        decision_rep = "HPD should not yet rely on the\npredicted time, but the model's drivers point to where to look first:"
    notes = f"""# Presentation notes: Power BI dashboard (ML results)

Generated from the same data the dashboard loads, so every number here matches the screen.
Chosen model: **{F['best']}** (lowest validation error). Runner-up: {F['runner']}.

## The story in four pages

| Page | Question | Headline |
|---|---|---|
| 1. Model Performance | Does ML beat a simple guess? | {F['best_short']}: **{F['best_test']:.1f} h** average test error vs **{F['base_mae']:.1f} h** for the best simple rule, **{F['vs']}**. Chosen on validation error ({F['best_val']:.1f} h); {F['runner_short']} is {gap:.2f} h behind. |
| 2. Prediction Errors | How useful is one prediction? | **{F['within24']:.0f}%** within 24 h, **{F['within12']:.0f}%** within 12 h. Quick cases over-predicted ({F['quick_act']:.0f} h vs {F['quick_pre']:.0f} h); 3-7 day cases under-predicted ({F['long_act']:.0f} h vs {F['long_pre']:.0f} h). |
| 3. Error Breakdown | Is it equally good everywhere? | Lowest error in {F['boro_lo']} ({F['boro_lo_v']:.1f} h), highest in {F['boro_hi']} ({F['boro_hi_v']:.1f} h) and {F['boro_hi2']} ({F['boro_hi2_v']:.1f} h); worst months {F['m1']} and {F['m2']}; high workload {F['work_hi']:.1f} h. |
| 4. Key Drivers | What should HPD act on? | Building history + backlog = about **{F['bw_share']:.0f}%** of permutation importance. Top inputs: {F['top1']}, {F['top2']}. |

**Decision for HPD:** {decision}

## Demo script (about 6 minutes; slot is 5-7)

Open on page 1 with slicers at their defaults.

**0:00-0:45 Set-up.** "Tableau showed where and when heating complaints wait longest. This dashboard
answers our question with machine learning: can we predict, when a complaint is filed, how long HPD will
take to close it? Everything here is on {F['n_requests']:,} requests from December 2025 to October 2026
that the models never saw, because we split by time."

**0:45-2:00 Page 1.** Cards: "Our chosen model, {F['best_short']}, misses by {F['best_test']:.1f} hours on average.
The best simple rule misses by {F['base_mae']:.1f}. {p1_say}" Bar chart: "Grey bars are the
simple rules, orange is our pick. We picked {F['best_short']} because it had the lowest error on the validation
months ({F['best_val']:.1f} h), before we ever looked at the test set.{leak}" **Switch the table's split
slicer to Validation and back.** "Every method does worse on the test months, the simple rules too, so
that period is harder; it isn't overfitting."

**2:00-3:30 Page 2.** "{F['within24']:.0f}% of predictions land within a day of the real time." Scatter: "The
diagonal is a perfect prediction; the points flatten, so quick cases are over-predicted ({F['quick_act']:.0f} vs
{F['quick_pre']:.0f} hours) and three-to-seven-day cases under-predicted ({F['long_act']:.0f} vs {F['long_pre']:.0f})."
**Switch the Model slicer to {F['runner_short']} and back:** "Same pattern for the runner-up: it's a limit of what
is knowable at filing time, not of one algorithm."

**3:30-4:45 Page 3.** **Click {F['boro_hi']}:** "{F['boro_hi']} and {F['boro_hi2']} have the largest errors, around
{F['boro_hi_v']:.0f} hours; {F['boro_lo']} the smallest, {F['boro_lo_v']:.0f}." Heat map: "Errors peak in {F['m1']}." Workload:
"And error rises to {F['work_hi']:.0f} hours when the city is busiest."

**4:45-5:45 Page 4.** "Permutation importance: how much worse the model gets when we scramble each input.
The strongest is {F['top1']}, then {F['top2']}. Building history and backlog are about {F['bw_share']:.0f}% of what
the model relies on." (Stay on Permutation. If asked about SHAP: "SHAP ranks street name first because it adds up
many small effects across hundreds of street values. Permutation measures how much error actually goes up, so we use it.")

**5:45-6:30 Close.** "{close} Next,
[teammate] shows the Streamlit app for live predictions."

## Likely Q&A

- **Why {F['best_short']}?** Lowest validation error. We fixed the choice before scoring the test set, so the
  test number is an honest estimate.{leak}
- **Why MAE?** It's in hours, easy to read, and less dominated by the few months-long requests than RMSE.
{r2_qa}
- **Why is test error higher than validation?** The test months are harder for every method, simple rules
  included. That's the period, not overfitting.
- **Why a time-based split?** A random split lets the model learn from the future.
- **Why Power BI and Streamlit?** Power BI to explore and explain results; Streamlit for a live prediction.
"""
    write(OUT / "PRESENTATION_NOTES.md", notes)
    report = f"""# Report text: Section V.B (paste after the Tableau subsection)

Replace [Your Name] and the figure numbers. Add one screenshot per page as Fig. 15-18.

## B. Power BI Dashboard: Machine Learning Results

Figures 15-18 show the Power BI dashboard, built by [Your Name] to present and explain the machine
learning results. While the Tableau dashboard explores where and when heating complaints take longer,
this dashboard answers the project question directly: can resolution time be predicted when a complaint
is filed, how reliable is each prediction, and what drives it? It uses the held-out test set of
{F['n_requests']:,} requests filed between December 2025 and October 2026, with predicted and actual
resolution times for the chosen model, {F['best']}, and the runner-up, {F['runner']}. A Model slicer switches
between them, and Borough and Heat-season slicers are synchronised across pages.

**Page 1 (Fig. 15): Model Performance.** {F['best']} was selected because it had the lowest validation mean
absolute error ({F['best_val']:.1f} h). On the test set its error is {F['best_test']:.1f} hours, against
{report_p1}

**Page 2 (Fig. 16): Prediction Errors.** {F['within24']:.0f}% of predictions fall within 24 hours of the
actual time and {F['within12']:.0f}% within 12 hours. A predicted-versus-actual scatter plot and a comparison by
duration band show that predictions are compressed toward the middle: requests closed within a day are
over-predicted ({F['quick_act']:.0f} h actual vs {F['quick_pre']:.0f} h predicted), and three-to-seven-day requests are
under-predicted ({F['long_act']:.0f} h vs {F['long_pre']:.0f} h), a {F['long_mae']:.0f}-hour error for that band.

**Page 3 (Fig. 17): Error Breakdown.** Errors are lowest in {F['boro_lo']} ({F['boro_lo_v']:.1f} h) and
highest in {F['boro_hi']} ({F['boro_hi_v']:.1f} h) and {F['boro_hi2']} ({F['boro_hi2_v']:.1f} h). A borough-by-month heat
map shows the worst months are {F['m1']} ({F['m1_v']:.1f} h) and {F['m2']} ({F['m2_v']:.1f} h), and errors are highest
when citywide workload is high ({F['work_hi']:.1f} h).

**Page 4 (Fig. 18): Key Drivers.** Permutation importance shows building history and city or
borough backlog together account for about {F['bw_share']:.0f}% of the model's signal. The strongest inputs are
{F['top1']} and {F['top2']}; complaint wording and exact location add little.

**Insight and decision.** {conclusion} the drivers are workload rather than the complaint itself. {decision_rep} buildings with several open requests, in high-backlog winter weeks,
are where waits run longest and the model is least certain.

*Fig. 15-18. Power BI dashboard presenting machine learning results for NYC heating-complaint resolution
time: model comparison against baselines, prediction accuracy, error by place and time, and feature
importance.*
"""
    write(OUT / "report_section.md", report)


def write_measures_file() -> None:
    lines = [
        "// DAX measures for the NYC 311 heating-complaint ML dashboard",
        "// Already inside NYC311_ML_Dashboard.pbip; this file is a readable copy and a fallback.",
        "// To add them to another model: DAX query view > paste > Run > click 'Update model' above DEFINE.",
        "//",
        "// Tables: requests (one row per test request), predictions (one row per request per model),",
        "// models (the two finalists; drives the Model slicer), scatter_sample, model_performance,",
        "// subgroup_errors, feature_importance.",
        "// Relationships: requests[request_id] 1-* predictions[request_id];",
        "//                models[model] 1-* predictions[model] and scatter_sample[model].",
        "// In the team's files residual = actual - predicted (positive = model predicted too short a wait).",
        "",
        "DEFINE",
        "",
    ]
    for table, ms in MEASURES.items():
        for name, fmt, expr in ms:
            body = "\n".join("    " + ln for ln in expr.split("\n"))
            lines.append(f"MEASURE {table}[{name}] =")
            lines.append(body)
            lines.append("")
    lines += ["EVALUATE",
              "    ROW (",
              '        "Chosen model", [Best Model],',
              '        "Test MAE", [Best Model MAE (h)],',
              '        "Validation MAE", [Best Model Validation MAE (h)],',
              '        "Baseline MAE", [Best Baseline MAE (h)],',
              '        "Improvement", [Improvement vs Baseline]',
              "    )", ""]
    write(OUT / "measures.dax", "\n".join(lines))


def main() -> None:
    for d in (SM, RP):
        if d.exists():
            shutil.rmtree(d)
    build_model()
    build_report()
    write_notes(compute_facts(OUT / "data"))
    write_measures_file()
    write(OUT / f"{NAME}.pbip", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/pbip/pbipProperties/1.0.0/schema.json",
        "version": "1.0",
        "artifacts": [{"report": {"path": f"{NAME}.Report"}}],
        "settings": {"enableAutoRecovery": True},
    })
    print("built", OUT)


if __name__ == "__main__":
    main()
