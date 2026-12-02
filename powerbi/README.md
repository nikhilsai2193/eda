# Power BI dashboard: Can we predict how long a heating complaint takes to close?

This folder holds the Power BI part of the DATA 230 final presentation. The dashboard shows the
**machine learning results**, as the rubric asks: how well the models predict resolution time,
where the predictions miss, and what drives them. The Streamlit app covers live prediction; this
dashboard is for exploring and explaining the results.

**Quick view:** open **`NYC311_ML_Dashboard.pbix`** in Power BI Desktop (Windows). The data is
inside the file, so don't click Refresh. Screenshots of the 4 pages are in `screenshots/`, and the
LaTeX report subsection is `powerbi_section.tex`. Numbers come from the 2026-11-30 13:27 run
(XGBoost, chosen on validation MAE).

| File | What it is |
|---|---|
| `NYC311_ML_Dashboard.pbix` | The finished dashboard in one file (final saved version) |
| `screenshots/` | Pages 1-4 as PNGs (report Fig. 15-18) |
| `powerbi_section.tex` | Power BI subsection for `main.tex` |
| `NYC311_ML_Dashboard.pbip` | **The dashboard.** Double-click to open in Power BI Desktop (4 pages, ready-made) |
| `NYC311_ML_Dashboard.Report/`, `NYC311_ML_Dashboard.SemanticModel/` | The project's report pages and data model (keep them next to the `.pbip`) |
| `prepare_powerbi_data.py` | Turns the ML outputs in `nyc311_ml_artifacts/` into Power BI tables |
| `data/*.csv` | The 7 generated tables (already built, so Power BI works without running Python) |
| `measures.dax` | The DAX measures (already inside the project; this copy is for reference) |
| `PRESENTATION_NOTES.md` | Story, 6-minute demo script and Q&A, with numbers generated from the data |
| `tools/build_pbip.py` | Rebuilds the dashboard project and notes from `data/` (see "Updating to newer model results") |
| `nyc311_theme.json` | Colour theme (the same colour-blind-safe Okabe-Ito palette as the notebook figures) |
| `report_section.md` | Text for Section V of the report |

Source of the numbers: `nyc311_ml_artifacts/` from `final_combined_models.ipynb` (run of 30 Nov 2026).
Test set: 245,336 heating requests filed 9 Dec 2025 – 1 Oct 2026, held out by time.

---

## The story, demo script and Q&A

See **`PRESENTATION_NOTES.md`**. It's generated from the same data the dashboard loads, so the
numbers you say always match the screen. `report_section.md` is generated the same way.

---

## Quick start: open the ready-made dashboard (about 10 minutes)

1. **Copy the whole `powerbi/` folder** to your Windows laptop, for example to `C:\eda\powerbi\`.
   Keep the `.pbip` file and the two `NYC311_ML_Dashboard.*` folders together.
2. **Double-click `NYC311_ML_Dashboard.pbip`.** Power BI Desktop opens it.
   - If Desktop says it can't open the project format, go to **File > Options and settings > Options >
     Preview features**, tick **Power BI Project (.pbip) save option** and **Store reports using enhanced
     metadata format (PBIR)**, restart Desktop, and open it again.
3. **Point it at the data folder.** The visuals are empty until the data loads.
   - If you copied to `C:\eda\powerbi\`, it already points there. Just click **Home > Refresh**.
   - Otherwise: **Home > Transform data > Edit parameters**, set **DataFolder** to your `data` folder,
     with a backslash at the end (e.g. `C:\Users\you\Documents\eda\powerbi\data\`). Click OK,
     then **Apply changes**. The data loads (about 30 seconds).
4. **Check the four pages** (tabs at the bottom, or the page buttons at the top right):
   - Page 1 cards should match the numbers at the top of `PRESENTATION_NOTES.md`.
   - Page 2 opens with the Model slicer on the chosen model; switching to the runner-up should change every number.
5. **One manual touch-up (10 seconds):** on page 2, click the scatter chart, open the **Analytics** pane
   (magnifying-glass icon) and turn on **Symmetry shading**. That draws the "perfect prediction" diagonal.
6. **Save** (Ctrl+S keeps it as a project). Also **File > Save as > `NYC311_ML_Dashboard.pbix`**, a
   single-file backup for the presentation laptop, and **File > Export > PDF**.
7. Take one screenshot per page for the report (Fig. 15-18).

If any single visual shows an error, select it, delete it, and rebuild just that one using the
page tables in "Building it by hand" below. Every field it needs is already in the model.

Everything in the project, so you can explain it in Q&A:
- **Data model:** 7 tables. `requests` (one row per test complaint) is linked to `predictions` (one row
  per complaint per model) on `request_id`. A small `models` table drives the Model slicer for both
  `predictions` and `scatter_sample`. The other summary tables (`model_performance`, `subgroup_errors`,
  `feature_importance`) stand alone.
- **27 DAX measures**, e.g. `MAE (h)`, `% Within 24 h`, `Improvement vs Baseline`, `Bar Colour`.
- **Interactivity:** Model and Borough slicers synced across pages 2-3; Heat-season slicer; clicking a
  bar cross-filters the page; a data-split slicer on page 1; page navigation buttons.

---

## Updating to newer model results

If the team re-runs the models, point the scripts at the new `nyc311_ml_artifacts` folder and rebuild.
Everything (data, dashboard text, measures, notes, report text) updates together:

```bash
pip install pandas pyarrow
python powerbi/prepare_powerbi_data.py --artifacts path/to/nyc311_ml_artifacts
python powerbi/tools/build_pbip.py
```

The chosen model is the one with the **lowest validation MAE** (choosing on test would leak the test
set). The runner-up is carried alongside it for the Model slicer. Then reopen the `.pbip` and click
**Refresh**.

---

## Building it by hand (fallback / reference)

Use this only if the project won't open, or to rebuild a single visual.

## Step 1. (Optional) Regenerate the data

The CSVs in `data/` are already built. Rerun only if the team re-trains the models.

```bash
pip install pandas pyarrow
# from the repo root, with nyc311_ml_artifacts/ next to powerbi/
python powerbi/prepare_powerbi_data.py
# or point at the artifacts somewhere else
python powerbi/prepare_powerbi_data.py --artifacts ../Nithish09-eda/nyc311_ml_artifacts
```

The script picks the best model by test MAE on its own, and always adds XGBoost for comparison.

## Step 2. Get Power BI Desktop

Power BI Desktop is Windows only. On a Mac, use one of these:
- a Windows virtual machine (Parallels Desktop runs it fine on Apple Silicon), or
- a campus Windows lab or virtual desktop, or
- the browser version at app.powerbi.com with your school account (more limited: fine for
  visuals, harder for relationships and theme files).

## Step 3. Load the seven tables

1. **Home > Get data > Text/CSV**, choose `data/requests.csv`, click **Transform Data**.
2. Repeat for `models.csv`, `predictions.csv`, `model_performance.csv`, `subgroup_errors.csv`,
   `feature_importance.csv`, `scatter_sample.csv` (in Power Query: **New Source > Text/CSV**).
3. In Power Query, check these types (click the icon left of the column name):
   - `requests[created_date]` and `requests[created_month]`: **Date**
   - `model_performance[is_best_model]`, `subgroup_errors[is_best_model]`: **True/False**
   - all `*_hours`, `mae_hours`, `r2`, `importance`: **Decimal number**
   - `request_id`: **Whole number** (in both tables)
4. (The single request with no borough is already removed by the script.)
5. **Close & Apply**.

## Step 4. Set up the model

**Model view** (third icon on the left):
1. Drag `requests[request_id]` onto `predictions[request_id]`. Check it says **one to many (1:*)**,
   single cross-filter direction. Also link `models[model]` to `predictions[model]` and to
   `scatter_sample[model]` (one to many). The other three tables stay unlinked; they are summary tables.
2. **Sort by column**, so axes run in a logical order instead of A–Z. In **Table view**, select the
   column, then **Column tools > Sort by column**:

| Column | Sort by |
|---|---|
| `requests[duration_bucket]` | `duration_order` |
| `requests[workload_band]` | `workload_order` |
| `requests[weekday]` | `weekday_num` |
| `subgroup_errors[group]` | `group_order` |

3. Hide the helper columns (`*_order`, `weekday_num`) from report view (right-click > Hide).
4. Format: `% Within 12 h`, `% Within 24 h`, `% Under-predicted`, `Improvement vs Baseline`,
   `Share of Requests`, `Importance Share` as **Percentage**, 0–1 decimals; hours measures with 1 decimal.

## Step 5. Add the measures

Open **DAX query view**, paste all of `measures.dax`, click **Run**, then click
**Update model: Add new measures** above `DEFINE`. The result row should show
the chosen model and the headline numbers in `PRESENTATION_NOTES.md`.

## Step 6. Theme and canvas

- **View > Themes > Browse for themes** > `nyc311_theme.json`.
- Canvas: **16:9**, 1280 × 720 (default).
- Every page gets the same top band: a text box with the page question as the title, and on the
  right a small text box "Test set: 245,336 requests, Dec 2025 – Oct 2026".
- Add a **navigation bar**: **Insert > Buttons > Navigator > Page navigator**. Place it at the top
  of every page so the demo flows without the page tabs.

---

## Step 7. Build the pages

Sizes are rough guides for a 1280 × 720 page. After each page, write a 1–2 line **insight box**
(a text box with a light-blue background) that says what the reader should conclude. The rubric
gives marks for interpretation, not just charts.

### Page 1: Can we predict it?

| Visual | Fields | Settings |
|---|---|---|
| 4 **Card (new)** across the top | `Best Model MAE (h)`, `Best Baseline MAE (h)`, `Improvement vs Baseline`, `predictions[Test Requests]` | Labels: "Best model error (h)", "Simple baseline error (h)", "Improvement", "Test requests" |
| **Clustered bar chart** (left, large) | Y-axis `model_performance[model]`, X-axis `Selected MAE (h)` | Filter pane: `split` = test. Sort ascending by MAE. **Bars > Colour > fx > Field value > Bar Colour**. Data labels on, 1 decimal. Title: "Average error on held-out test requests (hours, lower is better)" |
| **Table** (right) | `model`, `model_type`, `mae_hours`, `rmse_hours`, `r2`, `median_ae_hours` | Filter `split` = test. Conditional formatting > Background colour on `mae_hours` (low = blue) |
| **Slicer** | `model_performance[split]` | Tile style; lets you show validation vs test during Q&A |
| **Card** (bottom) | `Title - Headline` | The sentence writes itself from the data |

Insight box: use the headline for this page from `PRESENTATION_NOTES.md`.

### Page 2: How close are the predictions?

Add a **Slicer** on `models[model_short]` (**Single select**, default = the chosen model) and one on
`requests[borough]`. **View > Sync slicers** to carry both to pages 3 and the tooltip page.

| Visual | Fields | Settings |
|---|---|---|
| 3 **Cards** | `% Within 24 h`, `% Within 12 h`, `Bias (h)` | Bias label: "Average under-prediction (h)" |
| **Scatter chart** (left, large) | X `scatter_sample[actual_hours_capped_240]`, Y `scatter_sample[predicted_hours]`, Values `request_id` (Don't summarise), Legend `duration_bucket` | **Analytics pane > Symmetry shading** on, which draws the "perfect prediction" diagonal. Marker size small, 50% transparency. Filter `scatter_sample[model]` to match the model slicer (or add it to the slicer's Edit interactions). Title: "Predicted vs actual hours (sample of 4,000; actual capped at 240 h)" |
| **Clustered column chart** | X `requests[duration_bucket]`, Y `Avg Actual (h)` and `Avg Predicted (h)` | Shows predictions compressed toward the middle: 13 h actual vs 32 h predicted for quick cases, 98 h vs 53 h for 3–7 day cases |
| **Column chart** | X `requests[duration_bucket]`, Y `MAE (h)` | Data labels. Title: "Error grows sharply for the long tail" |
| **100% stacked bar** | Y `predictions[model]`, X `Share of Requests`, Legend `predictions[error_band]` | Colours: <12 h green, 12–24 h blue, 24–48 h orange, >48 h vermilion |
| **Card** (title) | `Title - Accuracy` | Updates with the slicers |

Insight box: use the headline for this page from `PRESENTATION_NOTES.md`.

### Page 3: Where and when does it miss?

| Visual | Fields | Settings |
|---|---|---|
| **Clustered bar chart** | Y `requests[borough]`, X `MAE (h)` | Sort descending. Data labels. Title: "Average error by borough" |
| **Line chart** | X `requests[created_month]` (Date hierarchy off, show as month), Y `MAE (h)`; secondary Y `Test Requests` | Shows Jan–Feb peak error. Title: "Error by month filed" |
| **Column chart** | X `requests[workload_band]`, Y `MAE (h)` | Title: "Error rises when the city is busiest" |
| **Matrix (heat map)** | Rows `borough`, Columns `created_month`, Values `MAE (h)` | **Conditional formatting > Background colour**, gradient blue (low) to vermilion (high). This is the most striking visual for the demo |
| **Clustered bar** (comparison) | Y `subgroup_errors[group]`, X `Group MAE (h)`, Legend `subgroup_errors[model]` | Filters: `dimension` = Borough; `model` in {the chosen model, the runner-up, Linear Regression}. Shows the gain over a linear model holds in every borough |
| **Slicer** | `requests[heat_season]` | Tile |

Insight box: use the headline for this page from `PRESENTATION_NOTES.md`.

### Page 4: What drives resolution time?

| Visual | Fields | Settings |
|---|---|---|
| **Slicer** | `feature_importance[method]` | Single select, default "Permutation (MAE increase, hours)" |
| **Bar chart** (left, large) | Y `feature`, X `Total Importance`, Legend `feature_group` | Filter `model` = XGBoost; **Top N** filter on `feature` = 15 by `Importance`. Title: "Top 15 predictors (XGBoost)" |
| **Donut or 100% bar** | Legend `feature_group`, Values `Importance Share` | Filter `model` = XGBoost |
| **Text box** "What HPD can act on" | (typed) | 3 bullets: open requests at the building; citywide backlog in the last 24 h; recent borough resolution speed |

Insight box: use the headline for this page from `PRESENTATION_NOTES.md`.


### Optional: tooltip page (extra interactivity)

New page > **Format > Page information > Allow use as tooltip**, canvas size Tooltip. Add 4 cards
(`Test Requests`, `MAE (h)`, `% Within 24 h`, `Median Actual (h)`). On the page 3 bar and matrix visuals:
**Format > General > Tooltips > Type: Report page**, choose this page. Hovering a borough or month
then shows its own mini scorecard.

---

## Step 8. Check interactivity before the demo

- Click a borough bar on page 3: the other visuals should cross-filter. If one shouldn't, select
  the bar chart, **Format > Edit interactions**, set that visual to None.
- Switch the model slicer to XGBoost: cards and charts on pages 2–3 should change.
- Reset all slicers to defaults before saving (that is the state the file opens in).

## Step 9. Save, export, commit

1. **File > Save as** `powerbi/NYC311_ML_Dashboard.pbix`.
2. **File > Export > Export to PDF** as `powerbi/NYC311_ML_Dashboard.pdf` (backup if the demo laptop fails).
3. Take one screenshot per page for the report (Section V, Figure 15 onward).
4. Commit (see the commands at the end).

---

## Git commands

```bash
# in your clone of the team repo
git checkout -b powerbi_dashboard
# copy this powerbi/ folder into the repo root, then:
git add powerbi/
git commit -m "Add Power BI dashboard: data prep script, tables, DAX measures, theme and guide"
git push -u origin powerbi_dashboard
# after you build the dashboard:
git add powerbi/NYC311_ML_Dashboard.pbix powerbi/NYC311_ML_Dashboard.pdf
git commit -m "Add Power BI dashboard .pbix backup and PDF export"
git push
```

Then open a pull request on GitHub into `main`.
