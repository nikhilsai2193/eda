# Report text: Section V.B (paste after the Tableau subsection)

Replace [Your Name] and the figure numbers. Add one screenshot per page as Fig. 15-18.

## B. Power BI Dashboard: Machine Learning Results

Figures 15-18 show the Power BI dashboard, built by [Your Name] to present and explain the machine
learning results. While the Tableau dashboard explores where and when heating complaints take longer,
this dashboard answers the project question directly: can resolution time be predicted when a complaint
is filed, how reliable is each prediction, and what drives it? It uses the held-out test set of
245,352 requests filed between December 2025 and October 2026, with predicted and actual
resolution times for the chosen model, XGBoost, and the runner-up, Gradient Boosting. A Model slicer switches
between them, and Borough and Heat-season slicers are synchronised across pages.

**Page 1 (Fig. 15): Model Performance.** XGBoost was selected because it had the lowest validation mean
absolute error (19.2 h). On the test set its error is 26.3 hours, against
25.3 hours for the best simple baseline (the filing-month median), so it is 3.6% worse on the test months, although it was 7.6% better than the best baseline on validation. On the test months no model beats the best simple rule: tree models are 2.9% to 5.1% worse. On the test set Random Forest is slightly lower, but choosing on test would leak the test set into the decision, so the validation choice stands.

**Page 2 (Fig. 16): Prediction Errors.** 60% of predictions fall within 24 hours of the
actual time and 33% within 12 hours. A predicted-versus-actual scatter plot and a comparison by
duration band show that predictions are compressed toward the middle: requests closed within a day are
over-predicted (13 h actual vs 30 h predicted), and three-to-seven-day requests are
under-predicted (98 h vs 38 h), a 61-hour error for that band.

**Page 3 (Fig. 17): Error Breakdown.** Errors are lowest in the Bronx (20.2 h) and
highest in Queens (34.2 h) and Brooklyn (33.4 h). A borough-by-month heat
map shows the worst months are Feb 2026 (34.6 h) and Jan 2026 (30.4 h), and errors are highest
when citywide workload is high (30.2 h).

**Page 4 (Fig. 18): Key Drivers.** Permutation importance shows building history and city or
borough backlog together account for about 55% of the model's signal. The strongest inputs are
citywide requests before filing and building's complaints, past year; complaint wording and exact location add little.

**Insight and decision.** With the current features, resolution time is not reliably predictable at filing time: the
model's validation advantage over a simple rule does not hold on the later test months, and the drivers are workload rather than the complaint itself. HPD should not yet rely on the
predicted time, but the model's drivers point to where to look first: buildings with several open requests, in high-backlog winter weeks,
are where waits run longest and the model is least certain.

*Fig. 15-18. Power BI dashboard presenting machine learning results for NYC heating-complaint resolution
time: model comparison against baselines, prediction accuracy, error by place and time, and feature
importance.*
