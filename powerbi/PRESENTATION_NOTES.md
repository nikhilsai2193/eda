# Presentation notes: Power BI dashboard (ML results)

Generated from the same data the dashboard loads, so every number here matches the screen.
Chosen model: **XGBoost** (lowest validation error). Runner-up: Gradient Boosting.

## The story in four pages

| Page | Question | Headline |
|---|---|---|
| 1. Model Performance | Does ML beat a simple guess? | XGBoost: **26.3 h** average test error vs **25.3 h** for the best simple rule, **3.6% worse**. Chosen on validation error (19.2 h); Gradient Boosting is 0.12 h behind. |
| 2. Prediction Errors | How useful is one prediction? | **60%** within 24 h, **33%** within 12 h. Quick cases over-predicted (13 h vs 30 h); 3-7 day cases under-predicted (98 h vs 38 h). |
| 3. Error Breakdown | Is it equally good everywhere? | Lowest error in the Bronx (20.2 h), highest in Queens (34.2 h) and Brooklyn (33.4 h); worst months Feb 2026 and Jan 2026; high workload 30.2 h. |
| 4. Key Drivers | What should HPD act on? | Building history + backlog = about **55%** of permutation importance. Top inputs: citywide requests before filing, building's complaints, past year. |

**Decision for HPD:** don't rely on the predicted number yet; the drivers the model found still say where to
look first: buildings with several open requests in high-backlog winter weeks.

## Demo script (about 6 minutes; slot is 5-7)

Open on page 1 with slicers at their defaults.

**0:00-0:45 Set-up.** "Tableau showed where and when heating complaints wait longest. This dashboard
answers our question with machine learning: can we predict, when a complaint is filed, how long HPD will
take to close it? Everything here is on 245,352 requests from December 2025 to October 2026
that the models never saw, because we split by time."

**0:45-2:00 Page 1.** Cards: "Our chosen model, XGBoost, misses by 26.3 hours on average.
The best simple rule misses by 25.3. So on the test months it is 3.6% worse than the simple rule. On the validation months it was
7.6% better (19.2 h vs 20.8 h), so the edge did not carry over
to the later period. That's our honest headline, and the rest of the dashboard shows why." Bar chart: "Grey bars are the
simple rules, orange is our pick. We picked XGBoost because it had the lowest error on the validation
months (19.2 h), before we ever looked at the test set. On the test set Random Forest is slightly lower, but choosing on test would leak the test set into the decision, so the validation choice stands." **Switch the table's split
slicer to Validation and back.** "Every method does worse on the test months, the simple rules too, so
that period is harder; it isn't overfitting."

**2:00-3:30 Page 2.** "60% of predictions land within a day of the real time." Scatter: "The
diagonal is a perfect prediction; the points flatten, so quick cases are over-predicted (13 vs
30 hours) and three-to-seven-day cases under-predicted (98 vs 38)."
**Switch the Model slicer to Gradient Boosting and back:** "Same pattern for the runner-up: it's a limit of what
is knowable at filing time, not of one algorithm."

**3:30-4:45 Page 3.** **Click Queens:** "Queens and Brooklyn have the largest errors, around
34 hours; the Bronx the smallest, 20." Heat map: "Errors peak in Feb 2026." Workload:
"And error rises to 30 hours when the city is busiest."

**4:45-5:45 Page 4.** "Permutation importance: how much worse the model gets when we scramble each input.
The strongest is citywide requests before filing, then building's complaints, past year. Building history and backlog are about 55% of what
the model relies on." (Stay on Permutation. If asked about SHAP: "SHAP ranks street name first because it adds up
many small effects across hundreds of street values. Permutation measures how much error actually goes up, so we use it.")

**5:45-6:30 Close.** "So the honest answer is: not yet. The model beat a rule of thumb on the validation months but
not on the test months, and it misses most on the long tail. What it does tell HPD is where waits run
long: buildings with open requests in high-backlog winter weeks. Next,
[teammate] shows the Streamlit app for live predictions."

## Likely Q&A

- **Why XGBoost?** Lowest validation error. We fixed the choice before scoring the test set, so the
  test number is an honest estimate. On the test set Random Forest is slightly lower, but choosing on test would leak the test set into the decision, so the validation choice stands.
- **Why MAE?** It's in hours, easy to read, and less dominated by the few months-long requests than RMSE.
- **Why is R² below zero (-0.09)?** On the test months the model does worse than always predicting
  the average wait, in squared-error terms. Much of the wait depends on things unknown at filing (inspector
  schedules, landlord response), and the test period behaves differently. It is still within 24 h for 60% of requests.
- **So does the model work?** Not better than a simple monthly rule on the test months. We report that rather
  than switch models after seeing the test set, which would make the test number meaningless.
- **Why is test error higher than validation?** The test months are harder for every method, simple rules
  included. That's the period, not overfitting.
- **Why a time-based split?** A random split lets the model learn from the future.
- **Why Power BI and Streamlit?** Power BI to explore and explain results; Streamlit for a live prediction.
