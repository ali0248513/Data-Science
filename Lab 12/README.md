# Lab 12 OEL — Bike Rental Demand & Capacity Alert Website

**Name:** Ali Mustafa
**Registration No.:** 235141
**Course:** CS-402L Data Science Lab — Semester CS-VII

## 1. The problem and the user

**User:** A bike-share station operator who decides when to send extra bicycles to a
station.

**Decision the user needs to make:** Given the expected conditions for an upcoming
hour (time, weather, day type), should extra bicycles be arranged before demand
outpaces the station's capacity?

**Two questions answered from the same inputs:**
1. *How many rentals should I expect this hour?* → Linear Regression estimate.
2. *Is demand likely to reach the station's capacity?* → Classifier alert.

**Cutoff:** 100 rentals in an hour, treated as the station's available-bicycle
capacity in this scenario (as given in the lab handout). A missed shortage (demand
crosses capacity but no alert fires) costs more than an unnecessary delivery (alert
fires but demand stays low), because a missed shortage means stranded customers and
lost revenue, while an unnecessary delivery only costs some extra staff time. This is
why **recall** was chosen as the primary classifier metric (see §4).

## 2. Dataset

- **Source:** UCI Machine Learning Repository — *Bike Sharing Dataset* (Fanaee-T &
  Gama, 2013), hourly file `hour.csv`.
  <https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset>
- **Rows:** 17,379 hourly records from the Capital Bikeshare system, Washington D.C.,
  2011–2012.
- **Target:** `cnt` — total hourly rental count (regression target).
- **Units:**
  - `temp`: normalised Celsius, original values divided by 41.
  - `hum`: normalised relative humidity, original values divided by 100.
  - `windspeed`: normalised wind speed, original values divided by 67.
  - `hr`: hour of day (0–23); `weekday`: 0 (Sunday)–6 (Saturday); `season`:
    1 = winter, 2 = spring, 3 = summer, 4 = fall; `weathersit`: 1 (clear) to
    4 (heavy rain/snow).

Place the extracted `hour.csv` (and `day.csv`, unused) in `data/hour.csv` before
running the training script. The CSV is already included in this submission under
`data/`.

## 3. Pandas investigation and cleaning decision

Ran `df.info()`, `df.isna().sum()`, `df.duplicated().sum()`:

- **Row count before cleaning:** 17,379
- **Missing values:** none in any column.
- **Duplicated rows:** 0.
- **Row count after cleaning:** 17,379 (no rows removed).

**Cleaning decision:** No rows needed correction or removal. Although many rows
share the same `hr`/`weekday`/`season` combination, each row is a distinct hourly
timestamp (`dteday` + `hr`), so these are valid repeated measurements, not
duplicates, and were retained.

**Feature exclusions:** `instant` (row id), `dteday`/`yr`/`mnth` (superseded by
`season`/`weekday`/`hr` for a reusable hourly predictor), `atemp` (redundant with
`temp`), and `casual`/`registered` (these two columns sum to `cnt`, the regression
target, so including them would leak the outcome).

**Features used (in training-column order):**
`season, hr, holiday, weekday, workingday, weathersit, temp, hum, windspeed`

**Binary label:** `high_demand = 1` if `cnt >= 100`, else `0`.

**Pattern that informed feature choice:** grouping training rows by `hr` and
averaging `cnt` shows a sharp trough overnight (≈5–20 rentals/hour between
midnight and 4 a.m.) and much higher demand during commuting hours. This
motivated keeping `hr` as an explicit categorical feature rather than dropping it.

## 4. Split, baseline and model comparison

**Split:** This is hourly time-series data, so rows were sorted chronologically
(`dteday`, `hr`) and split **in time order**: first 60% train (10,427 rows),
next 20% validation (3,475 rows), final 20% test (3,477 rows) — no shuffling, so
the test set is always the most recent period. Numeric features (`temp`, `hum`,
`windspeed`) were standardised with a `StandardScaler` fitted on training rows
only, inside a `ColumnTransformer`/`Pipeline` so preprocessing never sees
validation or test rows during fitting.

### Regression (Linear Regression vs. baseline)

| Model | Validation MAE (rentals) |
|---|---|
| Median baseline (always predicts training median) | 199.63 |
| Linear Regression | 141.80 |

Linear Regression reduces average error by ~58 rentals/hour versus the baseline.

### Classifier comparison (validation)

Primary metric: **Recall** — a missed capacity shortage is costlier than an
unnecessary delivery, so the model that catches the most true alerts is preferred
even at some cost to precision.

| Classifier | Key settings | Validation Recall | Validation Precision | Trade-off |
|---|---|---|---|---|
| Logistic Regression | `max_iter=1000`, scaled numeric inputs | 0.859 | 0.892 | Simple, linear boundary; misses some borderline high-demand hours. |
| Decision Tree | `max_depth=6` | **0.941** | 0.965 | Best recall; some risk of overfitting to training-period patterns. |
| Random Forest | `n_estimators=200`, `max_depth=10` | 0.931 | 0.982 | Highest precision; fewer false alarms but slightly lower recall. |
| SVM (RBF) | scaled numeric inputs | 0.909 | 0.982 | Good precision, costlier to train/predict than the tree models. |

**Selected classifier: Decision Tree** — it has the highest validation recall
(0.941), matching the priority on catching true shortages, while its precision
(0.965) is still high enough to avoid frequent false alarms.

### Final test evaluation (each model evaluated once)

| Metric | Value |
|---|---|
| Regression test MAE | 140.33 rentals |
| Decision Tree test recall | 0.904 |
| Decision Tree test precision | 0.957 |
| Confusion matrix `[[TN, FP], [FN, TP]]` | `[[1014, 97], [228, 2138]]` |

Both fitted pipelines, the feature order, units, cutoff and class labels are
saved together in `model/models.joblib` by `train_model.py`.

## 5. Project structure

```
Lab_12/
├── data/hour.csv          # UCI Bike Sharing hourly dataset
├── model/models.joblib     # created by train_model.py (both pipelines + metadata)
├── train_model.py          # investigation, training, evaluation, saves model
├── app.py                  # Streamlit website
├── requirements.txt
└── README.md
```

## 6. How to run

```
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

Open the local URL printed in the terminal (e.g. `http://localhost:8501`).
Stop the server with `Ctrl+C`.

## 7. Demonstration — three documented checks

| # | Inputs | Expected behaviour | Actual result |
|---|---|---|---|
| 1 | Below cutoff: hour 3 (night), Tuesday, working day, fall, light rain/snow, 10 °C, 80% humidity, windspeed 30 | Low estimate, "Below capacity" alert | Estimate **30 bikes**, alert **"Below capacity"** — matches direct Python `predict()` call on the saved pipelines |
| 2 | At/above cutoff: hour 17 (evening rush), Tuesday, working day, summer, clear weather, 25 °C, 40% humidity, windspeed 10 | High estimate (likely ≥100), "At/above capacity" alert | Estimate **254 bikes**, alert **"At/above capacity"** — matches direct Python `predict()` call |
| 3 | Invalid entry: attempting to set humidity to `150` (out of the 0–100 range) | Value cannot reach the backend as 150; if it ever did, a prediction should still be blocked | Streamlit's `number_input(min_value=0, max_value=100)` clamps the value to 100 before the form can submit it, so 150 never reaches the model. The `app.py` validation block (lines checking `0 <= hum_pct <= 100`) is a second line of defense: if any out-of-range value slipped through, it raises `st.error(...)` naming the field and skips the prediction entirely, hiding any previous result |

Checks 1 and 2 were verified by calling `bundle["regressor"].predict(X)` and
`bundle["classifier"].predict(X)` directly in Python on the same input row used in
the browser, confirming the app's displayed numbers match the saved pipelines
exactly (no retraining happens at request time — pipelines are loaded once via
`st.cache_resource`).

**Screenshot 1 — below cutoff (30 bikes, "Below capacity"):**

![Below cutoff](screenshots/case1_below_cutoff.png)

**Screenshot 2 — at/above cutoff (254 bikes, "At/above capacity"):**

![At/above cutoff](screenshots/case2_at_above_cutoff.png)

**Screenshot 3 — invalid entry (humidity = 150, rejected before submission):**

![Invalid entry](screenshots/case3_invalid_entry.png)

**Practical limitation:** The models were trained only on 2011–2012 weather and
ridership patterns from Washington D.C. A different city, a much larger station
network, or unusual events (e.g. a major storm not resembling anything in the
training period) could make both the estimate and the alert unreliable; an
operator should cross-check the alert against recent local demand before acting,
especially when the estimate and alert disagree.

## 8. Notes

- Private data: none used; the dataset is public and non-sensitive (aggregated,
  anonymised rental counts).
- Virtual environments and `model/models.joblib` (generated output) are excluded
  from version control via `.gitignore` conventions, though the trained file is
  regenerated by simply running `train_model.py`.
