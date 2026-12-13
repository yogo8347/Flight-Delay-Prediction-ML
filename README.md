# Flight Delay Prediction ✈️⏰

This project analyzes and predicts **flight delays** using real-world airline data and machine learning.  
It combines **exploratory data analysis (EDA), feature engineering, class balancing (SMOTE), classification, regression, and SHAP explainability** to understand and forecast delays.

---

## 📌 Project Overview
Flight delays create operational inefficiencies for airlines and stress for passengers.  
By predicting delays, airlines can:
- Optimize scheduling & reduce costs.
- Improve passenger experience.
- Enhance reliability of the air travel ecosystem.

This project uses airline performance data to:
1. Analyze delay causes and seasonal patterns.  
2. Build classification models to predict **if a flight will be delayed**.  
3. Build regression models to estimate **how long a delay might last**.  
4. Explain model predictions using **SHAP values**.  

---

## ▶️ Run it

1. `pip install -r requirements.txt` (or run the notebook in Google Colab, which already has most of these).
2. The notebook `Fight Delay Prediction.ipynb` reads a file named `Airline_Delay_Cause.csv` from `/content/drive/MyDrive/` (a Google Drive path used in Colab). That CSV is **not stored in this repository**: put your copy of it somewhere you can reach and change the path in the two `read_csv` calls near the top of the notebook.
3. Run all cells. The slide deck with the findings is in `report deck.pdf`.

---

## 🛠 Methodology

### 🔹 Data Loading & Preprocessing
- Loaded U.S. airline on-time performance dataset.  
- Handled missing values in operational columns.  
- Created **month_year** identifiers for temporal trends.  

### 🔹 Exploratory Data Analysis (EDA)
- Analyzed delay causes: **Late Aircraft, Carrier, NAS, Weather, Security**.  
- Found that **73% of delays are controllable** (aircraft turnaround & carrier inefficiencies).  
- Seasonal spikes in delays observed (especially post-COVID).  
- Airport-specific and carrier-specific delay profiles studied.  

### 🔹 Feature Engineering
- **Targets**:
  - `is_delayed` → Binary classification target.  
  - `avg_arrival_delay` → Regression target (minutes).  
- Created features:
  - Delay per flight metrics (carrier, weather, NAS, aircraft).  
  - Cancel & divert rates.  
  - Seasonal flags (`is_winter`, `is_peak_month`).  
  - Time cyclic encoding (`month_sin`, `month_cos`).  
- One-hot encoded categorical variables (airport, carrier).  

### 🔹 Class Balancing
- Target (`is_delayed` = more than 10% of a row's arriving flights were 15+ minutes late) was **imbalanced**: about **76.5% of rows are delayed** and only about 23.5% are not delayed (training set: 109,330 delayed vs 33,667 not, before resampling).  
- Applied **SMOTE** to the training split only (after the train/test split), raising the minority (not-delayed) class to 75% of the majority; the test set was left untouched.  

### 🔹 Model Training
**Classification Models**  
- Logistic Regression, Decision Tree, KNN, Random Forest, Gradient Boosting, XGBoost, LightGBM.  
- Best: **Gradient Boosting, XGBoost and LightGBM are effectively tied** (F1 = 0.88 for the delayed class, accuracy 0.80, ROC-AUC 0.800 / 0.799 / 0.806). Gradient Boosting is the one reported as the best classifier; LightGBM has the highest ROC-AUC by 0.006. The F1 refers to the majority (delayed) class; for the not-delayed class, the same models reach precision about 0.63 but recall only about 0.36 (F1 about 0.46), so on-time rows are often missed.  

**Regression Models**  
- Linear Regression, Decision Tree, KNN, Random Forest, Gradient Boosting, XGBoost, LightGBM.  
- Best: **XGBoost Regressor (MAE = 3.10 min, R² = 0.36)**.  

### 🔹 Explainability (SHAP)
- **Classification**: Winter months, number of arriving flights, and airport features strongly influence predictions.  
- **Regression**: Late Aircraft & Carrier delays increase delay durations; higher traffic volume surprisingly reduces average delays.  

---

## 📊 Results
- **Best Classifier**: Gradient Boosting → Accurately predicts whether a flight will be delayed.  
- **Best Regressor**: XGBoost → Estimates average delay duration within ~3 minutes error.  
  - *Caveat:* the regression features include the same row's per-cause delayed-flight counts (`carrier_ct`, `weather_ct`, `nas_ct`, `security_ct`, `late_aircraft_ct`). Those counts are recorded for the same airport, carrier and month as the target `arr_delay / arr_flights`, so they are outcomes, not advance information. The ~3 minute error therefore describes how well the delay total can be explained from its own cause breakdown, not how well delays can be forecast ahead of time. The classifier does not use these columns.
- **SHAP** confirms operational inefficiencies (late aircraft & carrier) dominate delays.  
  - Note: for the regression model this is partly by construction, because the late-aircraft and carrier counts are themselves components of the delay being predicted (see the caveat above).  

---

## License

Released under the [MIT License](LICENSE).
